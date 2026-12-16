#!/usr/bin/env python3
"""
GPU Arbiter & Reverse Proxy for llama-server (Router) <-> ComfyUI.

Policy (Option B):
- LLM stays permanently resident when ComfyUI has no queued tasks (no idle unload).
- When ComfyUI wants to run a task:
    * If LLM is actively generating -> ComfyUI waits for the current LLM reply to finish.
    * If LLM is idle -> immediately unload all loaded LLM models via llama-server Router
      API (POST /models/unload?wait=true), then grant GPU to ComfyUI.
- ComfyUI executes one task at a time before checking in with the arbiter:
    * If LLM has a waiting request (higher priority) -> ComfyUI finishes the current
      single task, unloads its models + clears cache, and yields GPU to LLM.
    * If ComfyUI has finished all queued tasks -> ComfyUI automatically unloads its
      models + clears cache.
    * If ComfyUI has more tasks AND no LLM is waiting -> ComfyUI keeps its models
      loaded and runs the next task immediately with zero reload overhead.
- When LLM preempts a queued ComfyUI backlog and finishes replying:
    * Keep LLM resident for LLM_GRACE_SECONDS (default 30s) in case the user sends a
      follow-up question. Any follow-up resets the window. Once quiet for the grace
      window, automatically unload LLM and hand GPU back to ComfyUI's remaining queue.
"""

import asyncio
import logging
import os
import time
import uuid
from typing import Optional

import aiohttp
from aiohttp import web

from proxy_io import queued_body, streaming_body

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [gpu-arbiter] %(levelname)s %(message)s",
)
log = logging.getLogger("gpu-arbiter")

LLAMA_UPSTREAM = os.environ.get("LLAMA_UPSTREAM", "http://127.0.0.1:18082").rstrip("/")
COMFY_UPSTREAM = os.environ.get("COMFY_UPSTREAM", "http://127.0.0.1:8188").rstrip("/")
TELA_UPSTREAM = os.environ.get("TELA_UPSTREAM", "http://127.0.0.1:8080").rstrip("/")
ARBITER_HOST = os.environ.get("ARBITER_HOST", "127.0.0.1")
ARBITER_PORT = int(os.environ.get("ARBITER_PORT", "8081"))
LLM_GRACE_SECONDS = float(os.environ.get("LLM_GRACE_SECONDS", "30"))
ARBITER_SYNC_ON_START = os.environ.get("ARBITER_SYNC_ON_START", "1").strip().lower() not in {"0", "false", "no", "off"}
ACK_TIMEOUT = 15
UNLOAD_TIMEOUT = 60
LLM_MAX_REQUESTS = int(os.environ.get("LLM_MAX_REQUESTS", "16"))


def needs_llm_gpu(request: web.Request) -> bool:
    # Router proxy_post can autoload even for tokenization and template queries.
    if request.method == "POST":
        return request.path not in {"/models/unload", "/v1/streams/lookup"}
    return request.method in {"GET", "HEAD"} and (
        request.path in {"/metrics", "/slots", "/lora-adapters"}
        or (request.path == "/props" and "model" in request.query)
    )

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "content-encoding",
}


class GPUArbiter:
    def __init__(self, session: aiohttp.ClientSession, *, sync_on_start=False):
        self.session = session
        self.sync_on_start = sync_on_start
        self.cond = asyncio.Condition()

        # comfy_unloading waits for an explicit completion from the worker.
        self.owner: str = "none"
        self.llm_active: int = 0
        self.llm_waiting: int = 0
        self.comfy_active: bool = False
        self.comfy_waiting: int = 0
        self.comfy_prompt_id: Optional[str] = None
        self.comfy_has_models: bool = False
        self.instance = None
        self.generation = 0
        self.lease = None
        self._handoff = False
        self._last_unloaded = None
        self._release_result = None
        self._ack_timer = None
        self._unload_timer = None

        # Option B: grace window after LLM preempts a queued ComfyUI backlog
        self.llm_preempted_comfy: bool = False
        self.grace_deadline: float = 0.0
        self._grace_task: Optional[asyncio.Task] = None

    def status_dict(self) -> dict:
        now = time.monotonic()
        return {
            "owner": self.owner,
            "llm_active": self.llm_active,
            "llm_waiting": self.llm_waiting,
            "comfy_active": self.comfy_active,
            "comfy_waiting": self.comfy_waiting,
            "comfy_prompt_id": self.comfy_prompt_id,
            "comfy_has_models": self.comfy_has_models,
            "generation": self.generation,
            "handoff": self._handoff,
            "awaiting_ack": self._ack_timer is not None,
            "awaiting_sync": self.sync_on_start and self.instance is None,
            "llm_preempted_comfy": self.llm_preempted_comfy,
            "grace_remaining_s": round(max(0.0, self.grace_deadline - now), 2),
            "grace_config_s": LLM_GRACE_SECONDS,
        }

    def _cancel_grace(self):
        self.grace_deadline = 0.0
        if self._grace_task and not self._grace_task.done():
            self._grace_task.cancel()
        self._grace_task = None

    def _schedule_grace(self):
        self._cancel_grace()
        if LLM_GRACE_SECONDS <= 0:
            self.llm_preempted_comfy = False
            self.cond.notify_all()
            return
        self.grace_deadline = time.monotonic() + LLM_GRACE_SECONDS
        log.info(
            "LLM finished after preempting ComfyUI; holding LLM for %.0fs grace window",
            LLM_GRACE_SECONDS,
        )

        async def _timer():
            try:
                await asyncio.sleep(LLM_GRACE_SECONDS)
                async with self.cond:
                    if self.llm_active == 0 and self.llm_waiting == 0:
                        log.info("LLM grace window expired; waking waiting ComfyUI tasks")
                        self.grace_deadline = 0.0
                        self.llm_preempted_comfy = False
                        self.cond.notify_all()
            except asyncio.CancelledError:
                pass

        self._grace_task = asyncio.create_task(_timer())

    async def _resident_models(self):
        async with self.session.get(
            f"{LLAMA_UPSTREAM}/models", timeout=aiohttp.ClientTimeout(total=10)
        ) as resp:
            if resp.status != 200:
                raise ValueError(f"/models HTTP {resp.status}")
            data = await resp.json()
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise ValueError("Invalid Router model list")
        resident = []
        for m in data["data"]:
            if not isinstance(m, dict) or not m.get("id"):
                raise ValueError("Missing model ID")
            status = m.get("status")
            state = status.get("value") if isinstance(status, dict) else status
            if state in ("loaded", "loading", "sleeping"):
                resident.append(m["id"])
            elif state not in ("unloaded", "incomplete", "downloaded", "downloading"):
                raise ValueError(f"Unknown Router state {state!r}")
        return resident

    async def _unload_all_llm_models(self):
        resident = await self._resident_models()
        for mid in resident:
            async with self.session.post(
                f"{LLAMA_UPSTREAM}/models/unload?wait=true", json={"model": mid},
                timeout=aiohttp.ClientTimeout(total=60),
            ) as resp:
                if resp.status != 200 or (await resp.json()).get("success") is not True:
                    raise ValueError(f"Unload {mid} failed (HTTP {resp.status})")
        if resident and await self._resident_models():
            raise ValueError("Router still has resident models after unload")

    async def _free_comfy_fallback(self):
        # Native /free only queues a flag. Ask the hook on the executor loop.
        lease = self.lease
        async with self.session.post(
            f"{COMFY_UPSTREAM}/gpu_arbiter/free", json={"lease_id": lease},
            timeout=aiohttp.ClientTimeout(total=60),
        ) as resp:
            if resp.status != 200 or await resp.json() != {"unloaded": lease}:
                raise ValueError(f"Hook did not confirm unload (HTTP {resp.status})")

    async def _free_tela_best_effort(self):
        """在切换至 LLM 前尽最大努力通知可选的 tela-serve 停放显存。

        若未配置 TELA_UPSTREAM 或本机未运行 tela-serve，则静默忽略，
        不阻塞正常的 LLM 调度流程。
        """
        if not TELA_UPSTREAM:
            return
        try:
            async with self.session.post(
                f"{TELA_UPSTREAM}/free",
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                if resp.status == 200:
                    log.info("Released tela VRAM via %s/free", TELA_UPSTREAM)
                else:
                    log.warning("tela /free returned HTTP %d", resp.status)
        except Exception:
            # tela-serve 为可选推理引擎，未运行时忽略连接异常。
            pass

    # ---------------- LLM side ----------------

    async def _hook_state(self):
        async with self.session.get(f"{COMFY_UPSTREAM}/gpu_arbiter/state",
                                    timeout=aiohttp.ClientTimeout(total=3)) as response:
            if response.status != 200:
                raise ValueError("Hook state unavailable")
            data = await response.json()
            if data.get("running") is not False or type(data.get("instance")) is not int:
                raise ValueError("Hook still running or unknown")
            warm = data["warm"]
            if warm is not None and (not isinstance(warm, str) or not warm):
                raise ValueError("Unknown warm lease")
            return data["instance"], warm

    async def _handover(self, operation):
        """Reserve both sides until I/O finishes, even across a hook restart."""
        generation = self.generation
        self._handoff = True
        self.cond.release()
        try:
            result = await operation()
        except Exception as exc:
            log.warning("GPU handoff failed: %s", exc)
            raise web.HTTPServiceUnavailable(text="GPU unload not confirmed") from exc
        finally:
            cancelled = None
            while True:
                try:
                    await self.cond.acquire()
                    break
                except asyncio.CancelledError as exc:
                    cancelled = exc
            self._handoff = False
            self.cond.notify_all()
            if cancelled is not None:
                raise cancelled
        if generation != self.generation:
            raise web.HTTPConflict(text="ComfyUI restarted during handoff")
        return result

    async def acquire_llm(self):
        async with self.cond:
            self.llm_waiting += 1
            # Cancel any running grace timer because user sent a follow-up!
            self._cancel_grace()
            try:
                if self.comfy_active or self.comfy_waiting > 0 or self.owner == "comfy":
                    self.llm_preempted_comfy = True
                    log.info(
                        "LLM request queued (priority over ComfyUI; comfy_active=%s comfy_waiting=%d)",
                        self.comfy_active,
                        self.comfy_waiting,
                    )

                # Wait until ComfyUI is neither running nor mid-unload
                while self.comfy_active or self.owner == "comfy_unloading" or self._handoff:
                    await self.cond.wait()

                if self.sync_on_start and self.instance is None:
                    self.instance, warm = await self._handover(self._hook_state)
                    self._restore_warm(warm)
                if self.comfy_has_models:
                    await self._handover(self._free_comfy_fallback)
                    self._clear_comfy()
                if self.owner != "llm":
                    await self._handover(self._free_tela_best_effort)
                self.owner = "llm"
                self.llm_active += 1
                log.info("GPU granted to LLM (llm_active=%d)", self.llm_active)
            finally:
                self.llm_waiting -= 1
                self.cond.notify_all()

    async def release_llm(self):
        async with self.cond:
            self.llm_active = max(0, self.llm_active - 1)
            log.info(
                "LLM request done (llm_active=%d llm_waiting=%d comfy_waiting=%d preempted=%s)",
                self.llm_active,
                self.llm_waiting,
                self.comfy_waiting,
                self.llm_preempted_comfy,
            )
            if self.llm_active == 0 and self.llm_waiting == 0:
                if self.comfy_waiting > 0 and self.llm_preempted_comfy:
                    # Option B: hold LLM for grace window so user can ask follow-up
                    self._schedule_grace()
                else:
                    # Either no ComfyUI tasks (stay resident forever!) or ComfyUI arrived freshly
                    self.llm_preempted_comfy = False
                    self.cond.notify_all()
            else:
                self.cond.notify_all()

    # ---------------- ComfyUI side ----------------

    async def acquire_comfy(self, prompt_id: str, instance=None):
        async with self.cond:
            generation = self.generation
            self.comfy_waiting += 1
            try:
                while True:
                    if generation != self.generation or instance != self.instance:
                        raise web.HTTPConflict(text="Stale ComfyUI instance")
                    if self.owner == 'comfy_error' and not self._handoff and not self.llm_waiting:
                        await self._handover(self._free_comfy_fallback)
                        self._clear_comfy()
                    now = time.monotonic()
                    in_grace = self.grace_deadline > now
                    if (
                        not self.comfy_active
                        and not self._handoff
                        and self.owner != "comfy_unloading"
                        and self.llm_active == 0
                        and self.llm_waiting == 0
                        and not in_grace
                    ):
                        break
                    if in_grace and self.llm_active == 0 and self.llm_waiting == 0:
                        log.info(
                            "ComfyUI prompt %s waiting %.1fs for LLM follow-up grace window",
                            prompt_id,
                            self.grace_deadline - now,
                        )
                    else:
                        log.info(
                            "ComfyUI prompt %s waiting (owner=%s llm_active=%d llm_waiting=%d comfy_active=%s)",
                            prompt_id,
                            self.owner,
                            self.llm_active,
                            self.llm_waiting,
                            self.comfy_active,
                        )
                    await self.cond.wait()

                if self.owner != "comfy":
                    await self._handover(self._unload_all_llm_models)
                previous = self.lease, self.comfy_prompt_id
                self._release_result = None
                self.lease = uuid.uuid4().hex
                self.comfy_active = True
                self.comfy_prompt_id = prompt_id
                self.owner = "comfy"
                self.llm_preempted_comfy = False
                self._cancel_grace()
                self.comfy_has_models = True
                if instance is not None:
                    self._ack_timer = asyncio.create_task(self._expire_offer(self.lease, previous))
                log.info("GPU granted to ComfyUI prompt %s", prompt_id)
                return self.lease
            finally:
                self.comfy_waiting -= 1
                self.cond.notify_all()

    async def _expire_offer(self, lease, previous):
        await asyncio.sleep(ACK_TIMEOUT)
        async with self.cond:
            if self.lease != lease or self._ack_timer is not asyncio.current_task():
                return
            self._ack_timer = None
            self._clear_comfy()
            # The previous warm models still belong to the old lease.
            if previous[0]:
                self.lease, self.comfy_prompt_id = previous
                self.comfy_has_models = True
                self._release_result = False
                self.owner = "comfy"
            log.warning("Unclaimed ComfyUI reservation expired")

    def _cancel_offer(self):
        if self._ack_timer:
            self._ack_timer.cancel()
            self._ack_timer = None

    async def acknowledge(self, lease):
        async with self.cond:
            if not self.comfy_active or self.lease != lease:
                raise web.HTTPConflict(text="Expired GPU reservation")
            self._cancel_offer()

    async def release_comfy(self, prompt_id: str, has_more_tasks: bool, lease: str) -> bool:
        """Called when ComfyUI finishes one prompt. Returns True if ComfyUI must unload."""
        async with self.cond:
            if self._ack_timer or not lease or lease != self.lease or prompt_id != self.comfy_prompt_id:
                raise web.HTTPConflict(text="Stale prompt or lease")
            if self._release_result is not None:
                return self._release_result
            should_unload = (self.llm_waiting > 0) or (not has_more_tasks)
            log.info(
                "ComfyUI prompt %s finished (has_more=%s llm_waiting=%d -> unload=%s)",
                prompt_id,
                has_more_tasks,
                self.llm_waiting,
                should_unload,
            )
            self.comfy_active = False
            self._release_result = should_unload
            if should_unload:
                # Hold owner as comfy_unloading until ComfyUI confirms unload completed
                self.owner = "comfy_unloading"
                self._unload_timer = asyncio.create_task(self._unload_deadline(lease))
            else:
                # Keep models warm for next ComfyUI task
                self.owner = "comfy"
                self.cond.notify_all()
            return should_unload

    async def _unload_deadline(self, lease):
        await asyncio.sleep(UNLOAD_TIMEOUT)
        async with self.cond:
            if self.lease == lease and self.owner == 'comfy_unloading':
                # Force the next requester to obtain positive confirmation from the hook.
                self.owner = 'comfy_error'
                self.cond.notify_all()

    def _cancel_unload_timer(self):
        if self._unload_timer:
            self._unload_timer.cancel()
            self._unload_timer = None

    def _clear_comfy(self):
        self._cancel_offer()
        self._cancel_unload_timer()
        self.comfy_active = False
        self.comfy_has_models = False
        self.comfy_prompt_id = None
        self.lease = None
        if self.owner in ("comfy", "comfy_unloading", "comfy_error"):
            self.owner = "none"
        self.cond.notify_all()

    async def confirm_comfy_unloaded(self, lease: str, success=True, prompt_id=None):
        async with self.cond:
            if lease and lease == self._last_unloaded:
                return
            # The release POST may have been lost. A final report from the same
            # prompt and lease also proves execution ended, even in that case.
            finished = self.owner == 'comfy' and prompt_id and prompt_id == self.comfy_prompt_id
            if not lease or lease != self.lease or (not finished and self.owner not in ('comfy_unloading', 'comfy_error')):
                raise web.HTTPConflict(text="Unexpected unload acknowledgement")
            if not success:
                self._cancel_offer()
                self.comfy_active = False
                self._release_result = True
                self._cancel_unload_timer()
                self.owner = 'comfy_error'
                self.cond.notify_all()
                return
            self._last_unloaded = lease
            self._clear_comfy()
            log.info("ComfyUI confirmed models unloaded; GPU is free")

    def _restore_warm(self, warm):
        if warm:
            self.comfy_has_models = True
            self.lease = warm
            self.owner = "comfy"

    async def reset_comfy(self, instance=None, warm=None):
        """Called on ComfyUI startup to clear any stale state after a crash/restart."""
        async with self.cond:
            if instance is not None and self.instance is not None:
                if instance < self.instance:
                    raise web.HTTPConflict(text="Stale ComfyUI startup")
                if instance == self.instance:
                    return
            self.instance = instance
            self.generation += 1
            self._clear_comfy()
            self._restore_warm(warm)
            self.llm_preempted_comfy = False
            self._cancel_grace()
            log.info("ComfyUI state reset (startup sync)")
            self.cond.notify_all()


# ---------------- HTTP Handlers ----------------

async def handle_status(request: web.Request) -> web.Response:
    arb: GPUArbiter = request.app["arbiter"]
    return web.json_response(arb.status_dict())


async def _control_body(request, *fields):
    try:
        body = await request.json()
    except (ValueError, web.HTTPBadRequest) as exc:
        raise web.HTTPBadRequest(text="Expected JSON") from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="Expected object")
    for field in fields:
        value = body.get(field)
        if field == "instance":
            if type(value) is not int or value <= 0:
                raise web.HTTPBadRequest(text="Expected ComfyUI startup timestamp")
        elif not isinstance(value, str) or not value:
            raise web.HTTPBadRequest(text=f"Missing {field}")
    return body


async def handle_comfy_acquire(request: web.Request) -> web.Response:
    arb: GPUArbiter = request.app["arbiter"]
    body = await _control_body(request, "prompt_id", "instance")
    lease = await arb.acquire_comfy(body["prompt_id"], body["instance"])
    return web.json_response({"ok": True, "prompt_id": body["prompt_id"], "lease_id": lease})


async def handle_comfy_ack(request: web.Request) -> web.Response:
    body = await _control_body(request, "lease_id")
    await request.app["arbiter"].acknowledge(body["lease_id"])
    return web.json_response({"ok": True})


async def handle_comfy_release(request: web.Request) -> web.Response:
    arb: GPUArbiter = request.app["arbiter"]
    body = await _control_body(request, "prompt_id", "lease_id")
    has_more = body.get("has_more_tasks", False)
    if not isinstance(has_more, bool):
        raise web.HTTPBadRequest(text="Expected boolean has_more_tasks")
    should_unload = await arb.release_comfy(body["prompt_id"], has_more, body["lease_id"])
    return web.json_response({"ok": True, "unload": should_unload})


async def handle_comfy_unloaded(request: web.Request) -> web.Response:
    arb: GPUArbiter = request.app["arbiter"]
    body = await _control_body(request, "lease_id", "prompt_id")
    await arb.confirm_comfy_unloaded(body["lease_id"], body.get('success') is True, body['prompt_id'])
    return web.json_response({"ok": True})


async def handle_comfy_reset(request: web.Request) -> web.Response:
    arb: GPUArbiter = request.app["arbiter"]
    body = await _control_body(request, "instance")
    warm = body.get("warm")
    if warm is not None and (not isinstance(warm, str) or not warm):
        raise web.HTTPBadRequest(text="Invalid warm lease")
    await arb.reset_comfy(body["instance"], warm)
    return web.json_response({"ok": True, "protocol": 2})


async def handle_llama_proxy(request: web.Request) -> web.StreamResponse:
    if not needs_llm_gpu(request):
        return await _forward_llama(request, streaming_body(request))
    arb: GPUArbiter = request.app["arbiter"]
    async with queued_body(request, request.app["slots"]) as body:
        await arb.acquire_llm()
        try:
            return await _forward_llama(request, body)
        finally:
            await arb.release_llm()


async def _forward_llama(request, body):
    session: aiohttp.ClientSession = request.app["session"]

    path = request.path
    fwd_headers = {
        k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP_HEADERS
    }
    target_url = f"{LLAMA_UPSTREAM}{request.raw_path}"

    try:
        timeout = aiohttp.ClientTimeout(total=None, connect=30, sock_read=None)
        async with session.request(
            request.method,
            target_url,
            headers=fwd_headers,
            data=body if body else None,
            timeout=timeout,
            allow_redirects=False,
        ) as upstream:
            resp_headers = {
                k: v
                for k, v in upstream.headers.items()
                if k.lower() not in HOP_BY_HOP_HEADERS
            }
            resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
            await resp.prepare(request)
            async for chunk in upstream.content.iter_any():
                if chunk:
                    await resp.write(chunk)
            await resp.write_eof()
            return resp
    except (aiohttp.ClientError, asyncio.CancelledError) as e:
        log.warning("Proxy error for %s %s: %s", request.method, path, e)
        raise


async def create_app() -> web.Application:
    # Allow up to 256MB payloads for video/high-res image uploads to Qwen4
    app = web.Application(client_max_size=256 * 1024 * 1024)

    async def on_startup(app: web.Application):
        connector = aiohttp.TCPConnector(limit=64, keepalive_timeout=30)
        app["session"] = aiohttp.ClientSession(connector=connector)
        app["arbiter"] = GPUArbiter(app["session"], sync_on_start=ARBITER_SYNC_ON_START)
        app["slots"] = asyncio.BoundedSemaphore(LLM_MAX_REQUESTS)

    async def on_cleanup(app: web.Application):
        app["arbiter"]._cancel_offer()
        app["arbiter"]._cancel_unload_timer()
        app["arbiter"]._cancel_grace()
        await app["session"].close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    app.router.add_get("/arbiter/status", handle_status)
    app.router.add_post("/arbiter/comfy/acquire", handle_comfy_acquire)
    app.router.add_post("/arbiter/comfy/ack", handle_comfy_ack)
    app.router.add_post("/arbiter/comfy/release", handle_comfy_release)
    app.router.add_post("/arbiter/comfy/unloaded", handle_comfy_unloaded)
    app.router.add_post("/arbiter/comfy/reset", handle_comfy_reset)
    app.router.add_route("*", "/{tail:.*}", handle_llama_proxy)
    return app


def main():
    log.info(
        "Starting GPU Arbiter on %s:%d (llama=%s, comfy=%s, grace=%.0fs)",
        ARBITER_HOST,
        ARBITER_PORT,
        LLAMA_UPSTREAM,
        COMFY_UPSTREAM,
        LLM_GRACE_SECONDS,
    )
    web.run_app(create_app(), host=ARBITER_HOST, port=ARBITER_PORT, access_log=None,
                handler_cancellation=True)


if __name__ == "__main__":
    main()
