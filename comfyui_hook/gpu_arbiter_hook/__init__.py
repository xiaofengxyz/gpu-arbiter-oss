"""Local GPU arbiter protocol v2 for ComfyUI's async PromptExecutor."""
import asyncio
import gc
import logging
import os
import time

import aiohttp
from aiohttp import web
import comfy.model_management as mm
import execution
import server
import torch

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
log = logging.getLogger("gpu_arbiter_hook")
ARBITER_URL = os.environ.get("GPU_ARBITER_URL", "http://127.0.0.1:8081").rstrip("/")
INSTANCE = time.monotonic_ns()
_worker = None
_warm = None
_running = False
_last_freed = None
_serial = asyncio.Lock()
_original = execution.PromptExecutor.execute_async


def _unload():
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    if any(model.current_loaded_device().type != 'cpu' for model in mm.loaded_models()):
        raise RuntimeError("ComfyUI GPU models remain loaded")


async def _free_warm(lease):
    global _warm, _last_freed
    if lease and lease == _last_freed and not _running and not _warm:
        return
    if _running or not lease or lease != _warm:
        raise web.HTTPConflict(text="No matching idle lease")
    _unload()
    _warm = None
    _last_freed = lease


@server.PromptServer.instance.routes.get("/gpu_arbiter/state")
async def state(request):
    return web.json_response({"instance": INSTANCE, "running": _running, "warm": _warm})


@server.PromptServer.instance.routes.post("/gpu_arbiter/free")
async def free(request):
    lease = (await request.json()).get("lease_id")
    if _worker is None or not _worker.is_running():
        raise web.HTTPServiceUnavailable(text="Executor unavailable")
    future = asyncio.run_coroutine_threadsafe(_free_warm(lease), _worker)
    await asyncio.wrap_future(future)
    return web.json_response({"unloaded": lease})


async def _post(session, action, payload):
    timeout = aiohttp.ClientTimeout(total=None if action == "acquire" else 5, connect=2)
    # Acquiring twice could enqueue the same task twice. Other calls are idempotent.
    attempts = 1 if action == "acquire" else 3
    for attempt in range(attempts):
        try:
            async with session.post(f"{ARBITER_URL}/arbiter/comfy/{action}",
                                    json=payload, timeout=timeout) as response:
                response.raise_for_status()
                data = await response.json()
                if not isinstance(data, dict) or data.get("ok") is not True:
                    raise ValueError(f"Invalid {action} response")
                return data
        except (aiohttp.ClientConnectionError, asyncio.TimeoutError):
            if attempt + 1 == attempts:
                raise
            await asyncio.sleep(0.2)


async def _register(session):
    result = await _post(session, "reset", {"instance": INSTANCE, "warm": _warm})
    if result.get("protocol") != 2:
        raise RuntimeError("GPU arbiter protocol v2 required")


async def _startup(app):
    try:
        async with aiohttp.ClientSession() as session:
            await _register(session)
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, RuntimeError) as exc:
        log.warning("GPU arbiter registration deferred until first prompt: %s", exc)


async def _finish(session, payload, has_more):
    global _warm, _last_freed
    try:
        response = await _post(session, "release", dict(payload, has_more_tasks=has_more))
        if response.get("unload") is False:
            return
    except Exception:
        log.exception("GPU release failed, unloading locally")
    try:
        _unload()
    except Exception:
        log.exception("ComfyUI unload failed")
        success = False
    else:
        _last_freed = payload['lease_id']
        _warm = None
        success = True
    try:
        await _post(session, "unloaded", dict(payload, success=success))
    except Exception:
        # A false acknowledgement would let the other model load over this one.
        log.exception("GPU release incomplete; check arbiter state before resuming")


async def execute(self, prompt, prompt_id, extra_data=None, execute_outputs=None):
    global _worker, _warm, _running
    extra_data = {} if extra_data is None else extra_data
    async with _serial, aiohttp.ClientSession() as session:
        _worker = asyncio.get_running_loop()
        payload = {"prompt_id": str(prompt_id), "instance": INSTANCE}
        try:
            await _register(session)
            offer = await _post(session, "acquire", payload)
            payload["lease_id"] = offer["lease_id"]
            # A new arbiter must see us as busy even if it starts during the ACK.
            _running = True
            try:
                await _post(session, "ack", payload)
            except BaseException:
                _warm = payload['lease_id']
                _running = False
                await _finish(session, payload, False)
                raise
        except Exception as exc:
            # The worker needs a failed PromptRun to complete the queue entry.
            log.error("GPU unavailable for %s: %s", prompt_id, exc)
            run = execution.PromptRun(prompt_id, extra_data.get("client_id"))
            run.success = False
            run.history_result = {"outputs": {}, "meta": {}}
            self.add_message(run, "execution_error", {
                "prompt_id": prompt_id, "node_id": None, "node_type": "GPUArbiter",
                "exception_type": "GPUUnavailable", "exception_message": str(exc),
                "executed": [], "traceback": [], "current_inputs": {}, "current_outputs": [],
            }, broadcast=False)
            return run

        _warm = None
        try:
            return await _original(self, prompt, prompt_id, extra_data,
                                   [] if execute_outputs is None else execute_outputs)
        finally:
            _warm = payload['lease_id']
            _running = False
            try:
                more = server.PromptServer.instance.prompt_queue.get_tasks_remaining() > 1
            except Exception:
                log.exception("Queue state unknown, requesting unload")
                more = False
            await _finish(session, payload, more)


server.PromptServer.instance.app.on_startup.append(_startup)
execution.PromptExecutor.execute_async = execute
