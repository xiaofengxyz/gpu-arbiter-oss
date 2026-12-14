#!/usr/bin/env python3
"""
Multi-Node ComfyUI Auto-Dispatcher (Cloud Pool Router) for comfy.example.com.

Features:
- Periodic health probe (default 5s) across all registered ComfyUI nodes:
    * Automatically removes offline/powered-off PCs and restores them when online.
    * Reads /queue (running + pending depth) and optional /arbiter_hint (whether LLM is
      currently busy/loaded on that PC) so ComfyUI tasks automatically prefer idle PCs.
- Flexible routing:
    * Default (no extra headers): auto-pick online PC with lowest effective load.
    * X-Comfy-Tag: <tag> (or ?tag=<tag>): auto-pick least-busy online PC matching tag.
    * X-Comfy-Node: <name> (or ?node=<name>): force a specific PC (e.g. pc1, pc2).
- Stateful affinity:
    * Tracks prompt_id -> node so GET /history/{id}, POST /interrupt, etc. return to the
      exact PC that executed that job.
    * Tracks X-Comfy-Session / client_id and uploaded filenames so POST /upload/image +
      POST /prompt + GET /view + WS /ws stay pinned to the same PC.
- Unified external API-Key authentication (COMFY_API_KEY) + per-node upstream auth.
"""

import asyncio
import hmac
import json
import logging
import os
import re
import time
from collections import OrderedDict
from typing import Dict, List, Optional
from urllib.parse import urlencode

import aiohttp
from aiohttp import WSMsgType, web

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [comfy-pool] %(levelname)s %(message)s",
)
log = logging.getLogger("comfy-pool")

POOL_HOST = os.environ.get("POOL_HOST", "127.0.0.1")
POOL_PORT = int(os.environ.get("POOL_PORT", "38460"))
NODES_FILE = os.environ.get("NODES_FILE", "/opt/comfy-pool/nodes.json")
PROBE_INTERVAL = float(os.environ.get("PROBE_INTERVAL", "5.0"))
POOL_API_KEY = os.environ.get("COMFY_API_KEY", "").strip()

if not POOL_API_KEY:
    raise RuntimeError("COMFY_API_KEY environment variable must be set!")

HOP_BY_HOP = {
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
    "authorization",
    "x-api-key",
}

ALLOWED_PATTERNS = [
    ("GET", re.compile(r"^/pool/status$")),
    ("GET", re.compile(r"^/system_stats$")),
    ("GET", re.compile(r"^/object_info(/[^/]+)?$")),
    ("GET", re.compile(r"^/queue$")),
    ("POST", re.compile(r"^/queue$")),
    ("GET", re.compile(r"^/history(/[^/]+)?$")),
    ("POST", re.compile(r"^/history$")),
    ("GET", re.compile(r"^/view$")),
    ("GET", re.compile(r"^/(vhs/)?viewvideo$")),
    ("GET", re.compile(r"^/embeddings$")),
    ("GET", re.compile(r"^/models(/[^/]+)?$")),
    ("POST", re.compile(r"^/prompt$")),
    ("GET", re.compile(r"^/prompt$")),
    ("POST", re.compile(r"^/interrupt$")),
    ("POST", re.compile(r"^/upload/(image|mask)$")),
    ("GET", re.compile(r"^/ws$")),
]


class BoundedMap(OrderedDict):
    def __init__(self, maxsize: int = 2000):
        super().__init__()
        self.maxsize = maxsize

    def put(self, key, value):
        if key in self:
            self.move_to_end(key)
        self[key] = value
        while len(self) > self.maxsize:
            self.popitem(last=False)


class ComfyNode:
    def __init__(self, cfg: dict):
        self.name: str = cfg["name"]
        self.url: str = cfg["url"].rstrip("/")
        self.tags: List[str] = list(cfg.get("tags", []))
        self.priority: float = float(cfg.get("priority", 0.0))
        # Upstream auth key: explicit api_key, or api_key_env, or None (raw ComfyUI without local gateway)
        self.api_key: str = cfg.get("api_key", "")
        if not self.api_key and cfg.get("api_key_env"):
            self.api_key = os.environ.get(cfg["api_key_env"], "")

        self.online: bool = False
        self.queue_running: int = 0
        self.queue_pending: int = 0
        self.llm_busy: bool = False
        self.llm_loaded: bool = False
        self.vram_free_mb: Optional[int] = None
        self.last_checked: float = 0.0
        self.last_error: str = ""

    def auth_headers(self) -> dict:
        if self.api_key:
            return {"X-API-Key": self.api_key}
        return {}

    def score(self) -> float:
        # Lower score = preferred node
        s = (self.queue_running * 2.0) + (self.queue_pending * 1.5)
        if self.llm_busy:
            s += 3.0  # Prefer another free PC while this PC is actively running 35B LLM
        elif self.llm_loaded:
            s += 0.5  # Slight preference for PCs that don't need to unload LLM
        s += self.priority
        return s

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "tags": self.tags,
            "online": self.online,
            "queue_running": self.queue_running,
            "queue_pending": self.queue_pending,
            "llm_busy": self.llm_busy,
            "llm_loaded": self.llm_loaded,
            "vram_free_mb": self.vram_free_mb,
            "score": round(self.score(), 2) if self.online else None,
            "last_error": self.last_error if not self.online else "",
        }


class ComfyPool:
    def __init__(self, nodes: List[ComfyNode], session: aiohttp.ClientSession):
        self.nodes: Dict[str, ComfyNode] = {n.name: n for n in nodes}
        self.session = session
        self.prompt_to_node = BoundedMap(5000)
        self.client_to_node = BoundedMap(2000)
        self.file_to_node = BoundedMap(5000)
        self.prompt_to_session = BoundedMap(5000)

    def remember_file(self, info, node, session_id=None, pid=None):
        name = info.get('filename') or info.get('name')
        if not name:
            return
        key = (info.get('type', 'output'), info.get('subfolder', ''), name)
        for scope in [('prompt', pid), ('session', session_id), ('global', '*')]:
            if scope[1]:
                scoped = (scope, key)
                self.file_to_node.put(scoped, self.file_to_node.get(scoped, set()) | {node.name})

    def remember_history(self, pid, history, node, session_id):
        self.prompt_to_node.put(pid, node.name)
        session_id = self.prompt_to_session.get(pid) or session_id
        if session_id:
            self.client_to_node.put(session_id, node.name)
        for output in history.get('outputs', {}).values():
            if not isinstance(output, dict):
                continue
            for entries in output.values():
                if isinstance(entries, list):
                    for item in entries:
                        if isinstance(item, dict) and item.get('filename'):
                            self.remember_file(item, node, session_id, pid)

    async def probe_one(self, node: ComfyNode):
        timeout = aiohttp.ClientTimeout(total=3.0)
        headers = node.auth_headers()
        try:
            async with self.session.get(
                f"{node.url}/system_stats", headers=headers, timeout=timeout
            ) as r1:
                if r1.status != 200:
                    raise RuntimeError(f"/system_stats HTTP {r1.status}")
                stats = await r1.json()
            async with self.session.get(
                f"{node.url}/queue", headers=headers, timeout=timeout
            ) as r2:
                if r2.status != 200:
                    raise RuntimeError(f"/queue HTTP {r2.status}")
                q = await r2.json()

            devs = stats.get("devices", [])
            if devs and isinstance(devs[0], dict) and "vram_free" in devs[0]:
                node.vram_free_mb = int(devs[0]["vram_free"] // (1024 * 1024))
            node.queue_running = len(q.get("queue_running", []))
            node.queue_pending = len(q.get("queue_pending", []))
            for item in q.get('queue_running', []) + q.get('queue_pending', []):
                if isinstance(item, list) and len(item) >= 2:
                    self.prompt_to_node.put(str(item[1]), node.name)

            # Optional LLM arbiter hint (present on nodes sharing GPU with 35B LLM)
            try:
                async with self.session.get(
                    f"{node.url}/arbiter_hint", headers=headers, timeout=aiohttp.ClientTimeout(total=1.5)
                ) as r3:
                    if r3.status == 200:
                        hint = await r3.json()
                        node.llm_busy = bool(hint.get("llm_busy", False))
                        node.llm_loaded = bool(hint.get("llm_loaded", False))
                    else:
                        node.llm_busy = False
                        node.llm_loaded = False
            except Exception:
                node.llm_busy = False
                node.llm_loaded = False

            if not node.online:
                log.info("Node %s came ONLINE (tags=%s)", node.name, node.tags)
            node.online = True
            node.last_error = ""
        except Exception as e:
            if node.online:
                log.warning("Node %s went OFFLINE: %s", node.name, e)
            node.online = False
            node.last_error = str(e)
        finally:
            node.last_checked = time.time()

    async def probe_all(self):
        await asyncio.gather(*(self.probe_one(n) for n in self.nodes.values()))

    async def probe_loop(self):
        while True:
            await self.probe_all()
            await asyncio.sleep(PROBE_INTERVAL)

    def select_node(
        self,
        explicit_node: Optional[str] = None,
        tag: Optional[str] = None,
        client_id: Optional[str] = None,
    ) -> Optional[ComfyNode]:
        # 1. Explicit node requested
        if explicit_node:
            n = self.nodes.get(explicit_node)
            return n if (n and n.online) else None

        # 2. Sticky client/session affinity (e.g. uploaded image -> submit prompt -> ws)
        if client_id and client_id in self.client_to_node:
            n = self.nodes.get(self.client_to_node[client_id])
            return n if n and n.online and (not tag or tag in n.tags) else None

        # 3. Auto-select online node matching optional tag with lowest load score
        candidates = [
            n for n in self.nodes.values()
            if n.online and (not tag or tag in n.tags)
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda n: (n.score(), n.name))
        return candidates[0]


def _cors() -> dict:
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Authorization, Content-Type, X-API-Key, X-Comfy-Node, X-Comfy-Tag, X-Comfy-Session",
        "Access-Control-Expose-Headers": "X-Comfy-Node",
    }


def _extract_key(request: web.Request, allow_query: bool) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    x_key = request.headers.get("X-API-Key", "").strip()
    if x_key:
        return x_key
    if allow_query:
        return request.query.get("api_key", "").strip()
    return ""


def _strip_pool_query(request: web.Request) -> str:
    skip = {"api_key", "node", "tag", "prompt_id"}
    pairs = [(k, v) for k, v in request.query.items() if k not in skip]
    return ("?" + urlencode(pairs)) if pairs else ""


async def _forward_http(
    request: web.Request,
    node: ComfyNode,
    body: Optional[bytes] = None,
) -> web.StreamResponse:
    session: aiohttp.ClientSession = request.app["session"]
    qs = _strip_pool_query(request)
    path = request.path[4:] if request.path.startswith('/api/') else request.path
    target_url = f"{node.url}{path}{qs}"
    if body is None:
        body = await request.read()
    headers = {
        k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP
    }
    headers.update(node.auth_headers())
    timeout = aiohttp.ClientTimeout(total=None, connect=20, sock_read=None)
    async with session.request(
        request.method,
        target_url,
        headers=headers,
        data=body if body else None,
        timeout=timeout,
        allow_redirects=False,
    ) as upstream:
        resp_headers = {
            k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP
        }
        resp_headers.update(_cors())
        resp_headers["X-Comfy-Node"] = node.name
        resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
        await resp.prepare(request)
        async for chunk in upstream.content.iter_any():
            if chunk:
                await resp.write(chunk)
        await resp.write_eof()
        return resp


async def _forward_ws(request: web.Request, node: ComfyNode) -> web.WebSocketResponse:
    session: aiohttp.ClientSession = request.app["session"]
    qs = _strip_pool_query(request)
    ws_base = node.url.replace("http://", "ws://").replace("https://", "wss://")
    target_url = f"{ws_base}/ws{qs}"

    ws_client = web.WebSocketResponse(heartbeat=30.0)
    await ws_client.prepare(request)
    try:
        async with session.ws_connect(
            target_url, headers=node.auth_headers(), heartbeat=30.0
        ) as ws_up:
            async def c2u():
                async for msg in ws_client:
                    if msg.type == WSMsgType.TEXT:
                        await ws_up.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await ws_up.send_bytes(msg.data)
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                        break

            async def u2c():
                async for msg in ws_up:
                    if msg.type == WSMsgType.TEXT:
                        await ws_client.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await ws_client.send_bytes(msg.data)
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                        break

            t1 = asyncio.create_task(c2u())
            t2 = asyncio.create_task(u2c())
            _, pending = await asyncio.wait(
                {t1, t2}, return_when=asyncio.FIRST_COMPLETED
            )
            for p in pending:
                p.cancel()
    except Exception as e:
        log.warning("WS proxy to %s ended: %s", node.name, e)
    finally:
        if not ws_client.closed:
            await ws_client.close()
    return ws_client


async def handle_all(request: web.Request) -> web.StreamResponse:
    pool: ComfyPool = request.app["pool"]
    path = request.path
    if path.startswith("/api/"):
        path = path[len("/api"):]

    if request.method == "OPTIONS":
        return web.Response(status=204, headers=_cors())
    if request.method == "GET" and path == "/health":
        online_cnt = sum(1 for n in pool.nodes.values() if n.online)
        return web.json_response(
            {"status": "ok", "service": "comfy-pool", "online_nodes": online_cnt},
            headers=_cors(),
        )

    is_ws = (
        path == "/ws" and request.headers.get("Upgrade", "").lower() == "websocket"
    )
    allow_qs = is_ws or (request.method == "GET" and path in ("/view", "/viewvideo", "/vhs/viewvideo"))
    provided = _extract_key(request, allow_query=allow_qs)
    if not provided or not hmac.compare_digest(provided.encode(), POOL_API_KEY.encode()):
        return web.json_response(
            {"error": {"message": "Invalid or missing API key (comfy-pool)", "type": "auth_error"}},
            status=401,
            headers=_cors(),
        )

    allowed = any(m == request.method and p.match(path) for m, p in ALLOWED_PATTERNS)
    if not allowed:
        return web.json_response(
            {"error": {"message": f"Path not allowed: {request.method} {path}"}},
            status=403,
            headers=_cors(),
        )

    # Pool live status endpoint
    if request.method == "GET" and path == "/pool/status":
        return web.json_response(
            {"nodes": [n.to_dict() for n in pool.nodes.values()]},
            headers=_cors(),
        )

    explicit_node = request.headers.get("X-Comfy-Node") or request.query.get("node")
    tag = request.headers.get("X-Comfy-Tag") or request.query.get("tag")
    session_id = request.headers.get("X-Comfy-Session") or request.query.get("clientId")

    # 1. POST /prompt -> smart pick node & record prompt_id -> node
    if request.method == "POST" and path == "/prompt":
        body = await request.read()
        client_id = session_id
        try:
            payload = json.loads(body.decode("utf-8"))
            if not session_id and isinstance(payload, dict) and payload.get("client_id"):
                client_id = str(payload["client_id"])
        except Exception:
            payload = None

        node = pool.select_node(explicit_node=explicit_node, tag=tag, client_id=client_id)
        if not node:
            return web.json_response(
                {"error": {"message": "No matching online ComfyUI node available"}},
                status=503,
                headers=_cors(),
            )
        headers = {
            k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP
        }
        headers.update(node.auth_headers())
        async with request.app["session"].post(
            f"{node.url}/prompt",
            headers=headers,
            data=body,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as up:
            resp_body = await up.read()
            if up.status == 200:
                try:
                    data = json.loads(resp_body.decode("utf-8"))
                    pid = data.get("prompt_id")
                    if pid:
                        pool.prompt_to_node.put(pid, node.name)
                        if client_id:
                            pool.client_to_node.put(client_id, node.name)
                            pool.prompt_to_session.put(pid, client_id)
                        if isinstance(payload, dict) and payload.get('client_id'):
                            pool.client_to_node.put(str(payload['client_id']), node.name)
                        node.queue_pending += 1
                        log.info("Dispatched prompt %s -> %s (tag=%s)", pid[:8], node.name, tag)
                except Exception:
                    pass
            rh = _cors()
            rh["X-Comfy-Node"] = node.name
            rh["Content-Type"] = up.headers.get("Content-Type", "application/json")
            return web.Response(status=up.status, body=resp_body, headers=rh)

    # 2. GET /history/{prompt_id} -> stateful route back to the exact PC
    m_hist = re.match(r"^/history/([^/]+)$", path)
    if request.method == "GET" and m_hist:
        pid = m_hist.group(1)
        target = explicit_node or pool.prompt_to_node.get(pid)
        candidates = [n for n in pool.nodes.values() if n.online and (not target or n.name == target)]
        if not candidates:
            raise web.HTTPServiceUnavailable(text="History node offline", headers=_cors())
        failed = False
        for n in candidates:
            try:
                async with request.app["session"].get(
                    f"{n.url}/history/{pid}",
                    headers=n.auth_headers(),
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as up:
                    if up.status == 200:
                        data = await up.json()
                        if isinstance(data.get(pid), dict):
                            pool.remember_history(pid, data[pid], n, session_id)
                            rh = _cors()
                            rh["X-Comfy-Node"] = n.name
                            return web.json_response(data, headers=rh)
                    elif up.status != 404:
                        failed = True
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
                failed = True
        if failed:
            raise web.HTTPBadGateway(text="History lookup incomplete", headers=_cors())
        return web.json_response({}, headers=_cors())

    if request.method == 'POST' and path == '/interrupt':
        body = await request.read()
        try:
            payload = json.loads(body or b'{}')
        except ValueError as exc:
            raise web.HTTPBadRequest(text='Invalid interrupt payload', headers=_cors()) from exc
        if not isinstance(payload, dict):
            raise web.HTTPBadRequest(text='Expected object', headers=_cors())
        pid = payload.get('prompt_id')
        target = explicit_node or (pool.prompt_to_node.get(str(pid)) if pid else pool.client_to_node.get(session_id))
        if not target:
            raise web.HTTPConflict(text='Unknown task, specify X-Comfy-Node', headers=_cors())
        node = pool.select_node(explicit_node=target)
        if not node:
            raise web.HTTPServiceUnavailable(text='Task node offline', headers=_cors())
        return await _forward_http(request, node, body)

    # 3. POST /upload/image or /upload/mask -> pin session/filename to node
    if request.method == "POST" and path.startswith("/upload/"):
        node = pool.select_node(explicit_node=explicit_node, tag=tag, client_id=session_id)
        if not node:
            return web.json_response(
                {"error": {"message": "No matching online ComfyUI node available"}},
                status=503,
                headers=_cors(),
            )
        if request.content_length and request.content_length > request.client_max_size:
            raise web.HTTPRequestEntityTooLarge(max_size=request.client_max_size, actual_size=request.content_length)

        async def upload_chunks():
            total = 0
            async for chunk in request.content.iter_chunked(65536):
                total += len(chunk)
                if total > request.client_max_size:
                    raise web.HTTPRequestEntityTooLarge(max_size=request.client_max_size, actual_size=total)
                yield chunk

        headers = {
            k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP
        }
        headers.update(node.auth_headers())
        try:
            up = await request.app["session"].post(
                f"{node.url}{path}",
                headers=headers,
                data=upload_chunks(),
                timeout=aiohttp.ClientTimeout(total=120),
            )
        except aiohttp.ClientError as exc:
            if isinstance(exc.__cause__, web.HTTPRequestEntityTooLarge):
                raise exc.__cause__
            raise web.HTTPBadGateway(text="Upload upstream unavailable", headers=_cors()) from exc
        async with up:
            resp_body = await up.read()
            if up.status == 200:
                try:
                    info = json.loads(resp_body.decode("utf-8"))
                    if info.get("name"):
                        info.setdefault('type', 'input')
                        pool.remember_file(info, node, session_id)
                    if session_id:
                        pool.client_to_node.put(session_id, node.name)
                except Exception:
                    pass
            rh = _cors()
            rh["X-Comfy-Node"] = node.name
            rh["Content-Type"] = up.headers.get("Content-Type", "application/json")
            return web.Response(status=up.status, body=resp_body, headers=rh)

    # 4. GET /view or /viewvideo -> stream image/video from pinned/online node
    if request.method == "GET" and path in ("/view", "/viewvideo", "/vhs/viewvideo"):
        pid = request.query.get('prompt_id')
        key = (request.query.get('type', 'output'), request.query.get('subfolder', ''),
               request.query.get('filename', ''))
        target = explicit_node or pool.prompt_to_node.get(pid)
        if not target:
            for scope in [('prompt', pid), ('session', session_id), ('global', '*')]:
                if not scope[1]:
                    continue
                matches = pool.file_to_node.get((scope, key), set())
                if len(matches) > 1:
                    raise web.HTTPConflict(text='Ambiguous file, specify X-Comfy-Node', headers=_cors())
                target = next(iter(matches), None)
                if scope[0] == 'session':
                    target = target or pool.client_to_node.get(session_id)
                # Never silently downgrade an unknown task/session to a global filename.
                if target or scope[0] in ('prompt', 'session'):
                    break
        if not target and len(pool.nodes) == 1:
            target = next(iter(pool.nodes))
        if not target:
            raise web.HTTPConflict(text='Unknown file, specify X-Comfy-Node or query history', headers=_cors())
        node = pool.select_node(explicit_node=target)
        if not node:
            raise web.HTTPServiceUnavailable(text='File node offline', headers=_cors())
        return await _forward_http(request, node)

    # 5. WebSocket /ws -> pin clientId to selected online node
    if is_ws:
        node = pool.select_node(explicit_node=explicit_node, tag=tag, client_id=session_id)
        if not node:
            return web.json_response(
                {"error": {"message": "No matching online ComfyUI node available"}},
                status=503,
                headers=_cors(),
            )
        if session_id:
            pool.client_to_node.put(session_id, node.name)
        return await _forward_ws(request, node)

    # 6. All other read/control paths (/system_stats, /object_info, /queue, /interrupt, /models...)
    node = pool.select_node(explicit_node=explicit_node, tag=tag, client_id=session_id)
    if not node:
        return web.json_response(
            {"error": {"message": "No matching online ComfyUI node available"}},
            status=503,
            headers=_cors(),
        )
    return await _forward_http(request, node)


def _load_nodes(path: str) -> List[ComfyNode]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return [ComfyNode(item) for item in cfg.get("nodes", [])]


async def create_app() -> web.Application:
    app = web.Application(client_max_size=256 * 1024 * 1024)

    async def on_startup(app: web.Application):
        connector = aiohttp.TCPConnector(limit=128, keepalive_timeout=30)
        app["session"] = aiohttp.ClientSession(connector=connector)
        nodes = _load_nodes(NODES_FILE)
        pool = ComfyPool(nodes, app["session"])
        app["pool"] = pool
        await pool.probe_all()
        app["probe_task"] = asyncio.create_task(pool.probe_loop())

    async def on_cleanup(app: web.Application):
        app["probe_task"].cancel()
        await app["session"].close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle_all)
    return app


def main():
    log.info("Starting ComfyUI Pool Dispatcher on %s:%d (nodes=%s)", POOL_HOST, POOL_PORT, NODES_FILE)
    web.run_app(
        create_app(),
        host=POOL_HOST,
        port=POOL_PORT,
        access_log=None,
        handler_cancellation=True,
    )


if __name__ == "__main__":
    main()
