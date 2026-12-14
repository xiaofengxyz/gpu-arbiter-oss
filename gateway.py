#!/usr/bin/env python3
"""
Dual Dedicated Port API-Key Gateway for Local Node (pc1):
- Port 8082 (LLM_PORT):   LLM OpenAI/Anthropic APIs only (LLM_API_KEY) -> GPU Arbiter (:8081)
- Port 8083 (COMFY_PORT): ComfyUI native root APIs only (COMFY_API_KEY) -> ComfyUI (:8188)
                          + read-only /arbiter_hint for cloud multi-node dispatcher.

Supports images & videos (/prompt, /queue, /history, /view, /viewvideo, /upload/image, /ws,
and /api/* prefixed routes), strict independent API keys, CORS, SSE/WebSocket streaming,
optional native TLS, and blocks all internal arbiter control endpoints.
"""

import asyncio
import hmac
import logging
import os
import re
import ssl
from urllib.parse import urlencode

import aiohttp
from aiohttp import WSMsgType, web

from proxy_io import streaming_body

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [gpu-gateway] %(levelname)s %(message)s",
)
log = logging.getLogger("gpu-gateway")

GATEWAY_HOST = os.environ.get("GATEWAY_HOST", "127.0.0.1")
LLM_PORT = int(os.environ.get("LLM_PORT", "8082"))
COMFY_PORT = int(os.environ.get("COMFY_PORT", "8083"))
ARBITER_UPSTREAM = os.environ.get("ARBITER_UPSTREAM", "http://127.0.0.1:8081").rstrip("/")
COMFY_UPSTREAM = os.environ.get("COMFY_UPSTREAM", "http://127.0.0.1:8188").rstrip("/")
TLS_CERT_FILE = os.environ.get("TLS_CERT_FILE", "").strip()
TLS_KEY_FILE = os.environ.get("TLS_KEY_FILE", "").strip()

LLM_API_KEY = os.environ.get("LLM_API_KEY", "").strip()
COMFY_API_KEY = os.environ.get("COMFY_API_KEY", "").strip()

if not LLM_API_KEY or not COMFY_API_KEY:
    raise RuntimeError("Both LLM_API_KEY and COMFY_API_KEY must be set in environment!")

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

LLM_ALLOWED_EXACT = {
    ("GET", "/v1/models"),
    ("GET", "/models"),
    ("GET", "/props"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/completions"),
    ("POST", "/v1/embeddings"),
    ("POST", "/v1/responses"),
    ("POST", "/v1/messages"),
    ("POST", "/v1/messages/count_tokens"),
}

COMFY_ALLOWED_PATTERNS = [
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
    ("POST", re.compile(r"^/free$")),
    ("POST", re.compile(r"^/upload/(image|mask)$")),
    ("GET", re.compile(r"^/ws$")),
]


def _extract_api_key(request: web.Request, allow_query: bool = False) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    x_key = request.headers.get("X-API-Key", "").strip()
    if x_key:
        return x_key
    if allow_query:
        q_key = request.query.get("api_key", "").strip()
        if q_key:
            return q_key
    return ""


def _check_key(provided: str, expected: str) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _cors_headers() -> dict:
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Authorization, Content-Type, X-API-Key, X-Comfy-Node, X-Comfy-Tag, X-Comfy-Session",
    }


def _unauthorized(realm: str) -> web.Response:
    return web.json_response(
        {"error": {"message": f"Invalid or missing API key ({realm})", "type": "auth_error"}},
        status=401,
        headers=_cors_headers(),
    )


def _strip_query_api_key(request: web.Request) -> str:
    pairs = [(k, v) for k, v in request.query.items() if k != "api_key"]
    return ("?" + urlencode(pairs)) if pairs else ""


async def _proxy_http(
    request: web.Request,
    upstream_base: str,
    upstream_path: str,
    strip_api_key_qs: bool = False,
) -> web.StreamResponse:
    session: aiohttp.ClientSession = request.app["session"]
    qs = _strip_query_api_key(request) if strip_api_key_qs else (
        ("?" + request.query_string) if request.query_string else ""
    )
    target_url = f"{upstream_base}{upstream_path}{qs}"
    body = streaming_body(request)
    fwd_headers = {
        k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP
    }
    timeout = aiohttp.ClientTimeout(total=None, connect=30, sock_read=None)
    try:
        upstream = await session.request(
            request.method, target_url, headers=fwd_headers, data=body,
            timeout=timeout, allow_redirects=False,
        )
    except aiohttp.ClientError as exc:
        if isinstance(exc.__cause__, web.HTTPRequestEntityTooLarge):
            raise exc.__cause__
        raise web.HTTPBadGateway(text="Upstream unavailable") from exc
    async with upstream:
        resp_headers = {
            k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP
        }
        resp_headers.update(_cors_headers())
        resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
        await resp.prepare(request)
        async for chunk in upstream.content.iter_any():
            if chunk:
                await resp.write(chunk)
        await resp.write_eof()
        return resp


async def _proxy_comfy_ws(request: web.Request) -> web.WebSocketResponse:
    session: aiohttp.ClientSession = request.app["session"]
    qs = _strip_query_api_key(request)
    ws_base = COMFY_UPSTREAM.replace("http://", "ws://").replace("https://", "wss://")
    target_url = f"{ws_base}/ws{qs}"

    ws_client = web.WebSocketResponse(heartbeat=30.0)
    await ws_client.prepare(request)

    try:
        async with session.ws_connect(target_url, heartbeat=30.0) as ws_up:
            async def client_to_up():
                async for msg in ws_client:
                    if msg.type == WSMsgType.TEXT:
                        await ws_up.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await ws_up.send_bytes(msg.data)
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                        break

            async def up_to_client():
                async for msg in ws_up:
                    if msg.type == WSMsgType.TEXT:
                        await ws_client.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await ws_client.send_bytes(msg.data)
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                        break

            t1 = asyncio.create_task(client_to_up())
            t2 = asyncio.create_task(up_to_client())
            _, pending = await asyncio.wait(
                {t1, t2}, return_when=asyncio.FIRST_COMPLETED
            )
            for p in pending:
                p.cancel()
    except Exception as e:
        log.warning("ComfyUI WS proxy ended: %s", e)
    finally:
        if not ws_client.closed:
            await ws_client.close()
    return ws_client


# ---------------- LLM App (port 8082) ----------------

async def handle_llm(request: web.Request) -> web.StreamResponse:
    path = request.path
    if request.method == "OPTIONS":
        return web.Response(status=204, headers=_cors_headers())
    if request.method == "GET" and path == "/health":
        return web.json_response(
            {"status": "ok", "service": "llm-gateway"}, headers=_cors_headers()
        )
    sub_path = path[len("/llm"):] if path.startswith("/llm/") else path
    if (request.method, sub_path) not in LLM_ALLOWED_EXACT:
        return web.json_response(
            {"error": {"message": "Not found"}}, status=404, headers=_cors_headers()
        )
    key = _extract_api_key(request, allow_query=False)
    if not _check_key(key, LLM_API_KEY):
        return _unauthorized("llm")
    return await _proxy_http(request, ARBITER_UPSTREAM, sub_path)


# ---------------- ComfyUI App (port 8083) ----------------

async def handle_comfy(request: web.Request) -> web.StreamResponse:
    path = request.path
    if request.method == "OPTIONS":
        return web.Response(status=204, headers=_cors_headers())
    if request.method == "GET" and path == "/health":
        return web.json_response(
            {"status": "ok", "service": "comfy-gateway"}, headers=_cors_headers()
        )

    # Support native root (/prompt, /ws), /api/* prefix, and legacy /comfy/* prefix
    sub_path = path[len("/comfy"):] if path.startswith("/comfy/") else path
    if sub_path.startswith("/api/"):
        sub_path = sub_path[len("/api"):]
    is_ws = (
        sub_path == "/ws"
        and request.headers.get("Upgrade", "").lower() == "websocket"
    )
    allow_qs = is_ws or (
        request.method == "GET" and sub_path in ("/view", "/viewvideo", "/vhs/viewvideo")
    )
    key = _extract_api_key(request, allow_query=allow_qs)
    if not _check_key(key, COMFY_API_KEY):
        return _unauthorized("comfy")

    # Read-only arbiter hint for cloud multi-node ComfyUI scheduler
    if request.method == "GET" and sub_path == "/arbiter_hint":
        session: aiohttp.ClientSession = request.app["session"]
        try:
            async with session.get(
                f"{ARBITER_UPSTREAM}/arbiter/status",
                timeout=aiohttp.ClientTimeout(total=3),
            ) as resp:
                if resp.status == 200:
                    st = await resp.json()
                    llm_busy = (
                        (st.get("llm_active", 0) > 0)
                        or (st.get("llm_waiting", 0) > 0)
                        or (st.get("grace_remaining_s", 0) > 0)
                    )
                    llm_loaded = st.get("owner") == "llm"
                    return web.json_response(
                        {"llm_busy": llm_busy, "llm_loaded": llm_loaded},
                        headers=_cors_headers(),
                    )
        except Exception:
            pass
        return web.json_response(
            {"llm_busy": False, "llm_loaded": False}, headers=_cors_headers()
        )

    allowed = any(
        m == request.method and pat.match(sub_path)
        for m, pat in COMFY_ALLOWED_PATTERNS
    )
    if not allowed:
        return web.json_response(
            {"error": {"message": f"ComfyUI path not allowed: {request.method} {sub_path}"}},
            status=403,
            headers=_cors_headers(),
        )

    if is_ws:
        return await _proxy_comfy_ws(request)
    return await _proxy_http(request, COMFY_UPSTREAM, sub_path, strip_api_key_qs=True)


def _build_ssl_context():
    if not TLS_CERT_FILE and not TLS_KEY_FILE:
        return None
    if not (TLS_CERT_FILE and TLS_KEY_FILE):
        raise RuntimeError("Both TLS_CERT_FILE and TLS_KEY_FILE must be set together")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=TLS_CERT_FILE, keyfile=TLS_KEY_FILE)
    return ctx


async def run_servers():
    ssl_ctx = _build_ssl_context()
    scheme = "https" if ssl_ctx else "http"
    connector = aiohttp.TCPConnector(limit=64, keepalive_timeout=30)
    session = aiohttp.ClientSession(connector=connector)

    llm_app = web.Application(client_max_size=256 * 1024 * 1024)
    llm_app["session"] = session
    llm_app.router.add_route("*", "/{tail:.*}", handle_llm)

    comfy_app = web.Application(client_max_size=256 * 1024 * 1024)
    comfy_app["session"] = session
    comfy_app.router.add_route("*", "/{tail:.*}", handle_comfy)

    llm_runner = web.AppRunner(llm_app, access_log=None, handler_cancellation=True)
    comfy_runner = web.AppRunner(comfy_app, access_log=None, handler_cancellation=True)
    await llm_runner.setup()
    await comfy_runner.setup()

    llm_site = web.TCPSite(llm_runner, GATEWAY_HOST, LLM_PORT, ssl_context=ssl_ctx)
    comfy_site = web.TCPSite(comfy_runner, GATEWAY_HOST, COMFY_PORT, ssl_context=ssl_ctx)
    await llm_site.start()
    await comfy_site.start()

    log.info("LLM Gateway listening on %s://%s:%d -> %s", scheme, GATEWAY_HOST, LLM_PORT, ARBITER_UPSTREAM)
    log.info("ComfyUI Gateway listening on %s://%s:%d -> %s", scheme, GATEWAY_HOST, COMFY_PORT, COMFY_UPSTREAM)

    stop_event = asyncio.Event()
    try:
        await stop_event.wait()
    finally:
        await llm_runner.cleanup()
        await comfy_runner.cleanup()
        await session.close()


def main():
    try:
        asyncio.run(run_servers())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
