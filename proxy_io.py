"""Bounded request forwarding for the local gateway and arbiter."""
import asyncio
import tempfile
from contextlib import asynccontextmanager

from aiohttp import web

CHUNK_SIZE = 64 * 1024
SPOOL_THRESHOLD = 1024 * 1024


async def chunks(request):
    total = 0
    async for chunk in request.content.iter_chunked(CHUNK_SIZE):
        total += len(chunk)
        if total > request.client_max_size:
            raise web.HTTPRequestEntityTooLarge(max_size=request.client_max_size, actual_size=total)
        yield chunk


def streaming_body(request):
    size = request.content_length
    if size is not None and size > request.client_max_size:
        raise web.HTTPRequestEntityTooLarge(max_size=request.client_max_size, actual_size=size)
    return chunks(request) if request.can_read_body else None


async def _iter_spooled_body(body):
    """异步分块读取缓冲文件，兼容全平台与 Python 3.10+ 且不阻塞事件循环。"""
    while True:
        chunk = await asyncio.to_thread(body.read, CHUNK_SIZE)
        if not chunk:
            break
        yield chunk


@asynccontextmanager
async def queued_body(request, slots):
    if slots.locked():
        raise web.HTTPTooManyRequests(text="LLM request queue full", headers={"Retry-After": "2"})
    async with slots:
        if not request.can_read_body:
            yield None
            return
        with tempfile.SpooledTemporaryFile(max_size=SPOOL_THRESHOLD) as body:
            async for chunk in streaming_body(request):
                if body.tell() + len(chunk) > SPOOL_THRESHOLD:
                    await asyncio.to_thread(body.write, chunk)
                else:
                    body.write(chunk)
            body.seek(0)
            yield _iter_spooled_body(body)
