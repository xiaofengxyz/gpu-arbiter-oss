import asyncio
from contextlib import AsyncExitStack, ExitStack
import os
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import arbiter
import proxy_io

with patch.dict(os.environ, LLM_API_KEY='fake', COMFY_API_KEY='fake'):
    import gateway


class ProxyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # 兼容 Python 3.10（enterContext / enterAsyncContext 在 Python 3.11 引入）
        if not hasattr(self, 'enterAsyncContext'):
            self._async_stack = AsyncExitStack()
            self.addAsyncCleanup(self._async_stack.aclose)
            self.enterAsyncContext = self._async_stack.enter_async_context
        if not hasattr(self, 'enterContext'):
            self._sync_stack = ExitStack()
            self.addCleanup(self._sync_stack.close)
            self.enterContext = self._sync_stack.enter_context
        self.received = []

        async def echo(request):
            data = await request.read()
            self.received.append((request.path, data, request.content_type))
            return web.Response(body=data)

        app = web.Application(client_max_size=4 * 1024 * 1024)
        app.router.add_route('*', '/{tail:.*}', echo)
        backend = await self.enterAsyncContext(TestServer(app))
        url = str(backend.make_url('/')).rstrip('/')
        self.enterContext(patch.object(arbiter, 'LLAMA_UPSTREAM', url))
        self.enterContext(patch.object(arbiter, 'TELA_UPSTREAM', ''))
        self.enterContext(patch.object(gateway, 'COMFY_UPSTREAM', url))
        self.enterContext(patch.object(arbiter, 'LLM_MAX_REQUESTS', 1))
        app = await arbiter.create_app()
        router = await self.enterAsyncContext(TestServer(app))
        self.slots = app['slots']
        self.a = app['arbiter']
        await self.a.reset_comfy(1)
        self.enterContext(patch.object(gateway, 'ARBITER_UPSTREAM', str(router.make_url('/')).rstrip('/')))
        app = web.Application(client_max_size=3 * 1024 * 1024)
        app['session'] = await self.enterAsyncContext(aiohttp.ClientSession())
        app.router.add_post('/v1/chat/completions', gateway.handle_llm)
        app.router.add_post('/upload/image', gateway.handle_comfy)
        self.client = await self.enterAsyncContext(TestClient(TestServer(app), headers={'X-API-Key': 'fake'}))

    async def test_large_body(self):
        data = b'{"image":"' + b'x' * (2 * proxy_io.SPOOL_THRESHOLD) + b'"}'
        async with self.client.post('/v1/chat/completions', data=data,
                                    headers={'Content-Type': 'application/json'}) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.read(), data)
        self.assertEqual(self.received[0][2], 'application/json')
        self.assertFalse(self.slots.locked())
        self.assertEqual(self.a.llm_active, 0)

    async def test_busy_queue(self):
        async with self.slots:
            response = await self.client.post('/v1/chat/completions', json={'example': 1})
            self.assertEqual(response.status, 429)
            self.assertFalse(self.received)

    async def test_upload(self):
        async def parts():
            for _ in range(5):
                yield b'y' * 65536
                await asyncio.sleep(0)
        response = await self.client.post('/upload/image', data=parts())
        self.assertEqual(await response.read(), b'y' * (5 * 65536))

    async def test_upload_limit(self):
        response = await self.client.post('/upload/image', data=b'x' * (3 * 1024 * 1024 + 1))
        self.assertEqual(response.status, 413)
        self.assertFalse(self.received)
