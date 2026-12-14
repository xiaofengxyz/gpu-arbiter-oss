from contextlib import AsyncExitStack
import importlib.util
import os
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer, TestClient

spec = importlib.util.spec_from_file_location('pool', 'cloud-deploy/comfy_pool.py')
pool = importlib.util.module_from_spec(spec)
with patch.dict(os.environ, COMFY_API_KEY='fake'):
    spec.loader.exec_module(pool)


class PoolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # 兼容 Python 3.10（enterAsyncContext 在 Python 3.11 引入）
        if not hasattr(self, 'enterAsyncContext'):
            self._async_stack = AsyncExitStack()
            self.addAsyncCleanup(self._async_stack.aclose)
            self.enterAsyncContext = self._async_stack.enter_async_context
        self.calls = []
        nodes = []
        for name in ['a', 'b']:
            async def backend(req, name=name):
                body = await req.read()
                self.calls.append((name, req.path, body))
                if req.path.startswith('/history/'):
                    pid = req.path.split('/')[-1]
                    history = {'outputs': {'12': {'images': [{'filename': 'same.png'}]}}}
                    return web.json_response({pid: history} if pid == name else {})
                if req.path == '/upload/image':
                    return web.json_response({'name': 'uploaded.png'})
                if req.path == '/prompt':
                    return web.json_response({'prompt_id': name})
                return web.Response(text=name, status=404 if 'missing' in req.query else 200)

            app = web.Application()
            app.router.add_route('*', '/{tail:.*}', backend)
            server = await self.enterAsyncContext(TestServer(app))
            node = pool.ComfyNode({'name': name, 'url': str(server.make_url('/'))})
            node.online = True
            nodes.append(node)
        nodes[1].queue_running = 1
        app = web.Application()
        app['session'] = await self.enterAsyncContext(aiohttp.ClientSession())
        self.pool = app['pool'] = pool.ComfyPool(nodes, app['session'])
        app.router.add_route('*', '/{tail:.*}', pool.handle_all)
        self.client = await self.enterAsyncContext(TestClient(TestServer(app), headers={'X-API-Key': 'fake'}))

    async def test_recover_and_interrupt(self):
        response = await self.client.get('/api/history/b')
        self.assertIn('b', await response.json())
        self.assertEqual(self.pool.prompt_to_node.get('b'), 'b')
        response = await self.client.post('/interrupt', json={'prompt_id': 'b'})
        self.assertEqual(await response.text(), 'b')
        response = await self.client.post('/interrupt', json={'prompt_id': 'unknown'})
        self.assertEqual(response.status, 409)
        self.assertEqual(len(self.calls), 3)

    async def test_colliding_outputs(self):
        for pid in ['a', 'b']:
            await self.client.get('/history/' + pid)
        response = await self.client.get('/view?filename=same.png')
        self.assertEqual(response.status, 409)
        response = await self.client.get('/view?filename=same.png&prompt_id=b')
        self.assertEqual(await response.text(), 'b')

    async def test_no_fallback(self):
        result = await self.client.get('/view?filename=same.png&node=b&missing=1')
        self.assertEqual(result.status, 404)
        self.pool.nodes['b'].online = False
        result = await self.client.get('/view?filename=same.png&node=b')
        self.assertEqual(result.status, 503)
        self.assertEqual(len(self.calls), 1)

    async def test_unknown_task_does_not_match_global_name(self):
        await self.client.get('/history/a')
        response = await self.client.get('/view?filename=same.png&prompt_id=unknown')
        self.assertEqual(response.status, 409)
        self.assertEqual(len(self.calls), 1)

    async def test_session_pins_upload_prompt_view(self):
        headers = {'X-Comfy-Session': 'session'}
        body = b'x' * 150000
        upload = await self.client.post('/upload/image?node=b', data=body, headers=headers)
        self.assertEqual(upload.status, 200)
        self.assertEqual(self.calls[0][2], body)
        result = await self.client.post('/prompt', json={'client_id': 'other'}, headers=headers)
        self.assertEqual(result.headers['X-Comfy-Node'], 'b')
        result = await self.client.get('/view?filename=out.png', headers=headers)
        self.assertEqual(await result.text(), 'b')

    async def test_chunked_upload_limit_returns_413(self):
        self.client.server.app._client_max_size = 128 * 1024

        async def parts():
            for _ in range(4):
                yield b'z' * 65536

        response = await self.client.post('/upload/image?node=b', data=parts())
        self.assertEqual(response.status, 413)
