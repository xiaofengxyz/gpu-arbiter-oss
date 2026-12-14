import asyncio
from contextlib import AsyncExitStack, ExitStack
import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import arbiter


class HookTests(unittest.IsolatedAsyncioTestCase):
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
        app = await arbiter.create_app()
        self.client = await self.enterAsyncContext(TestClient(TestServer(app)))
        self.a = app['arbiter']
        self.a._unload_all_llm_models = AsyncMock()
        self.executor = MagicMock()
        self.executor.execute_async = AsyncMock(return_value='executed')
        self.mm = MagicMock()
        self.mm.loaded_models.return_value = []
        self.ps = SimpleNamespace(app=web.Application(), routes=web.RouteTableDef(), prompt_queue=MagicMock())
        self.ps.prompt_queue.get_tasks_remaining.return_value = 1
        modules = {
            'server': SimpleNamespace(PromptServer=SimpleNamespace(instance=self.ps)),
            'execution': SimpleNamespace(PromptExecutor=self.executor, PromptRun=MagicMock()),
            'torch': MagicMock(), 'comfy': SimpleNamespace(model_management=self.mm),
            'comfy.model_management': self.mm,
        }
        spec = importlib.util.spec_from_file_location('hook', 'comfyui_hook/gpu_arbiter_hook/__init__.py')
        self.hook = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(self.hook)
        self.hook.ARBITER_URL = str(self.client.make_url('/')).rstrip('/')
        self.ps.app.add_routes(self.ps.routes)
        upstream = await self.enterAsyncContext(TestServer(self.ps.app))
        self.enterContext(patch.object(arbiter, 'COMFY_UPSTREAM', str(upstream.make_url('/')).rstrip('/')))

    async def test_execute_and_release(self):
        cpu_model = MagicMock()
        cpu_model.current_loaded_device.return_value.type = 'cpu'
        self.mm.loaded_models.return_value = [cpu_model]
        result = await self.hook.execute(self.executor, {}, 'a')
        self.assertEqual(result, 'executed')
        self.mm.unload_all_models.assert_called_once()
        self.assertEqual(self.a.owner, 'none')

    async def test_warm_switch(self):
        self.ps.prompt_queue.get_tasks_remaining.return_value = 2
        await self.hook.execute(self.executor, {}, 'a')
        self.mm.unload_all_models.assert_not_called()
        await asyncio.wait_for(self.a.acquire_llm(), 1)
        self.mm.unload_all_models.assert_called_once()
        self.assertEqual(self.a.owner, 'llm')

    async def test_arbiter_restart(self):
        fresh = arbiter.GPUArbiter(self.a.session, sync_on_start=True)
        self.hook._running = True
        with self.assertRaises(web.HTTPServiceUnavailable):
            await fresh.acquire_llm()
        self.assertEqual(fresh.llm_active, 0)
        self.hook._running = False
        self.ps.prompt_queue.get_tasks_remaining.return_value = 2
        await self.hook.execute(self.executor, {}, 'a')
        await fresh.acquire_llm()
        self.mm.unload_all_models.assert_called_once()
        self.assertEqual(fresh.owner, 'llm')

    async def test_failed_acquire_does_not_run(self):
        self.a._unload_all_llm_models.side_effect = TimeoutError()
        run = await self.hook.execute(self.executor, {}, 'a')
        self.assertFalse(run.success)
        self.hook._original.assert_not_awaited()

    async def test_lost_release(self):
        post = self.hook._post

        async def lost_release(session, action, payload):
            if action == 'release':
                raise TimeoutError()
            return await post(session, action, payload)

        with patch.object(self.hook, '_post', lost_release), self.assertLogs('gpu_arbiter_hook', level='ERROR'):
            await self.hook.execute(self.executor, {}, 'a')
        self.assertFalse(self.a.comfy_active)
        self.assertEqual(self.a.owner, 'none')

    async def test_failed_unload_is_not_acknowledged(self):
        gpu_model = MagicMock()
        gpu_model.current_loaded_device.return_value.type = 'cuda'
        self.mm.loaded_models.return_value = [gpu_model]
        with self.assertLogs('gpu_arbiter_hook', level='ERROR'):
            await self.hook.execute(self.executor, {}, 'a')
        self.assertEqual(self.a.owner, 'comfy_error')
        self.assertTrue(self.a.comfy_has_models)
        self.mm.loaded_models.return_value = []
        await asyncio.wait_for(self.a.acquire_llm(), 1)
        self.assertEqual(self.a.owner, 'llm')

    async def test_disconnect_while_waiting(self):
        await self.a.acquire_llm()
        request = asyncio.create_task(self.client.post('/arbiter/comfy/acquire', json={
            'instance': self.hook.INSTANCE, 'prompt_id': 'a'}))

        async def _wait_and_cancel():
            while not self.a.comfy_waiting:
                await asyncio.sleep(0.001)
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            while self.a.comfy_waiting:
                await asyncio.sleep(0.001)

        await asyncio.wait_for(_wait_and_cancel(), timeout=1)
        await self.a.release_llm()
        self.assertFalse(self.a.comfy_active)
