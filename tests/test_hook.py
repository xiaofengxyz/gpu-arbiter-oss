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
        self.hook.TELA_URL = ''
        self.enterContext(patch.object(arbiter, 'TELA_UPSTREAM', ''))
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

    async def test_tela_and_native_cross_engine_handoff(self):
        tela_freed = []
        tela_app = web.Application()

        async def handle_free(request):
            tela_freed.append(True)
            return web.json_response({"ok": True})

        tela_app.router.add_post('/free', handle_free)
        tela_server = await self.enterAsyncContext(TestServer(tela_app))
        tela_url = str(tela_server.make_url('/')).rstrip('/')
        self.hook.TELA_URL = tela_url

        self.ps.prompt_queue.get_tasks_remaining.return_value = 2
        tela_prompt = {"1": {"class_type": "TelaVideoRender", "inputs": {}}}
        native_prompt = {"1": {"class_type": "UNETLoader", "inputs": {}}}

        # 1. Tela 工作流执行前卸载 ComfyUI 热模型，不预先 /free tela
        await self.hook.execute(self.executor, tela_prompt, 't1')
        self.mm.unload_all_models.assert_called_once()
        self.assertEqual(len(tela_freed), 0)

        # 2. 原生 ComfyUI 工作流执行前调用 POST /free 停放 tela 显存
        self.mm.unload_all_models.reset_mock()
        await self.hook.execute(self.executor, native_prompt, 'n1')
        self.mm.unload_all_models.assert_not_called()
        self.assertEqual(len(tela_freed), 1)

        # 3. 切换至 LLM 前，arbiter 也会尽最大努力通知 tela /free
        with patch.object(arbiter, 'TELA_UPSTREAM', tela_url):
            await asyncio.wait_for(self.a.acquire_llm(), 1)
            await self.a.release_llm()
        self.assertEqual(len(tela_freed), 2)

    async def test_standalone_tela_vram_handoff_hook(self):
        tela_freed = []
        tela_app = web.Application()

        async def handle_free(request):
            tela_freed.append(True)
            return web.json_response({"ok": True})

        tela_app.router.add_post('/free', handle_free)
        tela_server = await self.enterAsyncContext(TestServer(tela_app))
        tela_url = str(tela_server.make_url('/')).rstrip('/')

        standalone_exec = MagicMock()
        standalone_exec.execute = AsyncMock(return_value='standalone_ok')
        del standalone_exec.execute_async
        standalone_mm = MagicMock()
        modules = {
            'execution': SimpleNamespace(PromptExecutor=standalone_exec),
            'comfy': SimpleNamespace(model_management=standalone_mm),
            'comfy.model_management': standalone_mm,
        }
        spec = importlib.util.spec_from_file_location(
            'tela_vram_handoff_test', 'comfyui_hook/tela_vram_handoff/__init__.py'
        )
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(mod)
        mod.TELA_URL = tela_url

        res1 = await mod._wrapped_execute(
            standalone_exec, {"1": {"class_type": "TelaImageRender"}}, 'p1'
        )
        self.assertEqual(res1, 'standalone_ok')
        standalone_mm.unload_all_models.assert_called_once()
        self.assertEqual(len(tela_freed), 0)

        standalone_mm.unload_all_models.reset_mock()
        res2 = await mod._wrapped_execute(
            standalone_exec, {"1": {"class_type": "CheckpointLoaderSimple"}}, 'p2'
        )
        self.assertEqual(res2, 'standalone_ok')
        standalone_mm.unload_all_models.assert_not_called()
        self.assertEqual(len(tela_freed), 1)
