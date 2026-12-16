import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from aiohttp import web
from aiohttp.test_utils import make_mocked_request

import arbiter


def reply(body, status=200):
    response = MagicMock(status=status, json=AsyncMock(return_value=body),
                         text=AsyncMock(return_value=str(body)))
    response.__aenter__.return_value = response
    return response


def models(state):
    return reply({'data': [{'id': 'model', 'status': {'value': state}}]})


class Scheduling(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        patcher = patch.object(arbiter, 'TELA_UPSTREAM', '')
        patcher.start()
        self.addCleanup(patcher.stop)
        self.session = MagicMock()
        self.session.get.return_value = models('unloaded')
        self.a = arbiter.GPUArbiter(self.session)

    async def test_list_failure(self):
        self.session.get.return_value = reply({}, 503)
        with self.assertRaises(web.HTTPServiceUnavailable):
            await self.a.acquire_comfy('a')
        self.assertFalse(self.a.comfy_active)

    async def test_unload_failure(self):
        self.session.get.return_value = models('loaded')
        self.session.post.return_value = reply({}, 500)
        with self.assertRaises(web.HTTPServiceUnavailable):
            await self.a.acquire_comfy('a')

    async def test_still_loaded(self):
        self.session.get.return_value = models('loading')
        self.session.post.return_value = reply({'success': True})
        with self.assertRaises(web.HTTPServiceUnavailable):
            await self.a.acquire_comfy('a')

    async def test_cancel_during_unload(self):
        self.a._unload_all_llm_models = asyncio.Event().wait
        task = asyncio.create_task(self.a.acquire_comfy('a'))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(self.a.comfy_active)

    async def test_reset(self):
        await self.a.acquire_llm()
        task = asyncio.create_task(self.a.acquire_comfy('old'))
        await asyncio.sleep(0)
        await self.a.reset_comfy()
        await self.a.release_llm()
        with self.assertRaises(web.HTTPConflict):
            await asyncio.wait_for(task, 1)
        self.assertEqual(self.a.comfy_waiting, 0)
        self.assertFalse(self.a.comfy_active)

    @patch.object(arbiter, 'LLM_GRACE_SECONDS', 0)
    async def test_zero_grace(self):
        await self.a.acquire_llm()
        queued = asyncio.create_task(self.a.acquire_comfy('next'))
        await asyncio.sleep(0)
        await self.a.acquire_llm()
        await self.a.release_llm()
        await asyncio.sleep(0)  # let waiter observe the other active request
        await self.a.release_llm()
        await asyncio.wait_for(queued, 0.3)

    async def test_autoload(self):
        for method, path in [('GET', '/props?model=x'), ('POST', '/tokenize'),
                             ('POST', '/apply-template'), ('POST', '/v1/messages/count_tokens')]:
            self.assertTrue(arbiter.needs_llm_gpu(make_mocked_request(method, path)))
        for path in ['/props', '/v1/models', '/models']:
            self.assertFalse(arbiter.needs_llm_gpu(make_mocked_request('GET', path)))

    async def test_stale_and_duplicate_release(self):
        first = await self.a.acquire_comfy('one')
        self.assertFalse(await self.a.release_comfy('one', True, first))
        self.assertFalse(await self.a.release_comfy('one', False, first))
        second = await self.a.acquire_comfy('two')
        for pid, lease in [('one', first), ('one', second), ('two', first)]:
            with self.assertRaises(web.HTTPConflict):
                await self.a.release_comfy(pid, False, lease)
        self.assertTrue(self.a.comfy_active)
        self.assertTrue(await self.a.release_comfy('two', False, second))
        with self.assertRaises(web.HTTPConflict):
            await self.a.confirm_comfy_unloaded(first)
        self.assertEqual(self.a.owner, 'comfy_unloading')
        await self.a.confirm_comfy_unloaded(second)
        await self.a.confirm_comfy_unloaded(second)
        self.assertEqual(self.a.owner, 'none')

    async def test_warm_unload_fail_and_retry(self):
        old = await self.a.acquire_comfy('warm')
        await self.a.release_comfy('warm', True, old)
        for bad in [reply({}, 500), reply({'unloaded': 'another'})]:
            self.session.post.return_value = bad
            with self.assertRaises(web.HTTPServiceUnavailable):
                await self.a.acquire_llm()
            self.assertTrue(self.a.comfy_has_models)
            self.assertEqual(self.a.llm_waiting, 0)
        self.session.post.return_value = reply({'unloaded': old})
        await self.a.acquire_llm()
        self.assertFalse(self.a.comfy_has_models)

    async def test_cancel_warm_handoff(self):
        lease = await self.a.acquire_comfy('a')
        await self.a.release_comfy('a', True, lease)
        self.a._free_comfy_fallback = asyncio.Event().wait
        task = asyncio.create_task(self.a.acquire_llm())
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.a.llm_waiting, 0)
        await asyncio.wait_for(self.a.acquire_comfy('b'), 1)

    @patch.object(arbiter, 'ACK_TIMEOUT', 0.01)
    async def test_expired_offer(self):
        await self.a.reset_comfy(123)
        offer = await self.a.acquire_comfy('old', 123)
        await asyncio.wait_for(self.a.acquire_llm(), 1)
        with self.assertRaises(web.HTTPConflict):
            await self.a.acknowledge(offer)

    @patch.object(arbiter, 'UNLOAD_TIMEOUT', 0.01)
    async def test_lost_unload_confirmation(self):
        lease = await self.a.acquire_comfy('old')
        await self.a.release_comfy('old', False, lease)
        self.session.post.return_value = reply({}, 500)
        with self.assertRaises(web.HTTPServiceUnavailable):
            await asyncio.wait_for(self.a.acquire_llm(), 1)
        self.assertEqual(self.a.llm_active, 0)
        self.assertEqual(self.a.owner, 'comfy_error')
        self.session.post.return_value = reply({'unloaded': lease})
        await asyncio.wait_for(self.a.acquire_llm(), 1)
        self.assertEqual(self.a.owner, 'llm')

    @patch.object(arbiter, 'LLM_GRACE_SECONDS', 0.02)
    async def test_queue_preemption(self):
        first = await self.a.acquire_comfy('one')
        request = asyncio.create_task(self.a.acquire_llm())
        await asyncio.sleep(0)
        self.assertTrue(await self.a.release_comfy('one', True, first))
        self.assertFalse(request.done())
        await self.a.confirm_comfy_unloaded(first)
        await asyncio.wait_for(request, 1)
        second = asyncio.create_task(self.a.acquire_comfy('two'))
        await asyncio.sleep(0)
        await self.a.release_llm()
        self.assertGreater(self.a.grace_deadline, 0)
        await self.a.acquire_llm()
        self.assertEqual(self.a.grace_deadline, 0)
        await self.a.release_llm()
        await asyncio.wait_for(second, 1)

    async def test_double_cancel_during_handoff_clears_state(self):
        started = asyncio.Event()
        hold_lock = asyncio.Event()

        async def slow_unload():
            started.set()
            await asyncio.Event().wait()

        self.a._unload_all_llm_models = slow_unload
        task = asyncio.create_task(self.a.acquire_comfy('a'))
        await started.wait()

        async def lock_holder():
            async with self.a.cond:
                hold_lock.set()
                await asyncio.sleep(0.02)

        holder = asyncio.create_task(lock_holder())
        await hold_lock.wait()
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await holder
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(self.a._handoff)
        self.assertEqual(self.a.comfy_waiting, 0)
