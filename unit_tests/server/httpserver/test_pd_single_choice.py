import asyncio
from contextlib import aclosing

import anyio
import pytest

from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster


def test_single_choice_keeps_progressing_while_consumer_is_paused():
    async def run():
        produce_more = asyncio.Event()
        progressed = asyncio.Event()
        error = RuntimeError("node failed after a valid token")

        async def choice():
            yield "first"
            await produce_more.wait()
            yield "second"
            progressed.set()
            raise error

        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        async with aclosing(manager._merge_choice_generators([choice()])) as stream:
            assert await anext(stream) == "first"
            # HTTP send is paused while the producer receives another token,
            # then a node error. The earlier token must still reach the client.
            produce_more.set()
            await asyncio.wait_for(progressed.wait(), timeout=1)
            assert await anext(stream) == "second"
            with pytest.raises(RuntimeError) as caught:
                await anext(stream)
            assert caught.value is error

    asyncio.run(run())


def test_single_choice_early_close_cleans_up_the_background_producer():
    async def run():
        waiting = asyncio.Event()
        closed = asyncio.Event()

        async def choice():
            try:
                yield "first"
                waiting.set()
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                closed.set()

        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        async with aclosing(manager._merge_choice_generators([choice()])) as stream:
            assert await anext(stream) == "first"
            await asyncio.wait_for(waiting.wait(), timeout=1)
        assert closed.is_set()

    asyncio.run(run())


@pytest.mark.parametrize("emit_first", [False, True])
def test_single_choice_propagates_errors_and_closes(emit_first):
    async def run():
        error = RuntimeError("choice failed")
        closed = asyncio.Event()

        async def choice():
            try:
                if emit_first:
                    yield "first"
                raise error
            finally:
                closed.set()

        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
        async with aclosing(manager._merge_choice_generators([choice()])) as stream:
            if emit_first:
                assert await anext(stream) == "first"
            with pytest.raises(RuntimeError) as caught:
                await anext(stream)
            assert caught.value is error
            assert closed.is_set()

    asyncio.run(run())


def test_single_choice_cancellation_runs_async_cleanup():
    async def run():
        waiting = asyncio.Event()
        closed = asyncio.Event()

        async def choice():
            try:
                yield "first"
                waiting.set()
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                closed.set()

        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)

        async def consume():
            async with aclosing(manager._merge_choice_generators([choice()])) as stream:
                async for result in stream:
                    assert result == "first"

        task = asyncio.create_task(consume())
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()

    asyncio.run(run())


def test_single_choice_producer_cleans_up_under_anyio_scope_cancellation():
    async def run():
        waiting = asyncio.Event()
        allow_cleanup = asyncio.Event()
        closed = asyncio.Event()

        async def choice():
            try:
                yield "first"
                waiting.set()
                await asyncio.Event().wait()
            finally:
                await allow_cleanup.wait()
                await asyncio.sleep(0)
                closed.set()

        manager = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)

        async def disconnect(scope):
            await waiting.wait()
            scope.cancel()
            await asyncio.sleep(0)
            allow_cleanup.set()

        with anyio.CancelScope() as scope:
            disconnect_task = asyncio.create_task(disconnect(scope))
            async with aclosing(manager._merge_choice_generators([choice()])) as stream:
                assert await anext(stream) == "first"
                await anext(stream)
        await disconnect_task
        assert scope.cancelled_caught
        assert closed.is_set()

    asyncio.run(run())
