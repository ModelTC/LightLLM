import asyncio
from types import SimpleNamespace

import pytest

from lightllm.server.httpserver.rl_controller import HttpRlController
from lightllm.server.io_struct import AbortReq


@pytest.mark.parametrize("already_running", [False, True])
def test_abort_single_request_waits_for_release(already_running: bool):
    async def run():
        running = {2: object()}
        attempted = asyncio.Event()
        aborted = asyncio.Event()
        calls = []

        async def abort(group_req_id: int) -> bool:
            calls.append(group_req_id)
            attempted.set()
            if group_req_id not in running:
                return False
            aborted.set()
            return True

        manager = SimpleNamespace(args=None, req_id_to_out_inf=running, abort=abort)
        controller = HttpRlController(manager=manager)
        if already_running:
            running[1] = object()
        else:
            assert not await controller.wait_if_generation_paused(request_id=1)

        task = asyncio.create_task(coro=controller.abort_request(request=AbortReq(request_id=1)))
        await attempted.wait()
        if not already_running:
            # generate() publishes the request before it leaves the admission gate.
            running[1] = object()
            await controller.unregister_generation_admission(request_id=1)

        await aborted.wait()
        assert not task.done()
        del running[1]
        assert await task == (True, "")
        assert calls == ([1] if already_running else [1, 1])

    asyncio.run(asyncio.wait_for(fut=run(), timeout=2))
