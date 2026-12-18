import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import zmq

from lightllm.server.core.objs import FinishStatus, Req
from lightllm.server.httpserver.manager import HttpServerManager, ReqStatus
from lightllm.server.pd_io_struct import NodeRole


def test_http_scan_ignores_empty_drain_but_propagates_socket_errors():
    async def run():
        manager = HttpServerManager.__new__(HttpServerManager)
        manager.args = SimpleNamespace(detokenization_workers=2)
        manager.is_multinode_tp_slave = False
        manager.pd_mode = NodeRole.NORMAL
        manager.recycle_resource_loop = AsyncMock()
        manager.req_id_to_out_inf = Mock()
        manager.req_id_to_out_inf.keys.return_value = []
        # 首次唤醒后，非阻塞读取遇到空队列仍需扫描一次。下轮 socket 失效时应直接报错。
        socket_error = zmq.ZMQError(zmq.ENOTSOCK)
        manager.zmq_recv_socket = SimpleNamespace(
            recv_pyobj=AsyncMock(side_effect=[None, zmq.Again(), socket_error]),
            getsockopt=lambda _: zmq.POLLIN,
        )
        with pytest.raises(zmq.ZMQError) as exc:
            await manager.handle_loop()
        assert exc.value is socket_error
        manager.req_id_to_out_inf.keys.assert_called_once()

    asyncio.run(run())


@pytest.mark.parametrize(
    "role, workers, groups, finished, prompt_logprobs, routed_experts, expected",
    [
        (NodeRole.NORMAL, 4, 9, True, -1, False, ["a", "b"]),
        (NodeRole.NORMAL, 4, 1, True, -1, False, ["a", "b"]),
        (NodeRole.NORMAL, 4, 9, False, -1, False, ["a", "b"]),
        (NodeRole.NORMAL, 1, 9, True, -1, False, ["a", "b"]),
        (NodeRole.NORMAL, 1, 9, True, 0, False, ["a"]),
        (NodeRole.NORMAL, 1, 9, True, -1, True, ["a"]),
        (NodeRole.P, 4, 9, True, -1, False, ["a"]),
        (NodeRole.D, 2, 9, True, -1, False, ["a", "b"]),
        (NodeRole.D, 4, 9, False, -1, False, ["a", "b"]),
        (NodeRole.D, 1, 9, True, -1, False, ["a", "b"]),
    ],
)
def test_http_scan_keeps_stream_order(
    monkeypatch, role, workers, groups, finished, prompt_logprobs, routed_experts, expected
):
    async def run():
        manager = HttpServerManager.__new__(HttpServerManager)
        manager.args = SimpleNamespace(
            use_reward_model=False,
            enable_return_routed_experts=routed_experts,
            detokenization_workers=workers,
            use_dp_split_mode_connect_pd_master=False,
        )
        manager.is_multinode_tp_slave = False
        manager.tokenizer = None
        manager.pd_mode = role
        if role.is_P_or_D():
            monkeypatch.setattr("lightllm.server.httpserver.pd_loop.pd_handle_loop", AsyncMock())
            monkeypatch.setattr("lightllm.server.httpserver.pd_loop.timer_log", AsyncMock())
        manager.recycle_resource_loop = AsyncMock()
        wakeups = asyncio.Queue()
        wakeups.put_nowait(None)
        manager.zmq_recv_socket = SimpleNamespace(recv_pyobj=wakeups.get, getsockopt=lambda _: 0)
        manager.req_id_to_out_inf = {}
        for i in range(groups):
            req = Req()
            req.request_id = req.group_req_id = i
            req.input_len = 1
            req.sample_params.prompt_logprobs = prompt_logprobs
            req.shm_prompt_ids = SimpleNamespace(arr=np.array([0, 1, 2]))
            req.shm_logprobs = SimpleNamespace(arr=np.zeros(3, dtype=[("logprob", np.float32)]))
            req.get_output_logprobs_metadata = Mock(return_value={})
            req.merge_final_token_metadata = AsyncMock()
            req.finish_token_index = 2 if finished else -1
            if finished:
                req.finish_status.set_status(FinishStatus.FINISHED_STOP)
            req.out_tokens_queue.push("a", 1, False, 1)
            req.out_tokens_queue.push("b", 2, False, 2)
            manager.req_id_to_out_inf[i] = ReqStatus(i, None, [req], 0)

        sleep = AsyncMock()
        monkeypatch.setattr(asyncio, "sleep", sleep)
        task = asyncio.create_task(manager.handle_loop())
        try:
            await asyncio.wait_for(manager.req_id_to_out_inf[groups - 1].event.wait(), timeout=2)
            sleep.assert_not_awaited()
            for status in manager.req_id_to_out_inf.values():
                items = status.out_token_info_list
                assert [x[1] for x in items] == expected
                assert [x[2]["count_output_tokens"] for x in items] == list(range(1, len(items) + 1))
                assert not items[0][3].is_finished()
                if len(expected) == 2:
                    assert items[1][3].is_finished() == finished
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
