"""Deterministic CPU tests for prefill-first decode-only node selection fast path."""

from contextlib import aclosing
import asyncio
import json
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from lightllm.server.core.objs import FinishStatus, SamplingParams, StartArgs
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster, PDManager
from lightllm.server.httpserver_for_pd_master.pd_selector.pd_node_stats_server import PDNodeStatsState
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import (
    ObjType,
    PD_Client_Obj,
    PDDecodeNodeInfo,
    PDUpKVStatus,
    PdPfPrefillPromptIds,
)
from lightllm.utils.envs_utils import get_env_start_args


class _InProcessStats:
    def __init__(self) -> None:
        self.state = PDNodeStatsState()
        self.update_calls = []
        self.add_calls = []
        self.sub_calls = []

    async def update_dispatched_info(self, p_nodes):
        keys = tuple(node.connection_key for node in p_nodes)
        self.update_calls.append(keys)
        result = self.state.get_dispatched_info(keys)
        for node, (chars, reqs) in zip(p_nodes, result):
            node.dispatched_prompt_chars = chars
            node.dispatched_req_num = reqs

    async def add_dispatched_info(self, p_node, chars: int, req_num: int):
        self.add_calls.append((p_node.connection_key, chars, req_num))
        self.state.add_dispatched_info(p_node.connection_key, chars, req_num)

    async def sub_dispatched_info(self, p_node, chars: int, req_num: int):
        self.sub_calls.append((p_node.connection_key, chars, req_num))
        self.state.sub_dispatched_info(p_node.connection_key, chars, req_num)


def _token(group_id: int, text: str, count: int, finish=FinishStatus.NO_FINISH, node_mode=None):
    metadata = {"id": count, "count_output_tokens": count}
    if node_mode is not None:
        metadata["node_mode"] = node_mode
    return group_id, text, metadata, FinishStatus(finish)


def _build_manager(strategy: str, monkeypatch, decode_balancer_env: str = ""):
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps({"httpserver_workers": 1}))
    get_env_start_args.cache_clear()
    monkeypatch.setenv("LIGHTLLM_PD_DECODE_BALANCER", decode_balancer_env)
    args = StartArgs(
        pd_node_id=1,
        pd_prefill_first=True,
        select_p_d_node_strategy=strategy,
        max_req_total_len=4096,
    )
    mgr = HttpServerManagerForPDMaster.__new__(HttpServerManagerForPDMaster)
    mgr.args = args
    mgr.req_id_to_out_inf = {}
    mgr.active_req_ids = {80}
    mgr.pd_manager = PDManager(args)
    stats = _InProcessStats()
    mgr.pd_manager.selector.pd_node_stats = stats
    mgr.pd_node_stats = stats
    mgr.abort = AsyncMock(wraps=mgr.abort)
    return mgr, stats


def _make_nodes(mgr: HttpServerManagerForPDMaster, group_id: int, prompt_len: int = 128):
    sent = {"p": [], "d": []}

    async def send_prefill(payload):
        msg = pickle.loads(payload)
        sent["p"].append(msg)
        if msg[0] == ObjType.PD_PF_PREFILL_REQ:
            status = mgr.req_id_to_out_inf[group_id]
            status.pf_prefill_prompt_ids_event.reported = PdPfPrefillPromptIds(
                group_request_id=group_id,
                pd_master_node_id=mgr.args.pd_node_id,
                prompt_ids=np.arange(prompt_len, dtype=np.int64),
            )
            status.pf_prefill_prompt_ids_event.set()
            status.out_token_info_list.append(
                _token(group_id, "tok1", 1, FinishStatus.FINISHED_LENGTH, node_mode="prefill")
            )
            status.event.set()

    async def send_decode(payload):
        msg = pickle.loads(payload)
        sent["d"].append(msg)
        if msg[0] == ObjType.REQ:
            status = mgr.req_id_to_out_inf[group_id]
            info = PDDecodeNodeInfo(
                2,
                1,
                "decode",
                b"meta",
                1,
                pickle.dumps({"memory": b"pages", "pd_page_kind_payload_bytes": {"kv": 16}}),
                group_id,
                0,
            )
            await mgr.update_req_status(PDUpKVStatus(group_id, 1, pickle.dumps(info)))
            status.out_token_info_list.extend(
                [
                    _token(group_id, "tok1", 1, FinishStatus.NO_FINISH, node_mode="decode"),
                    _token(group_id, "tok2", 2, FinishStatus.FINISHED_STOP, node_mode="decode"),
                ]
            )
            status.event.set()

    p_ws = SimpleNamespace(send_bytes=AsyncMock(side_effect=send_prefill))
    d1_ws = SimpleNamespace(send_bytes=AsyncMock(side_effect=send_decode))
    d2_ws = SimpleNamespace(send_bytes=AsyncMock(side_effect=send_decode))

    p1 = PD_Client_Obj(1, "prefill1:8000", "prefill", {"max_req_total_len": 4096}, sub_connections={"p1": p_ws})
    p2 = PD_Client_Obj(2, "prefill2:8000", "prefill", {"max_req_total_len": 4096}, sub_connections={"p2": p_ws})
    d1 = PD_Client_Obj(3, "decode1:8000", "decode", {"max_req_total_len": 4096}, sub_connections={"d1": d1_ws})
    d2 = PD_Client_Obj(4, "decode2:8000", "decode", {"max_req_total_len": 4096}, sub_connections={"d2": d2_ws})
    mgr.pd_manager.prefill_nodes = [p1, p2]
    mgr.pd_manager.decode_nodes = [d1, d2]
    mgr.pd_manager.selector.update_nodes(mgr.pd_manager.prefill_nodes, mgr.pd_manager.decode_nodes)
    return p1, p2, d1, d2, sent


def test_prefill_first_cache_aware_skips_prefix_tree_and_selection_lock(monkeypatch):
    """Post-prefill D selection must make 0 prompt_cache_tree RPCs and never wait on selection_lock."""

    async def _run():
        group_id = 160
        mgr, stats = _build_manager("cache_aware", monkeypatch, decode_balancer_env="")
        p1, _, _, _, _ = _make_nodes(mgr, group_id, prompt_len=256)

        prefix_spy = AsyncMock(side_effect=AssertionError("prompt_cache_tree must not be queried post-prefill"))
        mgr.pd_manager.selector.policy.prompt_cache_tree.prefix_match_sampled = prefix_spy

        params = SamplingParams()
        params.init(None, max_new_tokens=4)
        params.group_request_id = group_id
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))

        # Hold selection_lock continuously to prove post-prefill decode selection does not contend on it.
        async with mgr.pd_manager.selector.selection_lock:
            outputs = []
            async with aclosing(
                mgr.fetch_prefill_first_stream(
                    p_node=p1,
                    prompt="A" * 10000,
                    sampling_params=params,
                    multimodal_params=MultimodalParams(),
                    request=request,
                    origin_request_id=80,
                )
            ) as stream:
                async for item in stream:
                    outputs.append(item[1])
                    if item[3].is_finished():
                        break

        assert outputs == ["tok1", "tok2"]
        assert prefix_spy.await_count == 0
        assert stats.update_calls == []
        get_env_start_args.cache_clear()

    asyncio.run(asyncio.wait_for(_run(), timeout=5.0))


@pytest.mark.parametrize("strategy,balancer_env", [("cache_aware", "dualpath"), ("tiered_dualpath", "")])
def test_prefill_first_decode_balancer_skips_prefix_tree_and_tracks_actual_d_node(
    monkeypatch, strategy, balancer_env
):
    """With decode_balancer enabled, post-prefill D selection skips prefix tree + selection_lock and tracks actual d_node."""

    async def _run():
        group_id = 200
        mgr, stats = _build_manager(strategy, monkeypatch, decode_balancer_env=balancer_env)
        p1, _, d1, d2, _ = _make_nodes(mgr, group_id, prompt_len=512)

        # Make d1 heavily loaded so decode_balancer deterministically chooses d2.
        await stats.add_dispatched_info(d1, chars=100_000, req_num=10)

        prefix_spy = AsyncMock(side_effect=AssertionError("prompt_cache_tree must not be queried post-prefill"))
        mgr.pd_manager.selector.policy.prompt_cache_tree.prefix_match_sampled = prefix_spy

        params = SamplingParams()
        params.init(None, max_new_tokens=4)
        params.group_request_id = group_id
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))

        async with mgr.pd_manager.selector.selection_lock:
            outputs = []
            async for item in mgr.fetch_prefill_first_stream(
                p_node=p1,
                prompt="B" * 20000,
                sampling_params=params,
                multimodal_params=MultimodalParams(),
                request=request,
                origin_request_id=80,
            ):
                outputs.append(item[1])
                if item[3].is_finished():
                    break

        assert outputs == ["tok1", "tok2"]
        assert prefix_spy.await_count == 0
        # Only decode nodes were refreshed in pd_node_stats (zero prefill nodes).
        assert stats.update_calls == [(d1.connection_key, d2.connection_key)]
        # Actual selected decode node (d2) was charged reported prompt_len=512 and released in finally.
        assert (d2.connection_key, 512, 1) in stats.add_calls
        assert (d2.connection_key, 512, 1) in stats.sub_calls
        assert list(stats.state.get_dispatched_info((d2.connection_key,))) == [(0, 0)]
        get_env_start_args.cache_clear()

    asyncio.run(asyncio.wait_for(_run(), timeout=5.0))


def test_prefill_first_round_robin_does_not_advance_prefill_index(monkeypatch):
    """RoundRobinSelector.select_decode_node must advance only decode_node_index, not prefill_node_index."""

    async def _run():
        group_id = 240
        mgr, _ = _build_manager("round_robin", monkeypatch)
        p1, _, d1, d2, _ = _make_nodes(mgr, group_id, prompt_len=64)
        selector = mgr.pd_manager.selector
        selector.prefill_node_index = 1
        selector.decode_node_index = 0

        params = SamplingParams()
        params.init(None, max_new_tokens=4)
        params.group_request_id = group_id
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))

        outputs = []
        async for item in mgr.fetch_prefill_first_stream(
            p_node=p1,
            prompt="hello",
            sampling_params=params,
            multimodal_params=MultimodalParams(),
            request=request,
            origin_request_id=80,
        ):
            outputs.append(item[1])
            if item[3].is_finished():
                break

        assert outputs == ["tok1", "tok2"]
        assert selector.prefill_node_index == 1
        assert selector.decode_node_index == 1
        get_env_start_args.cache_clear()

    asyncio.run(asyncio.wait_for(_run(), timeout=5.0))
