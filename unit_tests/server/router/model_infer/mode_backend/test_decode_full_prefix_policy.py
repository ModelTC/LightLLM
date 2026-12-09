import queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from sortedcontainers import SortedDict

from lightllm.server.core.objs.req import Req, should_skip_decode_hybrid_prefix_cache
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.multi_level_kv_cache import CacheTier
from lightllm.server.router.model_infer.infer_batch import InferReq, InferenceContext, g_infer_context
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl.decode_impl import PDDecodeNode


def test_should_skip_decode_hybrid_prefix_cache_predicate(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_DECODE_SKIP_HYBRID_PREFIX_CACHE", raising=False)
    assert should_skip_decode_hybrid_prefix_cache(
        SimpleNamespace(run_mode="decode", enable_cpu_cache=False), is_hybrid=True
    ) is True
    assert should_skip_decode_hybrid_prefix_cache(
        SimpleNamespace(run_mode="decode", enable_cpu_cache=True), is_hybrid=True
    ) is False
    assert should_skip_decode_hybrid_prefix_cache(
        SimpleNamespace(run_mode="decode", enable_cpu_cache=False), is_hybrid=False
    ) is False
    assert should_skip_decode_hybrid_prefix_cache(
        SimpleNamespace(run_mode="prefill", enable_cpu_cache=False), is_hybrid=True
    ) is False
    assert should_skip_decode_hybrid_prefix_cache(
        SimpleNamespace(run_mode="normal", enable_cpu_cache=False), is_hybrid=True
    ) is False

    monkeypatch.setenv("LIGHTLLM_DECODE_SKIP_HYBRID_PREFIX_CACHE", "0")
    assert should_skip_decode_hybrid_prefix_cache(
        SimpleNamespace(run_mode="decode", enable_cpu_cache=False), is_hybrid=True
    ) is False


def test_req_init_skips_hybrid_token_hash_and_clears_reused_slot(monkeypatch, local_req_memory):
    args = StartArgs(
        run_mode="decode",
        enable_cpu_cache=False,
        linear_att_hash_page_size=64,
    )
    monkeypatch.setattr("lightllm.server.core.objs.req.get_env_start_args", lambda: args)
    monkeypatch.setattr("lightllm.server.core.objs.req.is_hybrid_att_model", lambda _: True)
    hash_spy = MagicMock(side_effect=AssertionError("must not compute hybrid hashes on decode without cpu cache"))
    monkeypatch.setattr("lightllm.server.core.objs.req.compute_token_list_hash", hash_spy)

    req = local_req_memory()
    # Seed stale hashes to simulate reused SHM slot.
    req.hybrid_token_hash_list.fill([111, 222, 333])
    assert req.hybrid_token_hash_list.size == 3

    params = SamplingParams()
    params.init(tokenizer=None, max_new_tokens=8)
    req.init(42, list(range(1024)), params, None)

    assert hash_spy.call_count == 0
    assert req.hybrid_token_hash_list.size == 0
    assert req.hybrid_token_hash_list.get_all() == []


def test_pd_decode_init_reqs_passes_init_prefix_cache_false_for_hybrid_without_cpu_cache(monkeypatch):
    backend = PDDecodeNode.__new__(PDDecodeNode)
    backend.args = SimpleNamespace(run_mode="decode", enable_cpu_cache=False, page_size=64, pd_kv_page_size=64)
    backend.dp_size_in_node = 1
    backend.dp_rank_in_node = 0
    backend.is_master_in_dp = True
    backend.info_queue = queue.Queue()

    seen_flags = []
    fake_req = SimpleNamespace(
        req_id=9,
        infer_aborted=False,
        filter_mark=False,
        finish_status=SimpleNamespace(is_finished=lambda: False),
        cur_kv_len=0,
        hold_kv_len=0,
        shm_req=SimpleNamespace(input_len=128),
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(pd_prefill_first=False), pd_master_node_id=1),
        pd_task_num=0,
    )
    fake_req.kv_cache_alloc_need = lambda target: target
    fake_req.alloc_kv_mem = lambda n: torch.arange(n, dtype=torch.int32)

    def fake_add_reqs(reqs, init_prefix_cache=True):
        seen_flags.append(init_prefix_cache)
        return [fake_req]

    monkeypatch.setattr(g_infer_context, "is_hybrid_att_model", True)
    monkeypatch.setattr(g_infer_context, "add_reqs", fake_add_reqs)
    monkeypatch.setattr(g_infer_context, "get_can_alloc_token_num", lambda: 1024)
    monkeypatch.setattr(backend, "_create_pd_trans_task", lambda **kwargs: kwargs["group"].task_list.append(kwargs))

    backend._init_reqs([(9, 0, None, 0)])
    assert seen_flags == [False]
    # Full prefix [0, 128) + att_state enqueued cleanly.
    tasks = backend.info_queue.get_nowait().task_list
    assert [(t["kv_start_index"], t["kv_end_index"], t.get("page_kind", "kv")) for t in tasks] == [
        (0, 64, "kv"),
        (64, 128, "kv"),
        (128, 128, "att_state"),
    ]


def test_infer_req_without_prefix_cache_preserves_invariants_release_and_recovery(monkeypatch):
    reset_calls = []
    radix_match_calls = []
    radix_insert_calls = []

    fake_att_state = SimpleNamespace(
        reset_bounded_att_state=lambda req_indices: reset_calls.append(list(req_indices)),
        bounded_att_small_page_allocator=SimpleNamespace(free=MagicMock()),
        bounded_att_big_page_allocator=SimpleNamespace(free=MagicMock()),
    )
    fake_radix = SimpleNamespace(
        match_prefix=lambda *a, **k: radix_match_calls.append((a, k)) or (None, 0, None),
        insert=lambda *a, **k: radix_insert_calls.append((a, k)) or (0, None),
        dec_node_ref_counter=MagicMock(),
    )

    monkeypatch.setattr(g_infer_context, "is_hybrid_att_model", True)
    monkeypatch.setattr(g_infer_context, "att_state_manager", fake_att_state)
    monkeypatch.setattr(g_infer_context, "radix_cache", fake_radix)

    # Construct a minimal InferReq testing _init_without_prefix_cache directly.
    req = object.__new__(InferReq)
    req.req_id = 77
    req.req_idx = 5
    req.args = SimpleNamespace(page_size=64, linear_att_hash_page_size=64)
    req.shm_req = SimpleNamespace(
        input_len=256,
        prompt_cache_len=999,
        shm_cur_kv_len=999,
        is_paused=False,
        hybrid_token_hash_list=SimpleNamespace(size=0, get_all=lambda: []),
    )
    req.sampling_param = SimpleNamespace(disable_prompt_cache=False)
    req.cache_tiers = (CacheTier.GPU,)
    req.skip_radix_cache = True
    req.tail_small_page_buffer_id = None
    req.hybrid_cache_len = 0
    req.hybrid_len_to_big_page_id = SortedDict()
    req.token_lookback_taken = False
    req.shared_kv_node = None
    req.token_index = SimpleNamespace(
        reset=MagicMock(),
        get_free_token_indexes=lambda start, end: torch.arange(start, end, dtype=torch.int32),
    )

    req._init_without_prefix_cache()
    assert req.cur_kv_len == 0
    assert req.hold_kv_len == 0
    assert req.shared_kv_node is None
    assert req.shm_req.prompt_cache_len == 0
    assert req.shm_req.shm_cur_kv_len == 0
    assert reset_calls == [[5]]
    assert radix_match_calls == []

    # Simulate partial transfer failure: physical hold_kv_len=256, logical cur_kv_len rolled back to 0.
    req.hold_kv_len = 256
    req.cur_kv_len = 0

    ctx = object.__new__(InferenceContext)
    ctx.radix_cache = fake_radix
    ctx.is_hybrid_att_model = True
    ctx.att_state_manager = fake_att_state
    ctx.radix_cache_insert_epoch = 3

    # try_rematch_unstarted_req must be a no-op.
    assert ctx.try_rematch_unstarted_req(req) is False
    assert radix_match_calls == []

    # free_a_req_mem must free [0, 256) without radix insert, keeping cache_tiers intact.
    free_tokens = []
    ctx.free_a_req_mem(free_tokens, req)
    assert len(free_tokens) == 1
    assert torch.equal(free_tokens[0], torch.arange(0, 256, dtype=torch.int32))
    assert radix_insert_calls == []
    assert req.cache_tiers == (CacheTier.GPU,)
    assert req.hold_kv_len == 0
    assert req.cur_kv_len == 0

    # recover_paused_reqs must STILL clear paused state and reset bounded state without radix matching.
    req.paused = True
    req.shm_req.is_paused = True
    req.get_cur_total_len = lambda: 256
    req.kv_cache_alloc_need = lambda total: 256
    ctx.get_can_alloc_token_num = lambda: 1024
    ctx.recover_paused_reqs([req], is_master_in_dp=True)
    assert req.paused is False
    assert req.shm_req.is_paused is False
    assert reset_calls == [[5], [5]]
    assert radix_match_calls == []
