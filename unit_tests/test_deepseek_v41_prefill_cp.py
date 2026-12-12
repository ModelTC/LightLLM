import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lightllm.common.basemodel.layer_weights.meta_weights.att_sink_weight import TpAttSinkWeight
from lightllm.models.deepseek_v41.prefill_cp import (
    PREFILL_CP_ENV,
    PrefillCPPlan,
    get_effective_attn_tp,
    is_deepseek_v41_prefill_cp_enabled,
    is_prefill_cp_requested,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sim_all_gather(per_rank_tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.contiguous() for t in per_rank_tensors], dim=0)


def _sim_gather_to_global(plans: list[PrefillCPPlan], per_rank_tensors: list[torch.Tensor]) -> torch.Tensor:
    gathered = _sim_all_gather(per_rank_tensors)
    plan0 = plans[0]
    rest = per_rank_tensors[0].shape[1:]
    if plan0.gather_index is None:
        return (
            gathered.view(plan0.cp_size, plan0.padded_local_tokens, *rest)
            .transpose(0, 1)
            .reshape(plan0.cp_size * plan0.padded_local_tokens, *rest)[: plan0.global_num_tokens]
            .contiguous()
        )
    return gathered.index_select(0, plan0.gather_index)


def test_flag_and_effective_attn_tp(monkeypatch):
    monkeypatch.delenv(PREFILL_CP_ENV, raising=False)
    args_off = SimpleNamespace(enable_prefill_cp=False, tp=8, dp=1)
    assert not is_prefill_cp_requested(args_off)
    assert not is_deepseek_v41_prefill_cp_enabled(args_off, dp_world_size=8)
    assert get_effective_attn_tp(args_off, tp_rank=3, tp_world_size=8) == (3, 8)

    args_on = SimpleNamespace(enable_prefill_cp=True, tp=8, dp=1)
    assert is_prefill_cp_requested(args_on)
    assert is_deepseek_v41_prefill_cp_enabled(args_on, dp_world_size=8)
    assert is_deepseek_v41_prefill_cp_enabled(args_on, dp_world_size=4)
    assert is_deepseek_v41_prefill_cp_enabled(args_on, dp_world_size=2)
    assert not is_deepseek_v41_prefill_cp_enabled(args_on, dp_world_size=1)
    assert get_effective_attn_tp(args_on, tp_rank=3, tp_world_size=8) == (0, 1)
    assert get_effective_attn_tp(args_on, tp_rank=0, tp_world_size=1) == (0, 1)

    monkeypatch.setenv(PREFILL_CP_ENV, "1")
    assert is_prefill_cp_requested(args_off)
    assert is_deepseek_v41_prefill_cp_enabled(args_off, dp_world_size=4)
    assert get_effective_attn_tp(args_off, tp_rank=2, tp_world_size=4) == (0, 1)

    monkeypatch.setenv(PREFILL_CP_ENV, "invalid_val")
    with pytest.raises(ValueError):
        is_prefill_cp_requested(args_off)


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("total_tokens", [1, 2, 3, 4, 7, 8, 9, 15, 127, 128, 129, 257])
def test_interleave_plan_exact_roundtrip_all_edge_lengths(cp_size, total_tokens):
    device = torch.device("cpu")
    plans = [PrefillCPPlan.create_interleave(total_tokens, r, cp_size, device) for r in range(cp_size)]
    global_data = torch.arange(total_tokens * 6, dtype=torch.float32).view(total_tokens, 6)

    shards = [p.slice_global_tensor(global_data, pad_value=-999.0) for p in plans]
    for r, (p, shard) in enumerate(zip(plans, shards)):
        assert shard.shape == (p.padded_local_tokens, 6)
        assert int(p.local_valid_mask.sum().item()) == p.local_real_tokens
        if p.pad_tokens > 0:
            assert torch.all(shard[p.local_real_tokens :] == -999.0)
            assert not torch.any(p.local_valid_mask[p.local_real_tokens :])

    reconstructed = _sim_gather_to_global(plans, shards)
    assert torch.equal(reconstructed, global_data)

    # SWA index pad rows must always point col 0 to hold_swa_slot and rest to -1.
    swa_global = torch.arange(total_tokens * 8, dtype=torch.int32).view(total_tokens, 8)
    hold_slot = 777
    for p in plans:
        swa_local = p.slice_swa_indices(swa_global, hold_swa_slot=hold_slot)
        if p.pad_tokens > 0:
            assert torch.all(swa_local[p.local_real_tokens :, 0] == hold_slot)
            assert torch.all(swa_local[p.local_real_tokens :, 1:] == -1)


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize(
    "enc_tokens,tail_indices",
    [
        (1, [0]),
        (3, [2]),
        (15, [10, 11, 12, 13, 14]),
        (200, list(range(72, 200))),
        (260, list(range(3, 10)) + list(range(131, 259))),
        (300, [5, 17, 299]),
    ],
)
def test_tail_plan_owner_preserving_zero_comm_roundtrip(cp_size, enc_tokens, tail_indices):
    device = torch.device("cpu")
    enc_plans = [PrefillCPPlan.create_interleave(enc_tokens, r, cp_size, device) for r in range(cp_size)]
    tail_idx_t = torch.tensor(tail_indices, dtype=torch.long)
    tail_plans = [PrefillCPPlan.create_tail_plan(ep, tail_idx_t) for ep in enc_plans]

    global_enc = torch.arange(enc_tokens * 4, dtype=torch.float32).view(enc_tokens, 4)
    enc_shards = [ep.slice_global_tensor(global_enc, pad_value=-1.0) for ep in enc_plans]
    # Zero cross-rank comm extraction at layer 20!
    tail_shards = [tp.slice_parent_local_activations(es, pad_value=-2.0) for tp, es in zip(tail_plans, enc_shards)]

    reconstructed_tail = _sim_gather_to_global(tail_plans, tail_shards)
    expected_tail = global_enc.index_select(0, tail_idx_t)
    assert torch.equal(reconstructed_tail, expected_tail)

    # Verify compact last-token gather matches global tail rows.
    last_positions = torch.tensor([0, len(tail_indices) // 2, len(tail_indices) - 1], dtype=torch.long)
    accum = torch.zeros((last_positions.numel(), 4), dtype=torch.float32)
    for r, (tp, ts) in enumerate(zip(tail_plans, tail_shards)):
        owners = tp.owner_of(last_positions)
        slots = tp.local_slot_of(last_positions)
        mask = owners == r
        if bool(mask.any()):
            accum[mask] += ts.index_select(0, slots[mask])
    assert torch.equal(accum, expected_tail.index_select(0, last_positions))


def test_att_sink_weight_replicated_under_cp():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for TpAttSinkWeight")
    sink = TpAttSinkWeight(
        all_q_head_num=64,
        weight_name="layers.0.attn.attn_sink",
        data_type=torch.float32,
        head_padding_multiple=64,
        tp_rank=0,
        tp_world_size=1,
    )
    assert sink.tp_q_head_num == 64
    assert sink.padded_q_head_num == 64
    w = torch.arange(64, dtype=torch.float32)
    sink.load_hf_weights({"layers.0.attn.attn_sink": w})
    assert sink.verify_load()
    assert torch.equal(sink.weight.cpu(), w)


def test_workspace_prefill_q_sizing_under_cp():
    from lightllm.models.deepseek_v4.workspace import DeepseekV4Workspace

    m_no_cp = SimpleNamespace(tp_world_size_=8, batch_max_tokens=65536, enable_prefill_cp=False, cp_size_=1)
    ws_no_cp = DeepseekV4Workspace(m_no_cp)
    assert ws_no_cp.token_capacity == 65536
    assert ws_no_cp.prefill_q_token_capacity == 65536

    m_cp8 = SimpleNamespace(tp_world_size_=8, batch_max_tokens=65536, enable_prefill_cp=True, cp_size_=8)
    ws_cp8 = DeepseekV4Workspace(m_cp8)
    assert ws_cp8.token_capacity == 65536
    assert ws_cp8.prefill_q_token_capacity == 8192

    m_cp4 = SimpleNamespace(tp_world_size_=4, batch_max_tokens=32768, enable_prefill_cp=True, cp_size_=4)
    ws_cp4 = DeepseekV4Workspace(m_cp4)
    assert ws_cp4.prefill_q_token_capacity == 8192


def test_verify_params_guards():
    from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel

    def _run_verify(**overrides):
        args = SimpleNamespace(
            enable_prefill_cp=overrides.get("enable_prefill_cp", True),
            run_mode=overrides.get("run_mode", "prefill"),
            enable_ep_moe=overrides.get("enable_ep_moe", True),
            enable_dp_prefill_balance=overrides.get("enable_dp_prefill_balance", False),
            enable_tpsp_mix_mode=overrides.get("enable_tpsp_mix_mode", False),
            enable_prefill_microbatch_overlap=False,
            enable_decode_microbatch_overlap=False,
            enable_prefill_cudagraph=overrides.get("enable_prefill_cudagraph", False),
            mtp_mode=None,
        )
        dummy = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
        dummy.args = args
        dummy.load_way = "HF"
        dummy.tp_rank_ = overrides.get("tp_rank", 1)
        dummy.tp_world_size_ = overrides.get("tp_world_size", 4)
        dummy.is_mtp_draft_model = overrides.get("is_mtp_draft_model", False)
        dummy.return_all_prompt_logics = overrides.get("return_all_prompt_logics", False)
        dummy.enable_tpsp_mix_mode = overrides.get("enable_tpsp_mix_mode", False)
        dummy.config = {
            "num_attention_heads": 64,
            "o_groups": 8,
            "index_n_heads": 32,
            "candidate_block_size": 8,
        }
        dummy._verify_params()
        return dummy

    ok = _run_verify()
    assert ok.enable_prefill_cp is True
    assert ok.cp_rank_ == 1
    assert ok.cp_size_ == 4

    with pytest.raises(ValueError, match="run_mode prefill"):
        _run_verify(run_mode="decode")
    with pytest.raises(ValueError, match="enable_ep_moe"):
        _run_verify(enable_ep_moe=False)
    with pytest.raises(ValueError, match="return_all_prompt_logics"):
        _run_verify(return_all_prompt_logics=True)
    with pytest.raises(ValueError, match="requires tp > dp"):
        _run_verify(tp_world_size=1)
    # DSpark draft model runs normal TP on globally gathered spec_hidden with CP disabled.
    draft = _run_verify(is_mtp_draft_model=True, tp_world_size=8, tp_rank=3)
    assert draft.enable_prefill_cp is False
    assert draft.cp_rank_ == 0
    assert draft.cp_size_ == 1


def test_dspark_draft_keeps_normal_tp_under_prefill_cp(monkeypatch):
    """P0 regression: --mtp_mode dspark + --enable_prefill_cp must not crash or disable TP in DSpark draft."""
    from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import DeepseekV41TransformerLayerInfer
    from lightllm.models.deepseek_v41.layer_weights.transformer_layer_weight import DeepseekV41TransformerLayerWeight
    from lightllm.models.deepseek_v41_dspark.layer_infer.transformer_layer_infer import (
        DeepseekV41DSparkTransformerLayerInfer,
    )
    from lightllm.models.deepseek_v41_dspark.model import DeepseekV41DSparkModel
    from lightllm.models.deepseek_v41 import prefill_cp as cp_mod

    monkeypatch.setenv("LIGHTLLM_ENABLE_PREFILL_CP", "1")
    fake_args = SimpleNamespace(
        enable_prefill_cp=True,
        run_mode="prefill",
        enable_ep_moe=True,
        enable_dp_prefill_balance=False,
        enable_tpsp_mix_mode=False,
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
        enable_prefill_cudagraph=False,
        mtp_mode="dspark",
        mtp_step=3,
    )
    monkeypatch.setattr(cp_mod, "get_env_start_args", lambda: fake_args)

    # 1. DeepseekV41DSparkModel._verify_params() succeeds and disables CP on the draft model.
    draft_model = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    draft_model.args = fake_args
    draft_model.load_way = "HF"
    draft_model.tp_rank_ = 3
    draft_model.tp_world_size_ = 8
    draft_model.return_all_prompt_logics = False
    draft_model.enable_tpsp_mix_mode = False
    draft_model.config = {
        "num_attention_heads": 64,
        "o_groups": 8,
        "index_n_heads": 32,
        "candidate_block_size": 8,
        "dspark_block_size": 4,
        "draft_layer_start_id": 40,
    }
    draft_model._verify_params()
    assert draft_model.is_mtp_draft_model is True
    assert draft_model.enable_prefill_cp is False
    assert draft_model.cp_rank_ == 0
    assert draft_model.cp_size_ == 1

    # 2. DeepseekV41DSparkTransformerLayerInfer keeps normal tp_world_size_ (NOT 1).
    dspark_layer = DeepseekV41DSparkTransformerLayerInfer.__new__(DeepseekV41DSparkTransformerLayerInfer)
    dspark_layer.tp_world_size_ = 8
    dspark_layer.network_config_ = {"draft_layer_start_id": 40}
    assert dspark_layer._get_attn_tp_world_size() == 8

    # 3. Base DeepseekV41TransformerLayerInfer also guards draft_layer_start_id while main model uses CP=1.
    v41_draft_layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    v41_draft_layer.tp_world_size_ = 8
    v41_draft_layer.network_config_ = {"draft_layer_start_id": 40}
    assert v41_draft_layer._get_attn_tp_world_size() == 8

    v41_main_layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    v41_main_layer.tp_world_size_ = 8
    v41_main_layer.network_config_ = {}
    assert v41_main_layer._get_attn_tp_world_size() == 1

    # 4. DeepseekV41TransformerLayerWeight guards draft_layer_start_id too.
    v41_draft_w = DeepseekV41TransformerLayerWeight.__new__(DeepseekV41TransformerLayerWeight)
    v41_draft_w.tp_rank_ = 3
    v41_draft_w.tp_world_size_ = 8
    v41_draft_w.network_config_ = {"draft_layer_start_id": 40}
    assert v41_draft_w._get_attn_tp_params() == (3, 8)

    v41_main_w = DeepseekV41TransformerLayerWeight.__new__(DeepseekV41TransformerLayerWeight)
    v41_main_w.tp_rank_ = 3
    v41_main_w.tp_world_size_ = 8
    v41_main_w.network_config_ = {}
    assert v41_main_w._get_attn_tp_params() == (0, 1)


def test_engram_shm_free_bytes_zero_raises_enospc(monkeypatch):
    """P2 regression: free_bytes == 0 must raise ENOSPC (only statvfs OSError returns None)."""
    import errno
    import os
    from lightllm.models.deepseek_v41 import engram as engram_mod

    # statvfs OSError -> None
    def _raise_oserror(_path):
        raise OSError(errno.ENOENT, "missing")

    monkeypatch.setattr(os, "statvfs", _raise_oserror)
    assert engram_mod._get_shm_free_bytes("/dev/shm") is None

    # free_bytes == 0 -> _create_weight raises ENOSPC before creating shm
    monkeypatch.setattr(engram_mod, "_get_shm_free_bytes", lambda _path="/dev/shm": 0)
    monkeypatch.setattr(engram_mod, "get_dp_size", lambda: 1)
    monkeypatch.setattr(engram_mod, "get_service_shm_name", lambda name: f"test_zero_free_{name}")
    monkeypatch.setattr(engram_mod, "_is_engram_numa_local_shm_enabled", lambda: False)

    w = engram_mod.EngramEmbeddingWeight.__new__(engram_mod.EngramEmbeddingWeight)
    w.weight_prefix = "engram_test_zero"
    w.tp_rank_ = 0
    w.tp_world_size_ = 1
    w._force_shared_shm = True
    w._shard_row_capacity = 64
    w.embedding_dim = 128
    with pytest.raises(OSError) as exc_info:
        w._create_weight()
    assert exc_info.value.errno == errno.ENOSPC


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for V4.1 Triton kernels")
@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_cuda_c2_c1_swa_bit_exact_parity_across_odd_chunks(cp_size):
    """Bit-exact CP1 vs CP{2,4,8} parity on real V4.1 C2/C1/SWA CUDA Triton kernels."""
    from lightllm.models.deepseek_v4.triton_kernel.norm_rope import fused_kv_norm_rope_to_swa
    from lightllm.models.deepseek_v41.triton_kernel.attention import (
        compress_and_normalize_kv_pairs,
        rotate_and_cache_compressed_kv,
    )
    from lightllm.models.deepseek_v41.triton_kernel.indexer import rotate_and_cache_indexer_keys

    device = torch.device("cuda")
    torch.manual_seed(42)

    head_dim = 512
    idx_dim = 128
    eps = 1e-6
    hold_req_id = 7
    num_reqs = 8
    page_size = 64

    # Fixed weights and freqs_cis
    norm_w = torch.randn(head_dim, dtype=torch.bfloat16, device=device)
    kv_norm_w = torch.randn(head_dim, dtype=torch.bfloat16, device=device)
    idx_wk = torch.randn(idx_dim, head_dim, dtype=torch.bfloat16, device=device) * 0.02
    idx_k_norm_w = torch.randn(idx_dim, dtype=torch.bfloat16, device=device)
    angles = torch.randn(512, 32, dtype=torch.float32, device=device)
    freqs_cis = torch.complex(angles.cos(), angles.sin())

    # Two consecutive chunks exercising:
    # - req 0: length 1 (chunk1: pos 0 -> open even pair! chunk2: pos 1 -> completes pair across chunks!)
    # - req 1: length 3 (chunk1: pos 0,1,2 -> ends open even! chunk2: pos 3,4,5 -> opens odd, ends odd)
    # - req 2: starts at odd cached pos 5 (chunk1: pos 5,6; chunk2: pos 7)
    # - req 3: length 129 across chunks (chunk1: 65 tokens -> ends even; chunk2: 64 tokens -> opens odd)
    chunks = [
        # (req_id, start_pos, length)
        [(0, 0, 1), (1, 0, 3), (2, 5, 2), (3, 0, 65)],
        [(0, 1, 1), (1, 3, 3), (2, 7, 1), (3, 65, 64)],
    ]

    # Disjoint 64-aligned physical slot range per request so no two requests alias a compressed slot.
    req_slot_base = {0: 0, 1: 128, 2: 256, 3: 384}

    def _build_chunk_inputs(spec):
        req_ids, pos_ids, slots = [], [], []
        for rid, spos, length in spec:
            base = req_slot_base[rid]
            req_ids.extend([rid] * length)
            pos_ids.extend(range(spos, spos + length))
            slots.extend(range(base + spos, base + spos + length))
        return (
            torch.tensor(req_ids, dtype=torch.int32, device=device),
            torch.tensor(pos_ids, dtype=torch.int32, device=device),
            torch.tensor(slots, dtype=torch.int64, device=device),
        )

    def _run_reference_or_cp(use_cp: bool):
        pending_c2 = torch.zeros((num_reqs, 2 * head_dim), dtype=torch.float32, device=device)
        # Seed req 2's pre-existing even position 4 pending state so chunk1 pos 5 reads it!
        torch.manual_seed(99)
        pending_c2[2].normal_()

        c2_kv_cache = torch.zeros((32, (page_size // 2) * (576 + 8)), dtype=torch.uint8, device=device)
        c2_idx_cache = torch.zeros((32, (page_size // 2) * (idx_dim + 4)), dtype=torch.uint8, device=device)
        c1_kv_cache = torch.zeros((32, page_size * (576 + 8)), dtype=torch.uint8, device=device)
        c1_idx_cache = torch.zeros((32, page_size * (idx_dim + 4)), dtype=torch.uint8, device=device)
        swa_buf = torch.zeros((64, page_size * (576 + 8)), dtype=torch.uint8, device=device)
        swa_ring = torch.zeros((num_reqs, 128, 584), dtype=torch.uint8, device=device)

        for step_i, spec in enumerate(chunks):
            req_ids, pos_ids, mem_idx = _build_chunk_inputs(spec)
            T = int(req_ids.numel())
            torch.manual_seed(1000 + step_i)
            proj_c2_global = torch.randn((T, 2 * head_dim), dtype=torch.float32, device=device)
            proj_c1_global = torch.randn((T, head_dim), dtype=torch.bfloat16, device=device)
            swa_kv_global = torch.randn((T, head_dim), dtype=torch.bfloat16, device=device)

            if use_cp:
                plans = [PrefillCPPlan.create_interleave(T, r, cp_size, device) for r in range(cp_size)]
                # Each rank produces its local projected rows and gathers to global order
                c2_shards = [p.slice_global_tensor(proj_c2_global, pad_value=0.0) for p in plans]
                c1_shards = [p.slice_global_tensor(proj_c1_global, pad_value=0.0) for p in plans]
                swa_shards = [p.slice_global_tensor(swa_kv_global, pad_value=0.0) for p in plans]
                proj_c2 = _sim_gather_to_global(plans, c2_shards)
                proj_c1 = _sim_gather_to_global(plans, c1_shards)
                swa_kv = _sim_gather_to_global(plans, swa_shards)
            else:
                proj_c2, proj_c1, swa_kv = proj_c2_global, proj_c1_global, swa_kv_global

            # C2
            kv_cand, pool_logits = proj_c2.split(head_dim, -1)
            latent_c2 = compress_and_normalize_kv_pairs(
                kv_cand, pool_logits, req_ids, pos_ids, pending_c2, hold_req_id, norm_w, eps
            )
            idx_k_c2 = torch.nn.functional.linear(latent_c2, idx_wk)
            idx_k_c2 = idx_k_c2 * torch.rsqrt(idx_k_c2.float().pow(2).mean(-1, keepdim=True) + eps).to(torch.bfloat16) * idx_k_norm_w
            rotate_and_cache_indexer_keys(idx_k_c2, freqs_cis, mem_idx, pos_ids, c2_idx_cache, 2, page_size // 2)
            rotate_and_cache_compressed_kv(latent_c2, freqs_cis, mem_idx, pos_ids, c2_kv_cache, 2, page_size // 2)

            # C1
            latent_c1 = proj_c1 * torch.rsqrt(proj_c1.float().pow(2).mean(-1, keepdim=True) + eps).to(torch.bfloat16) * norm_w
            idx_k_c1 = torch.nn.functional.linear(latent_c1, idx_wk)
            idx_k_c1 = idx_k_c1 * torch.rsqrt(idx_k_c1.float().pow(2).mean(-1, keepdim=True) + eps).to(torch.bfloat16) * idx_k_norm_w
            rotate_and_cache_indexer_keys(idx_k_c1, freqs_cis, mem_idx, pos_ids, c1_idx_cache, 1, page_size)
            rotate_and_cache_compressed_kv(latent_c1, freqs_cis, mem_idx, pos_ids, c1_kv_cache, 1, page_size)

            # SWA
            swa_write_slots = mem_idx.to(torch.int32)
            swa_rt_slots = (req_ids * 128 + (pos_ids % 128)).to(torch.int32)
            fused_kv_norm_rope_to_swa(
                kv=swa_kv,
                kv_norm_weight=kv_norm_w,
                eps=eps,
                freqs_cis=freqs_cis,
                position_ids=pos_ids,
                swa_write_slots=swa_write_slots,
                swa_runtime_write_slots=swa_rt_slots,
                swa_kv_buffer=swa_buf,
                swa_page_token_num=page_size,
                req_to_swa=swa_ring.view(-1, 584),
                bf16_rounding=True,
            )

        return pending_c2, c2_kv_cache, c2_idx_cache, c1_kv_cache, c1_idx_cache, swa_buf, swa_ring

    ref = _run_reference_or_cp(use_cp=False)
    got = _run_reference_or_cp(use_cp=True)
    for name, r_t, g_t in zip(
        ("pending_c2", "c2_kv", "c2_idx", "c1_kv", "c1_idx", "swa_buf", "swa_ring"), ref, got
    ):
        assert torch.equal(r_t, g_t), f"Mismatch in {name} for cp_size={cp_size}"


def _nccl_cp_worker(rank: int, world_size: int, port: int, result_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        from lightllm.common.basemodel.triton_kernel.mhc import hc_combine, hc_expand
        from lightllm.models.deepseek_v41.layer_infer.post_layer_infer import DeepseekV41PostLayerInfer

        device = torch.device(f"cuda:{rank}")
        dist_group = dist.new_group(list(range(world_size)))

        # Test multiple lengths including T < world_size, odd lengths, and YoCo tail + PostLayerInfer
        for total_tokens, tail_indices, active_cu in [
            (1, [0], [0, 1]),
            (3, [1, 2], [0, 2]),
            (131, list(range(3, 131)), [0, 64, 128]),
            (259, list(range(10, 25)) + list(range(131, 259)), [0, 15, 143]),
        ]:
            torch.manual_seed(2026 + total_tokens)
            hidden_dim = 512
            hc_mult = 4
            global_x = torch.randn((total_tokens, hidden_dim), dtype=torch.bfloat16, device=device)
            global_pre = torch.softmax(torch.randn((total_tokens, hc_mult), dtype=torch.float32, device=device), dim=-1)

            enc_plan = PrefillCPPlan.create_interleave(total_tokens, rank, world_size, device)
            local_x = enc_plan.slice_global_tensor(global_x, pad_value=0)
            gathered_x = enc_plan.gather_to_global(local_x, dist_group)
            assert torch.equal(gathered_x, global_x), f"rank {rank} encoder gather mismatch T={total_tokens}"

            # Expand to mHC streams locally, slice to owner-preserving tail, gather back
            local_streams = hc_expand(local_x, hc_mult)
            local_pre = enc_plan.slice_global_tensor(global_pre, pad_value=0)

            tail_idx = torch.tensor(tail_indices, dtype=torch.long, device=device)
            tail_plan = PrefillCPPlan.create_tail_plan(enc_plan, tail_idx)
            tail_streams = tail_plan.slice_parent_local_activations(local_streams, pad_value=0)
            tail_pre = tail_plan.slice_parent_local_activations(local_pre, pad_value=0)

            gathered_tail_streams = tail_plan.gather_to_global(tail_streams, dist_group)
            expected_tail_streams = hc_expand(global_x.index_select(0, tail_idx), hc_mult)
            assert torch.equal(gathered_tail_streams, expected_tail_streams)

            # Verify DeepseekV41PostLayerInfer._slice_get_last_input over real NCCL
            cu_t = torch.tensor(active_cu, dtype=torch.int32, device=device)
            post = DeepseekV41PostLayerInfer.__new__(DeepseekV41PostLayerInfer)
            state = SimpleNamespace(
                is_prefill=True,
                return_all_prompt_logics=False,
                decoder_active_cu_q_lens=cu_t,
                b1_cu_q_seq_len=cu_t,
                cp_plan=tail_plan,
                dist_group=dist_group,
                batch_size=len(active_cu) - 1,
            )
            got_last, got_n = post._slice_get_last_input((tail_streams, tail_pre), state)
            expected_last = hc_combine(
                expected_tail_streams,
                global_pre.index_select(0, tail_idx),
                cu_q_lens=cu_t,
            )
            assert got_n == len(active_cu) - 1
            assert torch.equal(got_last, expected_last), (
                f"rank {rank} post last_input mismatch max_diff={(got_last - expected_last).abs().max().item()}"
            )

        result_queue.put((rank, "ok"))
    except BaseException as exc:
        result_queue.put((rank, f"err: {exc!r}"))
        raise
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >=2 GPUs for real NCCL CP parity")
@pytest.mark.parametrize("world_size", [2, 4])
def test_real_nccl_multigpu_cp_gather_tail_and_post_parity(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs, found {torch.cuda.device_count()}")
    port = _find_free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_nccl_cp_worker, args=(world_size, port, q), nprocs=world_size, join=True)
    results = dict(q.get() for _ in range(world_size))
    assert results == {r: "ok" for r in range(world_size)}


def test_engram_weight_shared_shm_under_dp1_cp(monkeypatch):
    """Under dp=1 + CP8, EngramEmbeddingWeight MUST use shared /dev/shm and skip TP all_reduce."""
    import uuid
    from lightllm.models.deepseek_v41 import engram as engram_mod

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", f"cp_unit_{uuid.uuid4().hex[:8]}")
    monkeypatch.setattr(engram_mod, "get_dp_size", lambda: 1)
    monkeypatch.setattr(engram_mod, "_is_engram_numa_local_shm_enabled", lambda: False)
    monkeypatch.setattr(engram_mod, "register_cpu_tensor_storage", lambda t: None)
    all_reduce_calls = []
    monkeypatch.setattr(engram_mod, "all_reduce", lambda *a, **kw: all_reduce_calls.append((a, kw)))

    prefix = f"test_cp_engram_{uuid.uuid4().hex[:10]}"
    w = engram_mod.EngramEmbeddingWeight(
        prefix,
        num_embeddings=16,
        embedding_dim=64,
        tp_rank=0,
        tp_world_size=1,
        force_shared_shm=True,
    )
    try:
        assert w._host_shm is not None, "Expected shared /dev/shm allocation under dp=1 + force_shared_shm=True"
        assert w._shard_row_start == 0 and w._shard_row_end == 16
        assert w.tp_world_size_ == 1
        fake_emb = torch.ones((4, 2, 64), dtype=torch.bfloat16)
        reduced = w.reduce_embeddings(fake_emb, tp_group=None)
        assert reduced.shape == (4, 128)
        assert len(all_reduce_calls) == 0, "CP Engram must NOT issue TP all_reduce"
    finally:
        if w._host_shm is not None:
            shm = w._host_shm
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for DeepGEMM Indexer & SWA replay")
@pytest.mark.parametrize("cp_size", [2, 4])
def test_cuda_indexer_dense_paged_sparse_and_swa_replay_cp_parity(cp_size, monkeypatch):
    """Verify DeepseekV41IndexInfer (direct, dense, paged, sparse) and bound_swa_replay CP1==CP{2,4} parity."""
    from lightllm.common.attention_state.full_att.compressed_att.compressed_att_state import (
        CompressedAttentionConfig,
        CompressedAttentionState,
    )
    from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo
    from lightllm.models.deepseek_v41.layer_infer.indexer import DeepseekV41IndexInfer
    from lightllm.models.deepseek_v41.triton_kernel.attention import bound_swa_replay
    from lightllm.utils import vllm_utils

    if vllm_utils.vllm_ops is None:
        # Lightweight deterministic CUDA top-k shim when vllm_ops is absent in local test venv;
        # DeepGEMM fp8_mqa_logits, fp8_paged_mqa_logits, candidate_indexer_logits, and Triton
        # candidate/page-transform kernels all run natively on H200 CUDA.
        def _torch_topk_decode(logits, next_n, lengths, out_indices, num_rows, stride0, stride1, topk):
            width = logits.shape[1]
            cols = torch.arange(width, device=logits.device).unsqueeze(0)
            valid = cols < lengths.view(-1, 1)
            masked = torch.where(valid, logits.float(), torch.full_like(logits.float(), -float("inf")))
            k = min(topk, width)
            _, idx = torch.topk(masked, k, dim=-1, largest=True, sorted=True)
            out_indices.fill_(-1)
            k_cols = torch.arange(k, device=logits.device).unsqueeze(0)
            out_indices[:, :k] = torch.where(k_cols < lengths.view(-1, 1), idx.to(torch.int32), -1)

        monkeypatch.setattr(vllm_utils, "vllm_ops", SimpleNamespace(top_k_per_row_decode=_torch_topk_decode))

    device = torch.device("cuda")
    torch.manual_seed(77)

    # Layer 20 (C1, candidate_source=20) and Layer 24 (C1, sparse consumer)
    page_size = 64
    idx_heads = 32
    idx_dim = 128
    q_lora_rank = 128
    hidden_size = 128
    hold_req_id = 3
    hold_swa_slot = 511
    window = 128

    c1_cfg = CompressedAttentionConfig(
        logical_layer_groups=((20, 24),),
        compress_ratio=1,
        kv_dim=512,
        rope_dim=64,
        block_token_size=page_size,
        indexer_dim=idx_dim,
    )
    c1_state = CompressedAttentionState(layout_config=c1_cfg, page_size=page_size, device="cuda")
    # 1024 tokens => capacity > index_topk (512) and > candidate_topk_blocks*8 (when candidate_topk_blocks=8 => 64)
    c1_state.allocate_storage(token_capacity=2048)
    view20 = c1_state.get_layer_view(20)
    # Populate indexer_k using exact DeepGEMM paged layout: per page, 64 FP8 keys followed by 64 FP32 scales.
    num_pages = view20.indexer_k.shape[0]
    key_bytes = page_size * idx_dim
    view20.indexer_k[:, :key_bytes].copy_(
        torch.randn((num_pages, key_bytes), device=device).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    page_scales = torch.ones((num_pages, page_size), dtype=torch.float32, device=device).view(torch.uint8)
    view20.indexer_k[:, key_bytes : key_bytes + page_size * 4].copy_(page_scales)

    # 2 requests with cached prefix + odd chunk lengths (req 0: cached=600, q=5; req 1: cached=700, q=3 => T=8)
    # Also test T=2 (< cp_size=4) so ranks 2,3 get all-HOLD pad rows!
    net_cfg = {
        "compress_ratios": [1] * 40,
        "index_topk": 512,
        "index_n_heads": idx_heads,
        "index_head_dim": idx_dim,
        "rms_norm_eps": 1e-6,
        "index_source_layer_ids": [20, 24],
        "candidate_source_layer_id": 20,
        "candidate_topk_blocks": 8,  # candidate_capacity = 64 < capacity => exercises both build & sparse!
    }
    angles = torch.randn(2048, 32, dtype=torch.float32, device=device)
    freqs_cis = torch.complex(angles.cos(), angles.sin())

    idx20 = DeepseekV41IndexInfer(20, net_cfg)
    idx24 = DeepseekV41IndexInfer(24, net_cfg)
    idx20.freqs_cis = freqs_cis
    idx24.freqs_cis = freqs_cis

    wq_b_w = torch.randn((idx_heads * idx_dim, q_lora_rank), dtype=torch.bfloat16, device=device) * 0.02
    wp_w = torch.randn((idx_heads, hidden_size), dtype=torch.bfloat16, device=device) * 0.02

    class _Lin:
        def __init__(self, w):
            self.w = w

        def mm(self, inp, out=None):
            res = torch.nn.functional.linear(inp, self.w)
            if out is not None:
                out.copy_(res)
                return out
            return res

    lw = SimpleNamespace(idx_wq_b_=_Lin(wq_b_w), idx_weights_proj_=_Lin(wp_w))

    req_to_tok = torch.zeros((4, 2048), dtype=torch.int32, device=device)
    req_to_tok[0, :704] = torch.arange(0, 704, dtype=torch.int32, device=device)
    req_to_tok[1, :768] = torch.arange(704, 1472, dtype=torch.int32, device=device)
    req_to_tok[hold_req_id, :] = 1984  # HOLD page at end
    req_mgr = SimpleNamespace(HOLD_REQUEST_ID=hold_req_id, req_to_token_indexs=req_to_tok)

    def _make_state(b_req, b_seq, b_ready, force_paged: bool):
        q_lens = b_seq - b_ready
        T = int(q_lens.sum().item())
        pos_list, req_list, batch_list = [], [], []
        for bi in range(b_req.numel()):
            r0 = int(b_ready[bi].item())
            ql = int(q_lens[bi].item())
            pos_list.extend(range(r0, r0 + ql))
            req_list.extend([int(b_req[bi].item())] * ql)
            batch_list.extend([bi] * ql)

        st = DeepseekV41InferStateInfo()
        st.is_prefill = True
        st.batch_size = int(b_req.numel())
        st.b_req_idx = b_req
        st.b_seq_len = b_seq
        st.b_ready_cache_len = b_ready
        st.b_q_seq_len = q_lens
        st.b1_cu_q_seq_len = torch.nn.functional.pad(q_lens.cumsum(0, dtype=torch.int32), (1, 0))
        st.b_q_start_loc = st.b1_cu_q_seq_len[:-1]
        st.max_q_seq_len = 1 if force_paged else int(q_lens.max().item())
        st.max_kv_seq_len = int(b_seq.max().item())
        st.total_token_num = int(b_seq.sum().item())
        st.input_ids = torch.arange(T, dtype=torch.int64, device=device)
        st.position_ids = torch.tensor(pos_list, dtype=torch.int32, device=device)
        st.mem_index = torch.arange(T, dtype=torch.int64, device=device)
        st.dsv4_sparse_req_idx = torch.tensor(req_list, dtype=torch.int32, device=device)
        st._dsv4_token_to_batch_idx = torch.tensor(batch_list, dtype=torch.int32, device=device)
        st.dsv4_swa_indices = torch.full((T, window), -1, dtype=torch.int32, device=device)
        st.dsv4_swa_indices[:, 0] = torch.arange(T, dtype=torch.int32, device=device)
        st.dsv4_swa_lengths = torch.full((T,), 16, dtype=torch.int32, device=device)
        st.dsv4_swa_write_slots = torch.arange(T, dtype=torch.int32, device=device)
        st.dsv4_swa_runtime_write_slots = torch.arange(T, dtype=torch.int32, device=device)
        st.position_cos_sliding = torch.ones((T, 32), dtype=torch.float32, device=device)
        st.position_sin_sliding = torch.zeros((T, 32), dtype=torch.float32, device=device)
        st.position_cos_compress = torch.ones((T, 32), dtype=torch.float32, device=device)
        st.position_sin_compress = torch.zeros((T, 32), dtype=torch.float32, device=device)
        st.engram_embedding_row_ids = torch.zeros((T, 2, 24), dtype=torch.int64, device=device)
        st.req_manager = req_mgr
        st.prefill_att_state = SimpleNamespace(HOLD_SWA_SLOT=hold_swa_slot, init_state=lambda: None)
        st.get_compressed_kv_state = lambda layer_id: c1_state
        st.get_compressed_kv_view = lambda layer_id: view20
        return st

    # Test: (1) single-request dense fp8_mqa_logits + sparse L24,
    #       (2) multi-request CP auto-paged vs CP1 paged + sparse L24 (guards against DeepGEMM dense tile overflow!),
    #       (3) T=2 < cp_size=4 where ranks 2,3 hold ONLY HOLD pad rows!
    for ref_force_paged, cp_force_paged, b_req, b_seq, b_ready in [
        (
            False,
            False,
            torch.tensor([0], dtype=torch.int32, device=device),
            torch.tensor([611], dtype=torch.int32, device=device),
            torch.tensor([600], dtype=torch.int32, device=device),
        ),
        (
            True,
            False,
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            torch.tensor([605, 703], dtype=torch.int32, device=device),
            torch.tensor([600, 700], dtype=torch.int32, device=device),
        ),
        (
            True,
            True,
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            torch.tensor([601, 701], dtype=torch.int32, device=device),
            torch.tensor([600, 700], dtype=torch.int32, device=device),
        ),
    ]:
        ref_state = _make_state(b_req, b_seq, b_ready, ref_force_paged)
        T = int(ref_state.input_ids.numel())
        torch.manual_seed(321 + T)
        x_global = torch.randn((T, hidden_size), dtype=torch.bfloat16, device=device)
        q_lora_global = torch.randn((T, q_lora_rank), dtype=torch.bfloat16, device=device)

        # Reference CP1: layer 20 (dense/paged + build candidates) then layer 24 (sparse using candidates)
        ref20 = idx20.build_metadata(x_global, q_lora_global, ref_state, lw)
        ref24 = idx24.build_metadata(x_global, q_lora_global, ref_state, lw)

        # Also check bound_swa_replay on global state with b_ready_cache_len > 0
        bound_swa_replay(ref_state, rows=slice(None), window=window)

        for r in range(cp_size):
            cp_state = _make_state(b_req, b_seq, b_ready, cp_force_paged)
            plan = PrefillCPPlan.create_interleave(T, r, cp_size, device)
            cp_state._apply_cp_plan_to_state(plan)

            # Verify HOLD pad rows have valid_rows=False and SWA length=1 with HOLD_SWA_SLOT
            if plan.pad_tokens > 0:
                assert not torch.any(cp_state.dsv4_moe_valid_rows[plan.local_real_tokens :])
                assert torch.all(cp_state.dsv4_swa_lengths[plan.local_real_tokens :] == 1)
                assert torch.all(cp_state.dsv4_swa_indices[plan.local_real_tokens :, 0] == hold_swa_slot)

            x_loc = plan.slice_global_tensor(x_global, pad_value=0)
            ql_loc = plan.slice_global_tensor(q_lora_global, pad_value=0)

            got20 = idx20.build_metadata(x_loc, ql_loc, cp_state, lw)
            got24 = idx24.build_metadata(x_loc, ql_loc, cp_state, lw)

            if plan.local_real_tokens > 0:
                idx = plan.real_global_indices
                assert torch.equal(got20["extra_lengths"][: plan.local_real_tokens], ref20["extra_lengths"][idx])
                assert torch.equal(got20["extra_indices"][: plan.local_real_tokens], ref20["extra_indices"][idx])
                assert torch.equal(got24["extra_lengths"][: plan.local_real_tokens], ref24["extra_lengths"][idx])
                assert torch.equal(got24["extra_indices"][: plan.local_real_tokens], ref24["extra_indices"][idx])
            if plan.pad_tokens > 0:
                assert torch.all(got20["extra_lengths"][plan.local_real_tokens :] == 0)
                assert torch.all(got24["extra_lengths"][plan.local_real_tokens :] == 0)


def test_dspark_collector_and_skip_decoder_cp_sync(monkeypatch):
    """Regression: multi-token & zero-token cp_global_input_ids + layer-20 skip_decoder CP sync."""
    from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import (
        DeepseekV41TransformerLayerInfer,
    )
    from lightllm.models.deepseek_v41.model import DeepseekV41LayerHiddenCollector
    from lightllm.distributed import communication_op

    # 1. DeepseekV41LayerHiddenCollector must not evaluate Tensor as bool (handles multi-token & [0]).
    collector = DeepseekV41LayerHiddenCollector.__new__(DeepseekV41LayerHiddenCollector)
    collector.layer_ids = frozenset({37})
    collector.model = SimpleNamespace(
        config={"kv_source_layer_ids": [2, 8, 14, 20], "hidden_size": 4},
        pre_infer=SimpleNamespace(_tpsp_allgather=lambda input, infer_state: input),
    )

    for global_ids in (
        torch.tensor([10, 20, 30], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
    ):
        collector.layer_hiddens = [torch.ones((global_ids.numel(), 4), dtype=torch.bfloat16)]
        decoder = SimpleNamespace(
            is_prefill=True,
            cp_plan=None,
            need_dp_prefill_balance=False,
            b_ready_cache_len=torch.zeros((1,), dtype=torch.int32),
            b_q_start_loc=torch.zeros((1,), dtype=torch.int32),
            input_ids=torch.full((1,), 999, dtype=torch.int64),
            cp_global_input_ids=global_ids,
        )
        parent = SimpleNamespace(
            is_prefill=True,
            skip_decoder=False,
            decoder_is_dummy=False,
            decoder_state=decoder,
            decoder_token_indices=slice(None),
        )
        out = collector.finish_output(parent)
        assert torch.equal(out.spec_hidden_prefill_input_ids, global_ids)

    # 2. Layer 20 skip_decoder under CP must issue a stream-ordered all_reduce after _write_global_kv.
    events = []
    monkeypatch.setattr(
        communication_op,
        "all_reduce",
        lambda buf, group=None, async_op=False: events.append(("all_reduce", buf.shape, group)),
    )
    layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    layer.layer_num_ = 20
    layer.decoder_start_layer = 20
    layer.is_kv_source = True
    layer.hc_mult = 4
    layer.embed_dim_ = 8
    layer.next_engram = None
    fake_x = torch.zeros((2, 8), dtype=torch.bfloat16)
    layer._hc_attn_in = lambda inp, st, lw: (fake_x, fake_x, fake_x, fake_x, fake_x)
    layer._write_global_kv = lambda x, st, lw: events.append(("write_global_kv", x.shape))

    fake_group = object()
    state = SimpleNamespace(
        skip_decoder=True,
        decoder_state=None,
        return_all_prompt_logics=False,
        cp_plan=PrefillCPPlan.create_interleave(4, 0, 2, torch.device("cpu")),
        dist_group=fake_group,
    )
    out_streams, out_pre = layer.context_forward(fake_x, state, layer_weight=None)
    assert out_streams.shape == (0, 32) and out_pre.shape == (0, 4)
    assert events == [
        ("write_global_kv", torch.Size([2, 8])),
        ("all_reduce", torch.Size([1]), fake_group),
    ]


@pytest.mark.parametrize("lengths", [(1, 1, 1, 1), (0, 5, 0, 3), (7, 0, 11, 15), (4, 8, 12, 0)])
@pytest.mark.parametrize("pad", [0, 1, 3])
def test_indexer_align_cp_queries(lengths, pad):
    from lightllm.models.deepseek_v41.layer_infer.indexer import _align_cp_queries

    owners = [i for i, length in enumerate(lengths) for _ in range(length)]
    page_rows = torch.tensor(owners + [0] * pad, dtype=torch.int32)
    gather, restore = _align_cp_queries(page_rows, len(owners), len(lengths), 4)
    assert torch.equal(gather[restore], torch.arange(len(page_rows)))
    padded = page_rows[gather.clamp_max(len(owners) - 1)]
    for tile in padded.split(4):
        assert torch.all(tile == tile[0])
