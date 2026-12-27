"""FA3 NVFP4 prefill, sliding windows, and automatic fallback."""
from types import SimpleNamespace
import pytest
import torch

from unit_tests.common.att_resources.test_nvfp4 import (
    requires_nvfp4_cuda,
    quantize_nvfp4_kv,
    dequantize,
    reference_attention,
    check_gqa_backend,
)


@requires_nvfp4_cuda
@pytest.mark.parametrize("page_size", [1, 16])
def test_fa3_registered_backend(page_size: int):
    if (
        torch.cuda.get_device_capability() != (9, 0)
        or not pytest.importorskip("sgl_kernel.flash_attn").is_fa3_supported()
    ):
        pytest.skip("FA3 unavailable")
    check_gqa_backend(backend_names=("fa3", "triton"), dim=128, page_size=page_size)


@requires_nvfp4_cuda
@pytest.mark.parametrize("dim", [16, 32, 64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal,window", [(True, (-1, -1)), (True, (31, 0)), (False, (-1, -1))])
def test_once_dequantized_varlen_prefill_matches_reference(dim, dtype, causal, window):
    from lightllm.common.basemodel.triton_kernel.kv_copy.dequantize_nvfp4 import dequantize_nvfp4_kv
    from lightllm.utils.sgl_utils import flash_attn_varlen_func

    sgl_fa3 = pytest.importorskip("sgl_kernel.flash_attn")
    if torch.cuda.get_device_capability() != (9, 0) or flash_attn_varlen_func is None or not sgl_fa3.is_fa3_supported():
        pytest.skip("SGL FA3 varlen is unavailable on this GPU")
    torch.manual_seed(67)
    raw = torch.randn(600, 4, dim, device="cuda", dtype=dtype)
    k = torch.empty(600, 2, dim // 2 + dim // 16, device="cuda", dtype=torch.uint8)
    v = torch.empty_like(k)
    quantize_nvfp4_kv(raw, torch.arange(600, device="cuda"), k, v)
    kd, vd = dequantize(k, dim, dtype), dequantize(v, dim, dtype)
    table = torch.stack([torch.randperm(600, device="cuda") for _ in range(3)])
    requests = torch.tensor([2, 0, 1], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([73, 272, 1], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 73, 345, 346], device="cuda", dtype=torch.int32)
    cu_q = torch.tensor([0, 31, 160, 161], device="cuda", dtype=torch.int32)
    staged_k = torch.empty(346, 2, dim, device="cuda", dtype=dtype)
    staged_v = torch.empty_like(staged_k)
    dequantize_nvfp4_kv(k, v, table, requests, lengths, cu_k, 272, staged_k, staged_v, tile_requests=None)
    expected_k = torch.cat([kd[table[r, :n]] for r, n in zip([2, 0, 1], [73, 272, 1])])
    expected_v = torch.cat([vd[table[r, :n]] for r, n in zip([2, 0, 1], [73, 272, 1])])
    assert torch.equal(staged_k.float(), expected_k) and torch.equal(staged_v.float(), expected_v)
    q = torch.randn(161, 10, dim, device="cuda", dtype=dtype)
    output = flash_attn_varlen_func(
        q,
        staged_k,
        staged_v,
        cu_q,
        cu_k,
        129,
        272,
        causal=causal,
        window_size=window,
    )
    positions = torch.cat([torch.arange(42, 73), torch.arange(143, 272), torch.arange(1)]).cuda()
    req = requests.repeat_interleave(torch.tensor([31, 129, 1], device="cuda"))
    visible = positions + 1 if causal else lengths.repeat_interleave(torch.tensor([31, 129, 1], device="cuda"))
    expected = reference_attention(q, kd, vd, table, req, visible, positions, window)
    # Compare decoded KV with FP32 accumulation. Absolute floors allow two BF16 or four FP16 ULPs at unit scale.
    tol = 0.014 if dtype == torch.bfloat16 else 0.003
    torch.testing.assert_close(output.float(), expected, atol=tol, rtol=tol)


def test_nvfp4_fa3_respects_sgl_device_support(monkeypatch):
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4.fa3_prefill import NVFP4FA3PrefillBackend
    from lightllm.utils import sgl_utils

    sgl_fa3 = pytest.importorskip("sgl_kernel.flash_attn")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    monkeypatch.setattr(sgl_fa3, "is_fa3_supported", lambda: False)
    monkeypatch.setattr(sgl_utils, "flash_attn_varlen_func", lambda *args, **kwargs: pytest.fail("unsupported FA3"))
    with pytest.raises(NotImplementedError, match="unavailable on this GPU"):
        NVFP4FA3PrefillBackend.check_runtime_available("main", None, None)


@pytest.mark.parametrize("setting", [None, "0", "1"])
def test_nvfp4_fa3_respects_cpu_cache_sync(monkeypatch, setting):
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4.fa3_prefill import NVFP4FA3PrefillBackend
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4.triton_prefill import NVFP4TritonPrefillBackend
    from lightllm.utils.envs_utils import enable_env_vars

    if setting is None:
        monkeypatch.delenv("LIGHTLLM_FA3_CPU_CACHE_SYNC", raising=False)
    else:
        monkeypatch.setenv("LIGHTLLM_FA3_CPU_CACHE_SYNC", setting)
    enable_env_vars.cache_clear()
    try:
        assert NVFP4FA3PrefillBackend.requires_cpu_cache_sync.fget(None) is (setting == "1")
        assert NVFP4TritonPrefillBackend.requires_cpu_cache_sync.fget(None) is False
    finally:
        enable_env_vars.cache_clear()


@requires_nvfp4_cuda
def test_fa3_prefill_falls_back_above_dequant_grid_limit_and_recovers():
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttInputs
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4.fa3_prefill import NVFP4FA3PrefillBackend
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4.triton_prefill import NVFP4TritonPrefillMetadata
    from unit_tests.common.attention.build_info import build_info

    if (
        torch.cuda.get_device_capability() != (9, 0)
        or not pytest.importorskip("sgl_kernel.flash_attn").is_fa3_supported()
    ):
        pytest.skip("SGL FA3 varlen is unavailable on this GPU")
    config = gqa_att_config(1, 1, 64, torch.bfloat16, "nvfp4kv")
    backend = NVFP4FA3PrefillBackend("main", 0, config, build_info())
    for rows, fallback in ((65535, False), (65536, True), (7, False)):
        cu = torch.arange(rows + 1, dtype=torch.int32, device="cuda")
        ids = cu[:-1]
        state = SimpleNamespace(
            b_req_idx=ids,
            b_q_start_loc=ids,
            b_seq_len=torch.ones_like(ids),
            b_ready_cache_len=torch.zeros_like(ids),
            max_q_seq_len=1,
            max_kv_seq_len=1,
            total_token_num=rows,
            b1_cu_q_seq_len=cu,
            b1_cu_kv_seq_len=cu,
            req_manager=SimpleNamespace(req_to_token_indexs=ids[:, None]),
        )
        metadata = backend.create_att_metadata(state)
        assert isinstance(metadata, NVFP4TritonPrefillMetadata) is fallback
        q = torch.zeros(rows, 1, 64, dtype=config.dtype, device="cuda")
        kv = torch.full((rows, 1, 36), 0x22, dtype=torch.uint8, device="cuda")
        kv[..., 32:] = 0x30
        out = backend.forward(state, metadata, GQAAttInputs(q, kv, kv), torch.empty_like(q))
        torch.testing.assert_close(out, torch.full_like(out, 0.5), atol=0, rtol=0)


@requires_nvfp4_cuda
@pytest.mark.parametrize("causal,right", [(True, 0), (False, 3)])
def test_fa3_window_packs_only_visible_history(causal: bool, right: int):
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttInputs
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4.fa3_prefill import NVFP4FA3PrefillBackend
    from unit_tests.common.attention.build_info import build_info

    if (
        torch.cuda.get_device_capability() != (9, 0)
        or not pytest.importorskip("sgl_kernel.flash_attn").is_fa3_supported()
    ):
        pytest.skip("SGL FA3 varlen is unavailable on this GPU")
    config = gqa_att_config(4, 2, 64, torch.bfloat16, "nvfp4kv", causal=causal, sliding_window=(31, right))
    backend = NVFP4FA3PrefillBackend(role="main", microbatch_index=0, att_config=config, build_info=build_info())
    table = torch.stack([torch.randperm(8192, device="cuda") for _ in range(2)])
    raw = torch.randn(8192, 4, 64, device="cuda", dtype=config.dtype)
    k = torch.empty((8192, 2, 36), device="cuda", dtype=torch.uint8)
    v = torch.empty_like(k)
    quantize_nvfp4_kv(kv=raw, token_indices=torch.arange(8192, device="cuda"), k_out=k, v_out=v)
    q = torch.randn(8, 4, 64, device="cuda", dtype=config.dtype)
    kd, vd = (dequantize(rows=x, dim=64, dtype=q.dtype) for x in (k, v))

    def poisoned_workspace(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device):
        return torch.full(shape, float("nan"), dtype=dtype, device=device)

    for history in (0, 8000, 31, 32, 0):
        lengths = torch.tensor([history + 5, 5], device="cuda", dtype=torch.int32)
        ready = torch.tensor([history, 2], device="cuda", dtype=torch.int32)
        ids = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
        state = SimpleNamespace(
            total_token_num=history + 10,
            max_cache_len=max(history, 2),
            input_ids=ids.new_empty((8,)),
            max_kv_seq_len=history + 5,
            max_q_seq_len=5,
            req_manager=SimpleNamespace(req_to_token_indexs=table),
            b_req_idx=ids,
            b_seq_len=lengths,
            b_ready_cache_len=ready,
            b1_cu_q_seq_len=torch.tensor([0, 5, 8], device="cuda", dtype=torch.int32),
            b1_cu_kv_seq_len=torch.tensor([0, history + 5, history + 10], device="cuda", dtype=torch.int32),
        )
        meta = backend.create_att_metadata(infer_state=state)
        assert meta.total_kv_tokens == min(history, 31) + 10
        assert (meta.cu_kv is state.b1_cu_kv_seq_len) is (history <= 31)
        assert meta.cu_kv.tolist() == [0, min(history, 31) + 5, min(history, 31) + 10]
        out = backend.forward(
            infer_state=state,
            att_metadata=meta,
            att_inputs=GQAAttInputs(q=q, k_cache=k, v_cache=v),
            out=torch.empty_like(q),
            alloc_func=poisoned_workspace,
        )
        counts = torch.tensor([5, 3], device="cuda")
        pos = torch.cat([torch.arange(history, history + 5, device="cuda"), torch.arange(2, 5, device="cuda")])
        ref = reference_attention(
            q=q,
            kd=kd,
            vd=vd,
            table=table,
            req=ids.repeat_interleave(counts),
            visible=pos + 1 if causal else lengths.repeat_interleave(counts),
            positions=pos,
            sliding_window=config.sliding_window,
        )
        torch.testing.assert_close(out.float(), ref, atol=0.014, rtol=0.014)


@requires_nvfp4_cuda
def test_fa3_selector_and_workspace_limit(monkeypatch):
    from lightllm.common.attention.backend import selector
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4.fa3_prefill import NVFP4FA3PrefillBackend
    from lightllm.common.attention.backend.backends.gqa.gqa_nvfp4.triton_prefill import (
        NVFP4TritonPrefillBackend,
        NVFP4TritonPrefillMetadata,
    )
    from unit_tests.common.attention.build_info import build_info, select_backend

    cfg = gqa_att_config(8, 8, 128, torch.bfloat16, "nvfp4kv")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    info = build_info(max_seq_len=65537)
    monkeypatch.setattr(
        selector, "runtime_is_available", lambda backend_cls, **kwargs: backend_cls is NVFP4TritonPrefillBackend
    )
    assert type(select_backend(cfg, "prefill", "auto", build_info=info)) is NVFP4TritonPrefillBackend
    with pytest.raises(ValueError, match="fa3.*not available"):
        select_backend(cfg, "prefill", "fa3", build_info=info)
    backend = NVFP4FA3PrefillBackend("main", 0, cfg, info)
    for n in (65536, 65537, 65535):
        cu = torch.tensor([0, n], device="cuda", dtype=torch.int32)
        state = SimpleNamespace(
            b_req_idx=cu[:1],
            b_seq_len=cu[1:],
            b_ready_cache_len=cu[:1],
            b_q_start_loc=cu[:1],
            b1_cu_kv_seq_len=cu,
            b1_cu_q_seq_len=cu,
            max_q_seq_len=n,
            max_kv_seq_len=n,
            total_token_num=n,
            req_manager=SimpleNamespace(req_to_token_indexs=cu.view(1, -1)),
        )
        assert isinstance(backend.create_att_metadata(state), NVFP4TritonPrefillMetadata) is (n > 65536)


@requires_nvfp4_cuda
def test_skewed_dequantization_bounds_grid_and_clears_unused_tail():
    from lightllm.common.basemodel.triton_kernel.kv_copy.dequantize_nvfp4 import dequantize_nvfp4_kv, plan_dequant_tiles

    lengths = torch.tensor([1] * 127 + [16381, 19, 37] + [1] * 126, device="cuda", dtype=torch.int32)
    cu = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    n = 16690
    total = n + 53
    assert cu[-1] == n
    tiles = plan_dequant_tiles(cu_seqlens=cu, total=total, max_length=16381)
    assert tiles.numel() == total // 16 + 256
    table = torch.arange(16385, device="cuda", dtype=torch.int32)[None].expand(256, -1)
    kv = torch.full((16385, 1, 36), 0x22, dtype=torch.uint8, device="cuda")
    kv[:, 0, 32:] = 0x30
    out = torch.full((2, total, 1, 64), float("nan"), dtype=torch.bfloat16, device="cuda")
    dequantize_nvfp4_kv(
        k=kv,
        v=kv,
        table=table,
        requests=torch.arange(256, device="cuda"),
        lengths=lengths + 1,
        cu_seqlens=cu,
        max_length=16381,
        k_out=out[0],
        v_out=out[1],
        tile_requests=tiles,
    )
    assert (out[:, :n] == 0.5).all() and (out[:, n:] == 0).all()


@pytest.mark.parametrize("capability", [(8, 9), (10, 0)])
def test_fa3_rejects_unsupported_rank_before_runtime_probe(monkeypatch, capability):
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from unit_tests.common.attention.build_info import build_info, select_backend

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    cfg = gqa_att_config(8, 8, 128, torch.bfloat16, "nvfp4kv")
    with pytest.raises(ValueError, match="Hopper"):
        select_backend(cfg, "prefill", "fa3", build_info=build_info())
