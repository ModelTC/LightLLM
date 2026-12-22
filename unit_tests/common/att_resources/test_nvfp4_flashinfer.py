"""Check paged NVFP4 scale views against FP32 attention on decoded bytes."""

import pytest
import torch

from unit_tests.common.att_resources.test_nvfp4 import (
    requires_nvfp4_cuda,
    quantize_nvfp4_kv,
    dequantize,
    check_gqa_backend,
)


@requires_nvfp4_cuda
@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("page_size", [1, 16])
def test_flashinfer_registered_backend(dim: int, page_size: int):
    pytest.importorskip("flashinfer")
    if torch.cuda.get_device_capability() == (10, 7):
        pytest.skip("NVFP4 FlashInfer unavailable")
    check_gqa_backend(backend_names=("flashinfer", "flashinfer"), dim=dim, page_size=page_size)


@requires_nvfp4_cuda
def test_mtp_requires_triton_decode():
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from unit_tests.common.attention.build_info import build_info, select_backend

    config = gqa_att_config(num_heads=8, num_kv_heads=2, head_dim=128, dtype=torch.bfloat16, llm_kv_type="nvfp4kv")
    info = build_info(max_decode_rows_per_request=3)
    with pytest.raises(ValueError, match="one query per request"):
        select_backend(config, "decode", "flashinfer", build_info=info, mtp_step=2)


@requires_nvfp4_cuda
@pytest.mark.parametrize("infer_page_size", [None, 4])
def test_nvfp4_flashinfer_decode_graph_refreshes_paged_lengths_and_scales(monkeypatch, infer_page_size):
    monkeypatch.delenv("LIGHTLLM_INFER_PAGE_SIZE", raising=False)
    if infer_page_size is not None:
        monkeypatch.setenv("LIGHTLLM_INFER_PAGE_SIZE", str(infer_page_size))
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttInputs
    from lightllm.common.attention.backend.manager import AttentionBackendManager
    from unit_tests.common.attention.backends.attention_runner import shared_workspace
    from unit_tests.common.attention.backends.step_fixture import configure_infer_state
    from unit_tests.common.attention.backends.test_gqa_flashinfer import make_batch, paged_token_map, reference
    from unit_tests.common.attention.build_info import build_info, select_backend

    pytest.importorskip("flashinfer")
    if torch.cuda.get_device_capability() == (10, 7):
        pytest.skip("NVFP4 FlashInfer is unavailable on SM107")

    torch.manual_seed(617)
    dtype, dim, page_size = torch.bfloat16, 128, 16
    table = paged_token_map(3, page_size, seed=7)
    capacity = table.numel()
    raw = torch.randn(capacity, 4, dim, dtype=dtype, device="cuda")
    slots = torch.arange(capacity, device="cuda")
    k = torch.empty((capacity, 2, 72), dtype=torch.uint8, device="cuda")
    v = torch.empty_like(k)
    quantize_nvfp4_kv(raw, slots, k, v)
    q = torch.randn(3, 8, dim, dtype=dtype, device="cuda")
    out = torch.empty_like(q)
    config = gqa_att_config(8, 2, dim, dtype, "nvfp4kv")
    backend = select_backend(
        config,
        "decode",
        "flashinfer",
        build_info=build_info(page_size=page_size, graph_max_kv_seq_len=512),
    )
    assert backend.infer_page_size == (infer_page_size or page_size)
    manager = AttentionBackendManager()

    def make_state(reqs, lengths):
        return configure_infer_state(
            make_batch(table, reqs, lengths, graph_capacity=512),
            attention_backend_manager=manager,
            input_ids=torch.zeros(len(reqs), device="cuda", dtype=torch.int64),
        )

    batch = make_state([0, 1, 2], [20, 34, 18])
    shared_workspace(backend, batch)
    att_inputs = GQAAttInputs(q, k, v)
    from lightllm.common.basemodel.cuda_graph import CudaGraph

    batch.att_metadata = {config: backend.create_att_metadata(batch)}
    graph = CudaGraph(
        batch_step_size_before_split=3,
        split_batch_size=3,
        batch_step_size_after_split=3,
        max_batch_size=3,
        max_len_in_batch=512,
    )

    def run(step):
        return backend.forward(infer_state=step, att_metadata=step.att_metadata[config], att_inputs=att_inputs, out=out)

    graph.capture_decode(decode_func=run, infer_state=batch)
    for reqs, lengths in [([2, 0, 1], [509, 16, 257]), ([1, 2, 0], [1, 33, 7])]:
        runtime = make_state(reqs, lengths)
        runtime.att_metadata = {config: backend.create_att_metadata(runtime)}
        assert runtime.att_metadata[config].wrapper is batch.att_metadata[config].wrapper
        raw.mul_(0.5)
        quantize_nvfp4_kv(raw, slots, k, v)
        graph.replay(infer_state=runtime)
        kd, vd = dequantize(k, dim, dtype), dequantize(v, dim, dtype)
        expected = reference(q, kd, vd, table, reqs, lengths, [x - 1 for x in lengths])
        # BF16 output vs FP32 on decoded bytes. Allow softmax rounding and cancellation near zero.
        torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_flashinfer_rank_rejection_precedes_machine_probe(monkeypatch, phase: str):
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from unit_tests.common.attention.build_info import build_info, select_backend

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 7))
    cfg = gqa_att_config(8, 2, 128, torch.bfloat16, "nvfp4kv")
    with pytest.raises(ValueError, match="NVFP4 FlashInfer is unavailable"):
        select_backend(cfg, phase, "flashinfer", build_info=build_info())


@requires_nvfp4_cuda
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_flashinfer_auto_fallback_and_ep_exclusion(monkeypatch, phase: str):
    from lightllm.common.attention.backend import selector
    from lightllm.common.attention.backend.backends.gqa import gqa_att_config
    from unit_tests.common.attention.build_info import build_info, select_backend

    pytest.importorskip("flashinfer")
    if torch.cuda.get_device_capability() == (10, 7):
        pytest.skip("FlashInfer disabled on SM107")
    cfg = gqa_att_config(8, 2, 128, torch.bfloat16, "nvfp4kv")
    tried = []

    def available(backend_cls, **kwargs):
        tried.append(backend_cls.__name__)
        return "Triton" in backend_cls.__name__

    monkeypatch.setattr(selector, "runtime_is_available", available)
    for ep in (True, False):
        tried.clear()
        backend = select_backend(cfg, phase, "auto", build_info=build_info(), enable_ep_moe=ep)
        assert "Triton" in type(backend).__name__
        assert any("FlashInfer" in name for name in tried) is (not ep)
    with pytest.raises(ValueError, match="flashinfer.*not available"):
        select_backend(cfg, phase, "flashinfer", build_info=build_info())
