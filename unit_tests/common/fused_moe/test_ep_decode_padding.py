from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe import grouped_fused_moe_ep as ep
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep import deepgemm, prefill_decode_sync as sync
from lightllm.common.basemodel.triton_kernel.fused_moe.deepep_expanded_layout_kernels import ep_reduce_decode_output


@pytest.mark.parametrize(
    argnames="hopper,prefill_overlap,decode_overlap,previous_event,zero_padding",
    argvalues=[
        (True, False, False, None, False),
        (False, False, False, None, True),
        (True, True, False, None, False),
        (True, False, True, None, False),
        (True, False, False, object(), False),
    ],
)
def test_decode_dispatch_padding(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    hopper: bool,
    prefill_overlap: bool,
    decode_overlap: bool,
    previous_event: object | None,
    zero_padding: bool,
):
    args = SimpleNamespace(
        enable_prefill_microbatch_overlap=prefill_overlap, enable_decode_microbatch_overlap=decode_overlap
    )
    monkeypatch.setattr(target=sync, name="get_env_start_args", value=lambda: args)
    request.addfinalizer(finalizer=deepgemm._device_properties.cache_clear)
    properties = Mock(return_value=SimpleNamespace(major=9 if hopper else 10))
    monkeypatch.setattr(target=torch.cuda, name="get_device_properties", value=properties)
    monkeypatch.setattr(target=sync, name="get_deepep_num_max_dispatch_tokens_per_rank_decode", value=lambda: 80)
    monkeypatch.setattr(target=sync, name="get_mk_alignment_for_contiguous_layout", value=lambda: 128)
    monkeypatch.setattr(target=sync, name="per_token_group_quant_fp8", value=Mock(return_value=(None, None)))
    buffer = Mock()
    buffer.dispatch.side_effect = StopIteration
    x = torch.empty(size=(1, 128), dtype=torch.bfloat16)
    w1 = torch.empty(size=(1, 256, 128), dtype=torch.float8_e4m3fn)
    w2 = torch.empty(size=(1, 128, 128), dtype=torch.float8_e4m3fn)
    with pytest.raises(expected_exception=StopIteration):
        sync.fused_experts_impl(
            hidden_states=x,
            w1=w1,
            w2=w2,
            topk_weights=torch.ones(size=(1, 1)),
            topk_idx=torch.zeros(size=(1, 1), dtype=torch.int64),
            num_experts=1,
            buffer=buffer,
            is_prefill=False,
            use_fp8_w8a8=True,
            use_fp8_all2all=True,
            previous_event=previous_event,
        )
    properties.assert_called_once_with(device=x.device)
    dispatch = buffer.dispatch.call_args.kwargs
    assert dispatch["do_zero_padding"] is zero_padding
    assert dispatch["expert_alignment"] == 128
    assert dispatch["do_expand"] and not dispatch["do_cpu_sync"]
    assert not dispatch["async_with_compute_stream"]


def test_decode_device_cache_and_sm_restore(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    request.addfinalizer(finalizer=deepgemm._device_properties.cache_clear)
    hopper = torch.device(device="cuda:101")
    other = torch.device(device="cuda:102")
    properties = Mock(side_effect=[SimpleNamespace(major=9, multi_processor_count=132), SimpleNamespace(major=10)])
    monkeypatch.setattr(target=torch.cuda, name="get_device_properties", value=properties)
    backend = Mock()
    monkeypatch.setattr(target=deepgemm, name="deep_gemm", value=backend)
    assert not deepgemm.decode_requires_zero_padding(device=hopper)
    assert deepgemm.decode_requires_zero_padding(device=other)
    with deepgemm.use_full_deepgemm_sms(device=hopper, compact_decode=True):
        backend.get_num_sms.assert_not_called()
    with deepgemm.use_full_deepgemm_sms(device=hopper, prefill_overlap=True):
        backend.get_num_sms.assert_not_called()
    with deepgemm.use_full_deepgemm_sms(device=hopper, decode_overlap=True):
        backend.get_num_sms.assert_not_called()
    with deepgemm.use_full_deepgemm_sms(device=hopper, previous_event=object()):
        backend.get_num_sms.assert_not_called()
    backend.get_num_sms.side_effect = [116, 132, 108]
    with deepgemm.use_full_deepgemm_sms(device=hopper):
        assert backend.set_num_sms.call_args.args == (132,)
    with deepgemm.use_full_deepgemm_sms(device=hopper):
        assert backend.set_num_sms.call_count == 2
    with pytest.raises(expected_exception=RuntimeError):
        with deepgemm.use_full_deepgemm_sms(device=hopper):
            raise RuntimeError("projection failed")
    assert [call.args[0] for call in backend.set_num_sms.call_args_list] == [132, 116, 132, 108]
    assert properties.call_count == 2


@pytest.mark.skipif(
    condition=not torch.cuda.is_available() or not ep.HAS_DEEPGEMM or torch.cuda.get_device_capability()[0] != 9,
    reason="Requires Hopper and DeepGEMM",
)
def test_decode_graph_ignores_poisoned_padding():
    # Use one route per received token so the reference includes both projections,
    # the activation and the weighted reduction that consumes dispatch metadata.
    torch.manual_seed(seed=117)
    alignment = ep.get_mk_alignment_for_contiguous_layout()
    experts, width = 5, 512
    capacity = 2 * alignment * experts
    fp8 = torch.float8_e4m3fn
    x = torch.empty(size=(capacity, width), device="cuda", dtype=fp8)
    scales = torch.empty(size=(width // 128, capacity), device="cuda").T
    weights = torch.empty(size=(capacity,), device="cuda")
    metadata = torch.full(size=(capacity, 3), fill_value=-1, device="cuda", dtype=torch.int32)
    ends = torch.zeros(size=(experts,), device="cuda", dtype=torch.int32)
    received = torch.zeros(size=(1,), device="cuda", dtype=torch.int32)
    w1 = torch.randn(size=(experts, 2 * width, width), device="cuda").to(dtype=fp8)
    w2 = torch.randn(size=(experts, width, width), device="cuda").to(dtype=fp8)
    s1 = torch.rand(size=(experts, 2 * width // 128, width // 128), device="cuda") * 0.02
    s2 = torch.rand(size=(experts, width // 128, width // 128), device="cuda") * 0.02

    def forward() -> torch.Tensor:
        output = ep.decode_masked_group_gemm(
            recv_x=(x, scales),
            expert_token_psum=ends,
            expert_alignment=alignment,
            dtype=torch.bfloat16,
            w1=w1,
            w1_scale=s1,
            w2=w2,
            w2_scale=s2,
            expected_m=4,
        )
        dense, _ = ep_reduce_decode_output(
            expert_output=output, route_weights=weights, recv_src_metadata=metadata, num_valid_recv_tokens=received
        )
        return dense

    stream = torch.cuda.Stream()
    stream.wait_stream(stream=torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream=stream):
        forward()
        with torch.cuda.graph(cuda_graph=graph, stream=stream):
            result = forward()
    torch.cuda.current_stream().wait_stream(stream=stream)
    for counts in ([1, 0, 0, alignment - 1, 3], [0, alignment, alignment + 1, 0, 0], [0] * experts, [7, 0, 1, 0, 2]):
        rows = []
        start = 0
        for expert, count in enumerate(counts):
            stop = start + count
            ends[expert] = stop
            rows.extend(range(start, stop))
            start = (stop + alignment - 1) // alignment * alignment
        received[0] = len(rows)
        metadata[: len(rows), 2] = torch.tensor(data=rows, device="cuda", dtype=torch.int32)
        padding = torch.ones(size=(capacity,), device="cuda", dtype=torch.bool)
        padding[rows] = False
        values = torch.randn(size=x.shape, device="cuda")
        scales.uniform_()
        weights.uniform_()
        for fill in (0.0, float("nan")):
            values[padding] = fill
            x.copy_(other=values)
            scales[padding] = fill
            weights[padding] = fill
            graph.replay()
            actual = result[: len(rows)]
            if fill == 0:
                reference = actual.clone()
                assert torch.isfinite(input=reference).all()
                if rows:
                    assert torch.count_nonzero(input=reference) > 0
            else:
                torch.testing.assert_close(actual=actual, expected=reference, rtol=0, atol=0)
