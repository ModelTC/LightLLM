from lightllm.common.basemodel.infer_struct import InferStateInfo
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention.backend.backends.kda import KDAAttConfig, KDAAttInputs
from lightllm.common.attention.backend.backends.kda.native.triton_prefill import KDAPrefillBackend
from lightllm.common.attention.backend.backends.kda.native.triton_prefill import KDAPrefillMetadata
from lightllm.common.attention.backend.backends.kda.replay.triton_prefill import ReplayKDAPrefillBackend
from unit_tests.models.glm5_next.kda_test_utils import kda_params
from lightllm.common.attention.backend.kernels.gdn.causal_conv1d import causal_conv1d_fn
from lightllm.common.attention.backend.kernels.kda.causal_conv1d_qkv import (
    causal_conv1d_qkv,
)
from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.kda import (
    chunk_kda_with_fused_gate,
)
from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.l2norm import (
    l2norm_fwd,
    USE_DEFAULT_FLA_NORM,
)
from unit_tests.common.attention.build_info import build_info


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0) or USE_DEFAULT_FLA_NORM,
    reason="requires Hopper and the LightLLM L2 norm",
)


def reference(x, weight, states, starts, slots, warm, heads, use_qk_l2norm=True):
    mixed = causal_conv1d_fn(
        x.clone().T,
        weight,
        query_start_loc=starts,
        # Native convolution clears history for empty segments with a valid
        # slot. An empty segment must leave the slot untouched.
        cache_indices=slots.masked_fill(starts[:-1] == starts[1:], -1),
        has_initial_state=warm,
        conv_states=states,
    ).T
    q, k, v = [part.view(1, x.shape[0], heads, 128) for part in mixed.chunk(3, dim=-1)]
    if not use_qk_l2norm:
        return q.contiguous(), k.contiguous(), v.contiguous()
    return l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()), v.contiguous()


@pytest.mark.parametrize("heads", [1, 2, 8, 64])
@pytest.mark.parametrize("state_width", [3, 4, 7])
@pytest.mark.parametrize("lengths", [(2049, 2, 1024), (257, 1, 1), (1, 2, 3), (0, 1, 0, 2), (1,)])
@pytest.mark.parametrize("use_qk_l2norm", [False, True])
def test_conv_norm_preserves_outputs_and_history(heads, state_width, lengths, use_qk_l2norm):
    torch.manual_seed(42)
    channels = heads * 128 * 3
    opts = dict(device="cuda", dtype=torch.bfloat16)
    projection = torch.randn(sum(lengths), channels + heads + 256, **opts)
    original_projection = projection.clone()
    x = projection[:, :channels]
    weight = torch.randn(channels, 4, **opts) * 0.125
    states = torch.randn(5, channels, state_width, **opts)
    expected_states = states.clone()
    starts = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    slots = torch.tensor([1, 2, -1, 3][: len(lengths)], device="cuda", dtype=torch.int32)
    cache_seqlens = torch.tensor([0, 7, 0, 1][: len(lengths)], device="cuda", dtype=torch.int32)
    expected = reference(
        x,
        weight,
        expected_states[..., :3],
        starts,
        slots,
        cache_seqlens > 0,
        heads,
        use_qk_l2norm,
    )
    actual = causal_conv1d_qkv(
        x,
        weight,
        states[..., :3],
        starts,
        slots,
        cache_seqlens,
        max(lengths),
        use_qk_l2norm,
    )
    for a, b in zip(actual, expected):
        assert a.is_contiguous()
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    assert len({a.untyped_storage().data_ptr() for a in actual}) == 3
    assert torch.equal(states, expected_states)
    assert torch.equal(projection, original_projection)


@pytest.mark.parametrize("lengths", [(3, 2, 4), (7, 1, 1)])
def test_conv_norm_cuda_graph_changing_boundaries(lengths):
    torch.manual_seed(42)
    heads, channels = 2, 3 * 2 * 128
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(9, channels + 258, **opts)[:, :channels]
    weight = torch.randn(channels, 4, **opts) * 0.125
    initial = torch.randn(5, channels, 4, **opts)
    states = initial.clone()
    initial_boundaries = [0, lengths[0], lengths[0] + lengths[1], sum(lengths)]
    starts = torch.tensor(initial_boundaries, device="cuda", dtype=torch.int32)
    slots = torch.tensor([1, 2, -1], device="cuda", dtype=torch.int32)
    cache_seqlens = torch.tensor([4, 0, 0], device="cuda", dtype=torch.int32)
    causal_conv1d_qkv(x, weight, states[..., :3], starts, slots, cache_seqlens, max(lengths))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = causal_conv1d_qkv(x, weight, states[..., :3], starts, slots, cache_seqlens, max(lengths))
    for boundaries, cached in (
        (initial_boundaries, [4, 0, 0]),
        ([0, 4, 8, 9], [0, 7, 0]),
    ):
        starts.copy_(torch.tensor(boundaries, device="cuda", dtype=torch.int32))
        cache_seqlens.copy_(torch.tensor(cached, device="cuda", dtype=torch.int32))
        states.copy_(initial)
        expected_states = initial.clone()
        expected = reference(x, weight, expected_states[..., :3], starts, slots, cache_seqlens > 0, heads)
        graph.replay()
        for a, b in zip(actual, expected):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        assert torch.equal(states, expected_states)


def test_conv_qkv_token_stride_above_int32_range():
    if torch.cuda.mem_get_info()[0] < 6 * 1024 ** 3:
        pytest.skip("Large-stride regression requires 6 GiB of available GPU memory")
    heads, channels = 1, 3 * 128
    projection = torch.empty_strided(size=(3, channels), stride=(2 ** 30, 1), device="cuda", dtype=torch.bfloat16)
    projection[0].fill_(1)
    projection[1].fill_(1)
    projection[2].fill_(2)
    weights = torch.zeros(size=(channels, 4), device="cuda", dtype=torch.bfloat16)
    weights[:, -1] = 1
    states = torch.zeros(size=(1, channels, 3), device="cuda", dtype=torch.bfloat16)
    starts = torch.tensor(data=[0, 2, 3], device="cuda", dtype=torch.int32)
    slots = torch.tensor(data=[-1, 0], device="cuda", dtype=torch.int32)
    cached = torch.zeros(size=(2,), device="cuda", dtype=torch.int32)
    actual = causal_conv1d_qkv(
        x=projection,
        weight=weights,
        conv_states=states,
        query_start_loc=starts,
        cache_indices=slots,
        cache_seqlens=cached,
        max_q_seq_len=2,
        use_qk_l2norm=False,
    )
    expected = torch.nn.functional.silu(torch.tensor(2.0)).to(torch.bfloat16).item()
    for output in actual:
        torch.testing.assert_close(
            actual=output[0, 0],
            expected=torch.ones(size=(heads, 128), device="cuda", dtype=torch.bfloat16),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            actual=output[0, 2],
            expected=torch.full(size=(heads, 128), fill_value=expected, device="cuda", dtype=torch.bfloat16),
            atol=0,
            rtol=0,
        )
    torch.testing.assert_close(
        actual=states[0, :, -1],
        expected=torch.full(size=(channels,), fill_value=2, device="cuda", dtype=torch.bfloat16),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize(
    "stride", [(2 ** 30, 3, 1), (3, 2 ** 23, 1), (1152, 3, 2 ** 30)], ids=["slot", "channel", "history"]
)
def test_conv_qkv_state_offsets_above_int32_range(stride: tuple[int, int, int]):
    if torch.cuda.mem_get_info()[0] < 8 * 1024 ** 3:
        pytest.skip("Large-stride state regression requires 8 GiB of available GPU memory")
    channels = 3 * 128
    x = torch.randn(size=(1, channels), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(size=(channels, 4), device="cuda", dtype=torch.bfloat16)
    compact = torch.randn(size=(3, channels, 3), device="cuda", dtype=torch.bfloat16)
    states = torch.empty_strided(size=compact.shape, stride=stride, device="cuda", dtype=torch.bfloat16)
    states.copy_(compact)
    starts, slots, cached = [
        torch.tensor(data=values, device="cuda", dtype=torch.int32) for values in ([0, 1], [2], [7])
    ]
    expected = causal_conv1d_qkv(
        x=x,
        weight=weights,
        conv_states=compact,
        query_start_loc=starts,
        cache_indices=slots,
        cache_seqlens=cached,
        max_q_seq_len=1,
    )
    actual = causal_conv1d_qkv(
        x=x,
        weight=weights,
        conv_states=states,
        query_start_loc=starts,
        cache_indices=slots,
        cache_seqlens=cached,
        max_q_seq_len=1,
    )
    for output, reference_output in zip(actual, expected):
        torch.testing.assert_close(actual=output, expected=reference_output, atol=0, rtol=0)
    torch.testing.assert_close(actual=states.contiguous(), expected=compact, atol=0, rtol=0)


@pytest.mark.parametrize("heads", [2, 8])
@pytest.mark.parametrize("state_width", [3, 7])
def test_conv_norm_chained_prefills(heads, state_width):
    torch.manual_seed(42)
    channels = 3 * heads * 128
    opts = dict(device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, **opts) * 0.125
    states = torch.randn(5, channels, state_width, **opts)
    expected_states = states.clone()
    slots = torch.tensor([1, 2, -1, 3], device="cuda", dtype=torch.int32)
    cached = torch.tensor([0, 7, 0, 1], device="cuda", dtype=torch.int32)
    for lengths in [(1, 2, 0, 3), (0, 1, 2, 0), (7, 0, 1, 2), (2, 1, 0, 1)]:
        x = torch.randn(sum(lengths), channels + heads + 256, **opts)[:, :channels]
        starts = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
        expected = reference(x, weight, expected_states[..., :3], starts, slots, cached > 0, heads)
        actual = causal_conv1d_qkv(x, weight, states[..., :3], starts, slots, cached, max(lengths))
        for a, b in zip(actual, expected):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        assert torch.equal(states, expected_states)
        cached += torch.tensor(lengths, device="cuda", dtype=torch.int32)


@pytest.mark.parametrize("lengths", [(129, 2), (129, 1, 1), (1,)])
def test_backend_fused_conv_output_and_state(lengths):
    torch.manual_seed(42)
    heads, channels, tokens = 2, 3 * 2 * 128, sum(lengths)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    projection = torch.randn(tokens, channels + heads + 256, **opts)
    weight = torch.randn(channels, 4, **opts) * 0.125
    conv_states = torch.randn(4, channels, 4, **opts)
    ssm_states = torch.randn(4, heads, 128, 128, device="cuda") * 0.01
    b1_cu_q_seq_len = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    b_ready_cache_len = torch.arange(len(lengths), device="cuda", dtype=torch.int32) % 2 * 7
    slots = torch.arange(1, len(lengths) + 1, device="cuda", dtype=torch.int32)
    att_metadata = KDAPrefillMetadata(
        b_conv_buffer_idx=slots,
        b_ssm_buffer_idx=slots,
        b1_cu_q_seq_len=b1_cu_q_seq_len,
        b_ready_cache_len=b_ready_cache_len,
        max_q_seq_len=max(lengths),
    )
    layer_weight = SimpleNamespace(
        get_merged_kda_conv_weight=lambda: weight,
        linear_A_log=SimpleNamespace(weight=torch.zeros(heads, device="cuda")),
        linear_dt_bias=SimpleNamespace(weight=torch.zeros(heads * 128, device="cuda")),
    )
    params = kda_params(
        conv_states,
        ssm_states,
        layer_weight,
        projection[:, :channels],
        torch.randn(tokens, heads * 128, **opts) * 0.1,
        torch.randn(tokens, heads, **opts),
    )
    backend = KDAPrefillBackend(
        role="main",
        att_config=KDAAttConfig(heads, 128, 4, -5.0, torch.bfloat16),
        build_info=build_info(),
        microbatch_index=0,
    )
    expected_conv, expected_ssm = conv_states.clone(), ssm_states.clone()
    q, k, v = reference(
        projection[:, :channels],
        weight,
        expected_conv[..., :3],
        b1_cu_q_seq_len,
        slots,
        b_ready_cache_len > 0,
        heads,
    )
    expected, final_state = chunk_kda_with_fused_gate(
        q=q,
        k=k,
        v=v,
        raw_g=params["raw_gate"].view(1, tokens, heads, 128),
        beta=params["raw_beta"].float().sigmoid().view(1, tokens, heads),
        A_log=layer_weight.linear_A_log.weight,
        g_bias=layer_weight.linear_dt_bias.weight,
        initial_state=ssm_states[slots].contiguous(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=b1_cu_q_seq_len,
        safe_gate=True,
        lower_bound=-5.0,
    )
    expected_ssm[slots] = final_state.to(ssm_states.dtype)
    out = torch.empty(tokens, heads, 128, **opts)
    actual = backend.forward(
        InferStateInfo(),
        att_metadata,
        KDAAttInputs(**{k: v for k, v in params.items() if k != "state"}),
        out=out,
    )
    assert torch.equal(actual.view(torch.uint8), expected.view(actual.shape).view(torch.uint8))
    assert torch.equal(conv_states, expected_conv)
    assert torch.equal(ssm_states, expected_ssm)


@pytest.mark.parametrize("use_norm", [False, True])
def test_empty_cached_request_keeps_its_convolution_history(use_norm: bool):
    torch.manual_seed(846)
    channels = 3 * 128
    kernel = torch.randn(size=(channels, 4), device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(size=(4, channels, 5), device="cuda", dtype=torch.bfloat16)
    expected = cache.clone()
    slots = torch.tensor(data=[2, 1], device="cuda", dtype=torch.int32)
    cached = torch.tensor(data=[5, 7], device="cuda", dtype=torch.int32)
    for first, second in [(1, 0), (0, 2), (4, 1)]:
        x = torch.randn(size=(first + second, channels), device="cuda", dtype=torch.bfloat16)
        bounds = torch.tensor(data=[0, first, first + second], device="cuda", dtype=torch.int32)
        causal_conv1d_qkv(
            x=x,
            weight=kernel,
            conv_states=cache[..., :3],
            query_start_loc=bounds,
            cache_indices=slots,
            cache_seqlens=cached,
            max_q_seq_len=max(first, second),
            use_qk_l2norm=use_norm,
        )
        for slot, new_rows in zip((2, 1), x.split([first, second])):
            history = torch.cat((expected[slot, :, :3], new_rows.T), dim=1)
            expected[slot, :, :3] = history[:, -3:]
        torch.testing.assert_close(actual=cache, expected=expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "backend_type,lengths",
    [
        (KDAPrefillBackend, (8, 0)),
        (KDAPrefillBackend, (0, 5)),
        (KDAPrefillBackend, (129, 2)),
        (KDAPrefillBackend, (129, 1, 1)),
        (KDAPrefillBackend, (1,)),
        (ReplayKDAPrefillBackend, (129, 2)),
        (ReplayKDAPrefillBackend, (129, 1, 1)),
        (ReplayKDAPrefillBackend, (1,)),
    ],
)
@pytest.mark.parametrize("preallocate", [False, True])
def test_cached_prefill_matches_nonempty_requests(lengths: tuple[int, ...], backend_type: type, preallocate: bool):
    """Packing an empty request must preserve all slots and outputs of the active requests."""
    torch.manual_seed(42)
    heads, dim, tokens = 2, 128, sum(lengths)
    channels = 3 * heads * dim
    backend = backend_type(
        role="main",
        att_config=KDAAttConfig(
            num_heads=heads, head_dim=dim, conv_kernel_size=4, gate_lower_bound=-5.0, dtype=torch.bfloat16
        ),
        build_info=build_info(),
        microbatch_index=0,
    )
    conv = torch.randn(size=(4, channels, 4), device="cuda", dtype=torch.bfloat16)
    ssm = torch.randn(size=(4, heads, dim, dim), device="cuda") * 0.01
    inputs = KDAAttInputs(
        mixed_qkv=torch.randn(size=(tokens, channels + heads + 256), device="cuda", dtype=torch.bfloat16)[:, :channels],
        raw_gate=torch.randn(size=(tokens, heads * dim), device="cuda", dtype=torch.bfloat16) * 0.1,
        raw_beta=torch.randn(size=(tokens, heads), device="cuda", dtype=torch.bfloat16),
        conv_weight=torch.randn(size=(channels, 4), device="cuda", dtype=torch.bfloat16) * 0.125,
        A_log=torch.zeros(heads, device="cuda"),
        dt_bias=torch.zeros(heads * dim, device="cuda"),
        conv_states=conv.clone(),
        ssm_states=ssm.clone(),
    )
    infer = InferStateInfo()
    infer.b_req_idx = torch.arange(start=1, end=len(lengths) + 1, device="cuda", dtype=torch.int32)
    infer.b1_cu_q_seq_len = torch.tensor(data=[0, *lengths], device="cuda", dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    infer.b_ready_cache_len = torch.full_like(infer.b_req_idx, 7)
    infer.max_q_seq_len = max(lengths)
    q, k, v = reference(
        x=inputs.mixed_qkv,
        weight=inputs.conv_weight,
        states=conv[..., :3],
        starts=infer.b1_cu_q_seq_len,
        slots=infer.b_req_idx,
        warm=infer.b_ready_cache_len > 0,
        heads=heads,
        use_qk_l2norm=False,
    )
    expected, final = chunk_kda_with_fused_gate(
        q=q,
        k=k,
        v=v,
        raw_g=inputs.raw_gate.view(1, tokens, heads, dim),
        beta=inputs.raw_beta.float().sigmoid().view(1, tokens, heads),
        A_log=inputs.A_log,
        g_bias=inputs.dt_bias,
        initial_state=ssm[infer.b_req_idx],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=infer.b1_cu_q_seq_len,
        safe_gate=True,
        lower_bound=-5.0,
    )
    ssm[infer.b_req_idx] = final
    out = torch.empty(size=(tokens, heads, dim), device="cuda", dtype=torch.bfloat16) if preallocate else None
    actual = backend.forward(
        infer_state=infer, att_metadata=backend.create_att_metadata(infer_state=infer), att_inputs=inputs, out=out
    )
    if preallocate:
        assert actual is out
    assert torch.equal(actual.view(torch.uint8), expected.squeeze(0).view(torch.uint8))
    torch.testing.assert_close(actual=inputs.conv_states, expected=conv, atol=0, rtol=0)
    torch.testing.assert_close(actual=inputs.ssm_states, expected=ssm, atol=0, rtol=0)
