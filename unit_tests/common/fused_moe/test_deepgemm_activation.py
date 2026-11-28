import pytest
import torch

from lightllm.common.basemodel.triton_kernel.fused_moe import grouped_fused_moe_ep as ep
from lightllm.common.basemodel.triton_kernel.fused_moe import moe_silu_and_mul
from lightllm.common.basemodel.triton_kernel.quantization import fp8act_quant_kernel


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not ep.HAS_DEEPGEMM or torch.cuda.get_device_capability()[0] < 9,
    reason="SM90+, DeepEP and DeepGEMM required",
)


def test_prefill_gather_initializes_and_accumulates_chunks():
    # Include a hidden tail, an unrouted token and a token with routes in both chunks.
    values = torch.arange(4 * 1031, device="cuda", dtype=torch.float32).reshape(4, 1031).to(torch.bfloat16)
    weights = torch.tensor([0.25, 0.5, 0.125, 0.75], device="cuda")
    metadata = torch.tensor([[0, 0, 0, 3], [0, 0, 2, -1], [0, 0, -1, -1]], device="cuda", dtype=torch.int32)
    out = torch.full_like(values[:3], torch.nan)
    ep.ep_gather_chunk(values[:2], 0, weights, metadata, out, initialize=True)
    first = (values[0].float() * weights[0]).bfloat16()
    expected = torch.zeros_like(out)
    expected[0] = first
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    ep.ep_gather_chunk(values[2:], 2, weights, metadata, out)
    expected[0] = first.float() + values[3].float() * weights[3]
    expected[1] = values[2].float() * weights[2]
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("column_major", [False, True])
def test_prefill_padding_from_expert_ends_matches_dense_layout(column_major):
    alignment, hidden = 128, 384
    counts = torch.tensor([0, 127, 128, 129, 1, 0, 1536, 0], device="cuda", dtype=torch.int32)
    padded = (counts + alignment - 1) // alignment * alignment
    starts = padded.cumsum(0, dtype=torch.int32) - padded
    ends = starts + counts
    rows = int(padded.sum().item())
    expected_indices = torch.arange(len(counts), device="cuda", dtype=torch.int32).repeat_interleave(padded.long())
    is_padding = torch.arange(rows, device="cuda") >= ends[expected_indices.long()]
    dense_indices = torch.empty_like(expected_indices)
    compact_indices = torch.empty_like(expected_indices)
    mask = torch.empty_like(expected_indices)
    ep.ep_build_m_indices(counts, dense_indices, mask, alignment)
    ep.ep_build_m_indices(counts, compact_indices, None, alignment)
    assert torch.equal(mask.bool(), is_padding)
    assert torch.equal(dense_indices, expected_indices)
    assert torch.equal(compact_indices, expected_indices)

    def buffers():
        scales = torch.ones((hidden // 128, rows) if column_major else (rows, hidden // 128), device="cuda")
        return (
            torch.ones((rows, hidden), dtype=torch.float8_e4m3fn, device="cuda"),
            scales.T if column_major else scales,
            torch.ones(rows, device="cuda"),
        )

    dense, compact = buffers(), buffers()
    ep.ep_zero_padding(*dense, mask)
    ep.ep_zero_padding(*compact, None, expert_ends=ends, expert_alignment=alignment)
    for a, b in zip(dense, compact):
        if a.dtype == torch.float8_e4m3fn:
            a, b = a.view(torch.uint8), b.view(torch.uint8)
        assert torch.equal(a, b)
        assert torch.count_nonzero(b[is_padding]).item() == 0
        assert torch.all(b[~is_padding] != 0)


def test_b128_prefill_compact_padding_preserves_chunked_gather(monkeypatch):
    if not ep.is_sm90_gpu():
        pytest.skip("Hopper B128 prefill layout")
    dim, alignment = 128, 128
    counts = torch.tensor([0, 255, 257, 129, 768], dtype=torch.int32, device="cuda")
    padded = (counts + alignment - 1) // alignment * alignment
    starts = padded.cumsum(0, dtype=torch.int32) - padded
    ends = starts + counts
    rows = int(padded.sum().item())
    experts = len(counts)
    active = torch.arange(rows, device="cuda") < ends.repeat_interleave(padded.long())
    slots = torch.arange(rows, device="cuda", dtype=torch.int32)[active]
    # Route each dense output to two real rows, possibly from different workspace chunks.
    meta = torch.zeros((len(slots), 4), device="cuda", dtype=torch.int32)
    meta[:, 2], meta[:, 3] = slots, slots.flip(0)
    rng = torch.Generator(device="cuda").manual_seed(915)
    x = torch.randn((rows, dim), device="cuda", generator=rng).to(torch.float8_e4m3fn)
    scales = torch.ones((1, rows), device="cuda").T
    weights = torch.rand(rows, device="cuda", generator=rng)
    w1 = torch.randn((experts, 2 * dim, dim), device="cuda", generator=rng).to(x.dtype)
    w2 = torch.randn((experts, dim, dim), device="cuda", generator=rng).to(x.dtype)
    w1_scale = torch.full((experts, 2, 1), 0.125, device="cuda")
    w2_scale = torch.full((experts, 1, 1), 0.125, device="cuda")
    monkeypatch.setattr(ep, "_get_max_chunk_rows", lambda **kwargs: 2 * alignment)
    outputs = []
    for expert_ends in (None, ends):
        out = ep.chunked_expanded_moe_forward(
            padded.tolist(),
            counts,
            (x.clone(), scales.clone()),
            weights.clone(),
            meta.clone(),
            w1,
            w1_scale,
            w2,
            w2_scale,
            128,
            torch.empty(16 << 20, device="cuda", dtype=torch.uint8),
            torch.bfloat16,
            limit=7.0,
            expert_ends=expert_ends,
        )
        outputs.append(out.clone())
    assert torch.isfinite(outputs[0]).all()
    assert torch.equal(*outputs)


@pytest.mark.parametrize("use_sgl", [False, True])
def test_b128_prefill_fused_activation_matches_quantizer_bytes(monkeypatch, use_sgl):
    if use_sgl and not fp8act_quant_kernel.HAS_SGL_KERNEL:
        pytest.skip("sgl_kernel not installed")
    monkeypatch.setattr(fp8act_quant_kernel, "HAS_SGL_KERNEL", use_sgl)
    monkeypatch.setattr(moe_silu_and_mul, "HAS_SGL_KERNEL", use_sgl)
    torch.manual_seed(191)
    gate_up = torch.randn((128, 4608), dtype=torch.bfloat16, device="cuda") * 4
    gate_up[0].zero_()
    activated = torch.empty((128, 2304), dtype=gate_up.dtype, device="cuda")
    ep.silu_and_mul_fwd(gate_up, activated, limit=10.0)
    expected_q, expected_s = ep.per_token_group_quant_fp8(
        activated, 128, column_major_scales=True, scale_tma_aligned=True, use_ue8m0_scales=False
    )
    q, s = ep.silu_and_mul_quant_fp8(gate_up, 128, torch.float8_e4m3fn, limit=10.0, use_ue8m0_scales=False)
    torch.testing.assert_close(q.view(torch.uint8), expected_q.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(s, expected_s, rtol=0, atol=0)


@pytest.mark.parametrize("is_prefill", [False, True])
@pytest.mark.parametrize("alpha,limit,add_one", [(None, None, True), (1.0, 10.0, False), (1.702, 7.0, True)])
def test_grouped_gemm_activation_matches_reference(monkeypatch, is_prefill, alpha, limit, add_one):
    # Identity projections isolate activation/FP8 behavior from GEMM rounding.
    dim, padded = 128, 128
    x = torch.linspace(-24, 24, 5 * dim, device="cuda").view(5, dim).to(torch.float8_e4m3fn)
    eye = torch.eye(dim, device="cuda", dtype=torch.bfloat16)
    w1 = torch.cat([2 * eye, 3 * eye]).unsqueeze(0).repeat(2, 1, 1).to(torch.float8_e4m3fn)
    w2 = eye.unsqueeze(0).repeat(2, 1, 1).to(torch.float8_e4m3fn)
    w1_scale = torch.ones(2, 2, 1, device="cuda")
    w2_scale = torch.ones(2, 1, 1, device="cuda")
    counts = torch.tensor([3, 2], device="cuda", dtype=torch.int32)
    activation_args = dict(alpha=alpha, limit=limit, clamp_up_add_one=add_one)
    recv = torch.zeros(2, padded, dim, device="cuda", dtype=torch.float8_e4m3fn)
    recv[0, :3] = x[:3]
    recv[1, :2] = x[3:]

    if is_prefill:
        metadata = torch.zeros(5, 3, device="cuda", dtype=torch.int32)
        metadata[:, 2] = torch.tensor([0, 1, 2, padded, padded + 1], device="cuda")
        # Force two chunks so both expert groups execute the requested activation.
        monkeypatch.setattr(ep, "_get_max_chunk_rows", lambda **kwargs: padded)
        actual = ep.chunked_expanded_moe_forward(
            num_recv_tokens_per_expert_list=[padded, padded],
            num_unaligned_recv_tokens_per_expert=counts,
            recv_x=(recv.view(2 * padded, dim), torch.ones(1, 2 * padded, device="cuda").T),
            recv_topk_weights=torch.ones(2 * padded, device="cuda"),
            recv_src_metadata=metadata,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            block_size_k=128,
            workspace=torch.empty(4 * 1024 * 1024, device="cuda", dtype=torch.uint8),
            hidden_dtype=torch.bfloat16,
            **activation_args,
        )
    else:
        output = ep.masked_group_gemm(
            (recv, torch.ones(2, padded, 1, device="cuda")),
            counts,
            torch.bfloat16,
            w1,
            w1_scale,
            w2,
            w2_scale,
            expected_m=3,
            **activation_args,
        )
        actual = torch.cat([output[0, :3], output[1, :2]])

    gate = (x.float() * 2).bfloat16().float()
    up = (x.float() * 3).bfloat16().float()
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit) + int(add_one)
    gate = (gate * torch.sigmoid(gate * (alpha or 1.0))).bfloat16().float()
    activation = (gate * up).bfloat16().float()
    scales = activation.abs().amax(-1, keepdim=True).clamp(min=1e-10) / 448
    expected = ((activation / scales).to(torch.float8_e4m3fn).float() * scales).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.02)


@pytest.mark.parametrize("use_deepgemm", [False, True])
def test_group32_prefill_activation_across_workspace_chunks(use_deepgemm):
    if use_deepgemm and not ep.is_sm100_gpu():
        pytest.skip("native MXFP8 grouped GEMM requires Blackwell")
    dim, alignment = 128, 128
    counts = [3, 0, 2]
    active = [0, 1, 2, alignment, alignment + 1]
    fp8 = torch.float8_e4m3fn
    torch.manual_seed(154)
    x = (torch.randn((len(active), dim), device="cuda") * 5).to(fp8)
    recv = torch.zeros((2 * alignment, dim), dtype=fp8, device="cuda")
    recv.view(torch.uint8)[active] = x.view(torch.uint8)
    eye = torch.eye(dim, device="cuda")
    w1 = torch.cat([eye, 2 * eye]).repeat(len(counts), 1, 1).to(fp8)
    w2 = eye.repeat(len(counts), 1, 1).to(fp8)
    unit_scales = torch.full((len(counts), 2 * dim, dim // 32), 127, dtype=torch.uint8, device="cuda")
    w1_scale, w2_scale = unit_scales, unit_scales[:, :dim].contiguous()
    if use_deepgemm:
        w1_scale, w2_scale = (
            ep.deep_gemm.transform_sf_into_required_layout(
                scale.view(torch.float8_e8m0fnu).float(), scale.shape[1], dim, (1, 1, 32), len(counts), False
            )
            for scale in (w1_scale, w2_scale)
        )
    recv_scale = torch.ones((dim // 32, len(recv)), device="cuda").T
    metadata = torch.zeros((len(active), 3), device="cuda", dtype=torch.int32)
    metadata[:, 2] = torch.tensor(active, device="cuda")
    # The cached gather reservation rounds up to 1024 rows. The remainder fits exactly one 128-row chunk.
    workspace_bytes = 1024 * dim * 2 + alignment * (4 * dim + dim + 4 * (dim // 32))
    workspace = torch.empty(workspace_bytes, device="cuda", dtype=torch.uint8)
    actual = ep.chunked_expanded_moe_forward(
        [alignment, 0, alignment],
        torch.tensor(counts, dtype=torch.int32, device="cuda"),
        (recv, recv_scale),
        torch.ones(len(recv), device="cuda"),
        metadata,
        w1,
        w1_scale,
        w2,
        w2_scale,
        32,
        workspace,
        torch.bfloat16,
        limit=10.0,
    )
    gate_up = torch.cat((x.float(), x.float() * 2), dim=1).bfloat16()
    activation = torch.empty_like(gate_up[:, :dim], memory_format=torch.contiguous_format)
    ep.silu_and_mul_fwd(gate_up, activation, limit=10.0)
    q, s = ep.per_token_group_quant_fp8(activation, 32, use_ue8m0_scales=True)
    expected = (q.float() * s.repeat_interleave(32, 1)).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert metadata[:, 2].tolist() == list(range(len(active)))

    if use_deepgemm:
        expert_ends = torch.tensor([3, alignment, alignment + 2], device="cuda", dtype=torch.int32)
        decode = ep.masked_group_gemm(
            (recv, recv_scale),
            expert_ends,
            torch.bfloat16,
            w1,
            w1_scale,
            w2,
            w2_scale,
            expected_m=3,
            block_size_k=32,
            limit=10.0,
        )
        # Decode uses the existing masked activation, which quantizes the
        # product directly instead of rounding it through a BF16 buffer.
        dq, ds = torch.empty_like(q), torch.empty_like(s)
        ep.silu_and_mul_masked_post_quant_fwd(
            gate_up,
            dq,
            ds,
            32,
            torch.tensor([len(active)], device="cuda", dtype=torch.int32),
            limit=10.0,
            expert_alignment=alignment,
            use_ue8m0_scales=True,
        )
        expected_decode = (dq.float() * ds.repeat_interleave(32, 1)).bfloat16()
        torch.testing.assert_close(decode[active], expected_decode, atol=0, rtol=0)
