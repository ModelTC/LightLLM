"""NVFP4 MLA storage, independent quantization/attention references and transfers."""

from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import triton

from easydict import EasyDict
from lightllm.common.attention.state.full_att import (
    NVFP4MLAConfig,
    NVFP4MLAState,
    create_mla_state,
)
from lightllm.common.attention.state.types import StateTransferLayout
from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4_mla import quantize_nvfp4_mla
from lightllm.common.attention.backend.kernels.mla.nvfp4 import nvfp4_mla_attention, plan_nvfp4_mla
from unit_tests.common.att_resources.test_nvfp4 import encode_reference, decode_reference, requires_nvfp4_cuda


@pytest.mark.parametrize(argnames="kv_type", argvalues=["None", "nvfp4kv"])
@pytest.mark.parametrize(argnames="layer_kind", argvalues=["dense", "glm_lite", "sparse"])
def test_dense_prefill_binding_preserves_projection_and_sparse_overrides(
    monkeypatch: pytest.MonkeyPatch, kv_type: str, layer_kind: str
):
    from lightllm.models.deepseek2.layer_infer import transformer_layer_infer as dense_module
    from lightllm.models.deepseek3_2.layer_infer.transformer_layer_infer import Deepseek3_2TransformerLayerInfer
    from lightllm.models.glm4_moe_lite.layer_infer.transformer_layer_infer import Glm4MoeLiteTransformerLayerInfer

    dense_cls = dense_module.Deepseek2TransformerLayerInfer
    layer_cls = {
        "dense": dense_cls,
        "glm_lite": Glm4MoeLiteTransformerLayerInfer,
        "sparse": Deepseek3_2TransformerLayerInfer,
    }[layer_kind]
    monkeypatch.setattr(target=dense_module.LlamaTransformerLayerInfer, name="_bind_func", value=lambda self: None)
    monkeypatch.setattr(target=dense_cls, name="_bind_ffn", value=lambda self: None)
    monkeypatch.setattr(
        target=dense_module, name="get_env_start_args", value=lambda: SimpleNamespace(llm_kv_type=kv_type)
    )
    layer = object.__new__(layer_cls)
    layer._bind_func()
    if layer_kind == "sparse":
        assert layer._context_attention_kernel.__func__ is Deepseek3_2TransformerLayerInfer._context_attention_kernel
        return

    torch.manual_seed(seed=192)
    layer.qk_nope_head_dim, layer.qk_rope_head_dim = 32, 16
    layer.layer_num_, layer.softmax_scale = 3, 0.125
    layer.kv_lora_rank, layer.tp_q_head_num_, layer.v_head_dim = 64, 2, 32
    config = layer.attention_config(
        model=SimpleNamespace(data_type=torch.bfloat16, args=SimpleNamespace(llm_kv_type=kv_type))
    )
    if kv_type == "nvfp4kv":
        assert isinstance(config.prefill, dense_module.NVFP4MLAAttConfig)
        assert config.decode is config.prefill
    else:
        assert isinstance(config.prefill, dense_module.MLAPrefillAttConfig)
        assert type(config.decode) is dense_module.MLADecodeAttConfig
    q = torch.randn(4, 2, 48)
    projection = torch.randn(2, 32, 64)
    kv = torch.randn(4, 1, 80)
    packed = torch.zeros(16, 1, 68, dtype=torch.uint8)
    decompressed = (torch.randn(4, 2, 32), torch.randn(4, 1, 16), torch.randn(4, 2, 32))
    monkeypatch.setattr(target=layer, name="_decompress_kv", value=lambda **kwargs: decompressed)
    captured = {}
    result = torch.randn(4, 2, 64 if kv_type == "nvfp4kv" else 32)

    def forward(
        infer_state: SimpleNamespace, att_metadata: object, att_inputs: object, out: torch.Tensor, alloc_func: Callable
    ):
        captured["inputs"] = att_inputs
        out.copy_(result)
        return out

    state = SimpleNamespace(get_layer_view=lambda logical_layer_id: packed)
    backend = SimpleNamespace(att_config="prefill", forward=forward)
    infer = SimpleNamespace(
        att_state_manager=SimpleNamespace(get_state=lambda **kwargs: state),
        attention_backend_manager=SimpleNamespace(get_backend=lambda *args, **kwargs: backend),
        att_state_role="main",
        microbatch_index=0,
        att_metadata={"prefill": None},
    )
    layer.alloc_tensor = lambda shape, dtype, device: torch.empty(size=shape, dtype=dtype, device=device)
    weights = SimpleNamespace(
        k_b_proj_=SimpleNamespace(bmm=lambda input_tensor: torch.bmm(input=input_tensor, mat2=projection))
    )
    actual_att = layer._context_attention_kernel(q=q, kv=kv, infer_state=infer, layer_weight=weights)
    torch.testing.assert_close(actual=actual_att, expected=result)
    inputs = captured["inputs"]
    if kv_type == "nvfp4kv":
        torch.testing.assert_close(actual=inputs.q_nope, expected=torch.einsum("thd,hdk->thk", q[..., :32], projection))
        torch.testing.assert_close(actual=inputs.q_rope, expected=q[..., 32:])
        assert inputs.kv_cache is packed and inputs.current_kv is kv
        v_weight = torch.randn(2, 64, 32)
        o_weight = torch.randn(64, 16)
        weights.v_b_proj_ = SimpleNamespace(bmm=lambda t: torch.bmm(input=t, mat2=v_weight))
        weights.o_weight_ = SimpleNamespace(mm=lambda t: t @ o_weight)
        layer._tpsp_reduce = lambda input, infer_state: input
        actual = layer._get_o(input=result, infer_state=infer, layer_weight=weights)
        expected = torch.einsum("thd,hdk->thk", result, v_weight).reshape(4, 64) @ o_weight
        torch.testing.assert_close(actual=actual, expected=expected)
    else:
        assert inputs.q is q and inputs.v is decompressed[2]
        assert inputs.k_nope is decompressed[0] and inputs.k_rope is decompressed[1]


def make_state(device: str | torch.device = "meta", rank: int = 0, rope: int = 64, dtype: torch.dtype = torch.bfloat16):
    state = NVFP4MLAState(
        layout_config=NVFP4MLAConfig(
            logical_layer_groups=((3, 7), (11,)),
            latent_dim=512 + rope,
            latent_dtype=dtype,
            rope_dim=rope,
            tp_rank=rank,
            tp_world_size=2,
        ),
        page_size=4,
        device=device,
    )
    state.allocate_storage(token_capacity=24)
    return state


def dequantize(packed: torch.Tensor, dim: int = 512, dtype: torch.dtype = torch.bfloat16):
    values = decode_reference(packed=packed[..., : dim // 2])
    scales = packed[..., dim // 2 : dim // 2 + dim // 16].contiguous().view(torch.float8_e4m3fn).float()
    return (values * scales.repeat_interleave(16, -1)).to(dtype)


@pytest.mark.parametrize(argnames="dtype,tag", argvalues=[(torch.float16, "fp16"), (torch.bfloat16, "bf16")])
def test_plain_mla_storage_includes_rope_precision(dtype: torch.dtype, tag: str, pd_args: EasyDict):
    cfg = NVFP4MLAConfig(logical_layer_groups=((0,),), latent_dim=576, rope_dim=64, latent_dtype=dtype)
    state = create_mla_state(config=cfg, device="meta")
    state.allocate_storage(token_capacity=12)
    assert type(state) is NVFP4MLAState and state.config.latent_dtype == dtype
    assert state.get_state_type() == f"mla_nvfp4_block16_rope_{tag}"
    assert state.get_layer_view(logical_layer_id=0).shape == (13, 1, 416) and state.get_token_bytes() == 416
    for rank in (0, 1):
        other = make_state(rank=rank, dtype=dtype)
        (region,) = other.get_pd_transfer_regions()
        assert region.shape == (2, 8, 1, 416) and region.write_enabled == (rank == 0)
    with pytest.raises(AssertionError):
        make_state(rope=0, dtype=dtype)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9),
    reason="NVFP4 CUDA kernels require SM89 or newer",
)
@pytest.mark.parametrize(argnames="dtype", argvalues=[torch.bfloat16, torch.float16])
@pytest.mark.parametrize(argnames="rope", argvalues=[0, 64])
def test_quantizer_strides_scales_and_rope_preservation(dtype: torch.dtype, rope: int):
    torch.manual_seed(seed=53)
    state = make_state(device="cuda", rope=64, dtype=dtype)
    state.storage.fill_(173)
    source = torch.randn(13, 1, (512 + rope) * 2, device="cuda", dtype=dtype)[..., ::2]
    source[0].zero_()
    source[1].mul_(1e-5)
    source[2].mul_(2048)
    indices = torch.randperm(28, device="cuda")[::2][:13]
    out = state.get_layer_view(logical_layer_id=3)[..., : 288 + 2 * rope]
    quantize_nvfp4_mla(kv=source, token_indices=indices, out=out, rope_dim=rope)
    groups = source[..., :512].float().reshape(13, 1, 32, 16)
    amax = groups.abs().amax(-1)
    scales = (amax * (1 / 6)).clamp(max=448).to(torch.float8_e4m3fn)
    inverse = torch.where(amax > 0, scales.float().reciprocal().clamp(max=torch.finfo(torch.float32).max), 0)
    codes = encode_reference(values=(groups * inverse[..., None]).clamp(-6, 6).flatten(-2))
    assert torch.equal(out[indices, :, :256], codes)
    assert torch.equal(out[indices, :, 256:288], scales.view(torch.uint8))
    if rope:
        assert torch.equal(out[..., 288:].view(dtype)[indices], source[..., 512:])
    untouched = torch.ones(28, dtype=torch.bool, device="cuda")
    untouched[indices] = False
    assert out[untouched].eq(173).all() and state.storage[1].eq(173).all()


def reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    qr: torch.Tensor | None = None,
    kr: torch.Tensor | None = None,
):
    output = torch.zeros_like(q)
    for row in range(len(q)):
        ids = indices[row][(indices[row] >= 0) & (indices[row] < kv.shape[0])].long()
        if not ids.numel():
            continue
        values = kv[ids, 0].float()
        score = q[row].float() @ values.T
        if qr is not None:
            score += qr[row].float() @ kr[ids, 0].float().T
        output[row] = (score * scale).softmax(-1) @ values
    return output


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9),
    reason="NVFP4 CUDA kernels require SM89 or newer",
)
@pytest.mark.parametrize(argnames="transfer", argvalues=["cpu", "pd"])
@pytest.mark.parametrize(argnames="rank", argvalues=[0, 1])
@pytest.mark.parametrize(argnames="reorder", argvalues=[False, True])
def test_payload_roundtrip_includes_scales_and_rope(transfer: str, rank: int, reorder: bool, pd_args: EasyDict):
    source, target = make_state(device="cuda"), make_state(device="cuda", rank=rank)
    source.storage.random_(0, 256)
    target.storage.fill_(173)
    regions = source.get_cpu_transfer_regions() if transfer == "cpu" else source.get_pd_transfer_regions()
    if reorder:
        regions = tuple(
            replace(r, axes=("token", "layer", "head", "dim"), shape=(r.shape[1], r.shape[0], *r.shape[2:]))
            for r in regions
        )
    layout = StateTransferLayout(
        state_name=source.state_name, tokens_per_page=8, byte_start=0, byte_end=regions[0].byte_end, regions=regions
    )
    pages = torch.full(
        (3, layout.byte_end + 32),
        99,
        dtype=torch.uint8,
        device="cpu" if transfer == "cpu" else "cuda",
        pin_memory=transfer == "cpu",
    )
    page_view = pages[:, 16:-16]
    src = torch.tensor([11, 0, 4, 3, 13, 6, 5], device="cuda", dtype=torch.int32)
    dst = torch.tensor([15, 2, 3, 7, 12, 9, 1], device="cuda", dtype=torch.int64)
    if transfer == "cpu":
        source.write_to_cpu(token_indices=src, cpu_page_buffers=page_view, cpu_page_indices=[1], layout=layout)
        target.read_from_cpu(cpu_page_buffers=page_view, cpu_page_indices=[1], token_indices=dst, layout=layout)
    else:
        source.write_to_pd_page(token_indices=src, pd_page_buffers=page_view, pd_page_index=1, layout=layout)
        target.read_from_pd_page(pd_page_buffers=page_view, token_indices=dst, pd_page_index=1, layout=layout)
    torch.cuda.synchronize()
    assert torch.equal(source.storage[:, src], target.storage[:, dst])
    assert pages[:, :16].eq(99).all() and pages[:, -16:].eq(99).all()
    assert pages[0].eq(99).all() and pages[2].eq(99).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9),
    reason="NVFP4 CUDA kernels require SM89 or newer",
)
def test_token_and_dp_copies_preserve_entire_physical_row():
    source, target = make_state(device="cuda"), make_state(device="cuda")
    source.storage.random_(0, 256)
    target.storage.fill_(173)
    src = torch.tensor([0, 4, 7], device="cuda")
    dst = torch.tensor([11, 16, 19], device="cuda")
    expected = source.storage[:, src].clone()
    source.copy_full_att_tokens(src_indices=src, dst_indices=dst)
    assert torch.equal(source.storage[:, dst], expected)
    target.copy_tokens_from_dp(src_token_indices=src, dst_token_indices=dst, remote_dp_full_att_state=source)
    assert torch.equal(target.storage[:, dst], expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9),
    reason="NVFP4 CUDA kernels require SM89 or newer",
)
def test_state_rejects_mismatched_rope_dtype_and_skips_ready_cpu_page(pd_args: EasyDict):
    state = make_state(device="cuda", rope=64)
    ids = torch.arange(9, device="cuda", dtype=torch.int32)
    values = torch.randn(9, 1, 576, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="computation dtype"):
        state.write_full_att_kv(logical_layer_id=3, token_indices=ids, kv=values.half())
    state.write_full_att_kv(logical_layer_id=3, token_indices=ids, kv=values)
    assert torch.equal(state.get_layer_view(logical_layer_id=3)[..., 288:].view(torch.bfloat16)[ids], values[..., 512:])
    state.storage.fill_(7)
    regions = state.get_cpu_transfer_regions()
    layout = StateTransferLayout(
        state_name=state.state_name, tokens_per_page=8, byte_start=0, byte_end=regions[0].byte_end, regions=regions
    )
    pages = torch.full((3, layout.byte_end), 99, dtype=torch.uint8, pin_memory=True)
    state.write_to_cpu(
        token_indices=ids,
        cpu_page_buffers=pages,
        cpu_page_indices=[2, 0],
        layout=layout,
        cpu_page_ready_flags=[False, True],
    )
    torch.cuda.synchronize()
    assert pages[0].eq(99).all() and pages[1].eq(99).all() and pages[2].eq(7).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9),
    reason="NVFP4 CUDA kernels require SM89 or newer",
)
@pytest.mark.parametrize(argnames="dtype", argvalues=[torch.float16, torch.bfloat16])
def test_dense_mla_paged_causal_metadata_and_graph(dtype: torch.dtype):
    from lightllm.common.attention.backend.kernels.mla.nvfp4 import prepare_prefill_queries

    torch.manual_seed(seed=71)
    rows, heads, dim, rope = 7, 8, 512, 64
    source = torch.randn(128, 1, dim + rope, device="cuda", dtype=dtype)
    packed = torch.zeros(128, 1, 416, device="cuda", dtype=torch.uint8)
    quantize_nvfp4_mla(kv=source, token_indices=torch.arange(128, device="cuda"), out=packed, rope_dim=rope)
    table = torch.randperm(128, device="cuda").reshape(4, 32).int()
    req = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    cuq = torch.tensor([0, 3, 7], device="cuda", dtype=torch.int32)
    seq = torch.tensor([19, 25], device="cuda", dtype=torch.int32)
    query_req, lengths, history, starts = prepare_prefill_queries(
        req_indices=req, cu_q=cuq, seq_lens=seq, num_queries=rows, max_q_len=4, causal=True
    )
    assert history.tolist() == [16] * 3 + [21] * 4 and starts.tolist() == [0] * 3 + [3] * 4
    assert query_req.tolist() == [3, 3, 3, 1, 1, 1, 1]
    assert lengths.tolist() == [17, 18, 19, 22, 23, 24, 25]
    q = torch.randn(rows, heads, dim, device="cuda", dtype=dtype)
    qr = torch.randn(rows, heads, rope, device="cuda", dtype=dtype)

    allocations = []

    def allocate(shape: tuple[int, ...] | torch.Size, dtype: torch.dtype, device: str | torch.device):
        allocations.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device=device)

    def run():
        return nvfp4_mla_attention(
            q=q,
            packed_kv=packed,
            indices=table,
            softmax_scale=0.0625,
            q_rope=qr,
            out=torch.empty(q.shape, dtype=q.dtype, device=q.device),
            query_req=query_req,
            lengths=lengths,
            plan=plan_nvfp4_mla(rows=q.shape[0], heads=q.shape[1], max_seq_len=25),
            alloc_func=allocate,
        )

    def check(out: torch.Tensor):
        indices = table[query_req.long()].clone()
        indices.masked_fill_(torch.arange(32, device="cuda")[None, :] >= lengths[:, None], -1)
        decoded = dequantize(packed=packed, dtype=dtype)
        expected = reference(q=q, kv=decoded, indices=indices, scale=0.0625, qr=qr, kr=source[..., 512:])
        torch.testing.assert_close(actual=out, expected=expected, atol=0.016, rtol=0.02)

    check(out=run())
    assert not allocations
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    lengths.sub_(2)
    table.copy_(table.roll(1, 1))
    graph.replay()
    check(out=out)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9),
    reason="NVFP4 CUDA kernels require SM89 or newer",
)
def test_dense_runtime_lengths_reuse_compiled_attention(monkeypatch: pytest.MonkeyPatch):
    source = torch.randn(32768, 1, 576, device="cuda", dtype=torch.bfloat16)
    packed = torch.empty(32768, 1, 416, device="cuda", dtype=torch.uint8)
    quantize_nvfp4_mla(kv=source, token_indices=torch.arange(32768, device="cuda"), out=packed, rope_dim=64)
    table = torch.arange(32768, device="cuda", dtype=torch.int32).reshape(2, 16384)

    def run(rows: int, width: int):
        req = torch.ones(rows, device="cuda", dtype=torch.int32)
        lengths = torch.full((rows,), width, device="cuda", dtype=torch.int32)
        # Dense MLA passes a transposed BMM result, with head stride rows * 512.
        q = torch.randn(8, rows, 512, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        qr = torch.randn(rows, 8, 64, device="cuda", dtype=q.dtype)
        out = nvfp4_mla_attention(
            q=q,
            packed_kv=packed,
            indices=table,
            softmax_scale=0.0625,
            q_rope=qr,
            out=torch.empty(q.shape, dtype=q.dtype, device=q.device),
            query_req=req,
            lengths=lengths,
            plan=plan_nvfp4_mla(rows=q.shape[0], heads=q.shape[1], max_seq_len=width),
        )
        return q, qr, out

    # Warm exactly one direct launch and the seven finite reduction sizes (2 through 128).
    run(rows=19, width=17)
    for power in range(1, 8):
        run(rows=1, width=128 << power)
    misses = []

    def on_miss(*args: object, **kwargs: object):
        misses.append(1)
        return False

    monkeypatch.setattr(target=triton.knobs.runtime, name="jit_cache_hook", value=on_miss)
    for rows, length in ((21, 33), (35, 63), (1, 18), (1, 129), (2, 511), (1, 4095), (1, 16383), (19, 17)):
        q, qr, out = run(rows=rows, width=length)
        ids = table[1, :length].long()
        decoded = dequantize(packed=packed)[ids, 0].float()
        score = q.float() @ decoded.T + qr.float() @ source[ids, 0, 512:].float().T
        expected = ((score * 0.0625).softmax(-1) @ decoded).bfloat16()
        # FP32 oracle over decoded bytes. Allow two BF16 ULPs at unit scale plus dot/softmax rounding.
        torch.testing.assert_close(actual=out, expected=expected, atol=0.016, rtol=0.02)
    assert not misses, "changing sequence length must not compile new attention kernels"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9),
    reason="NVFP4 CUDA kernels require SM89 or newer",
)
def test_rope_current_override_survives_unreplayed_shape_probe():
    from lightllm.common.attention.backend.backends.mla import NVFP4MLAAttConfig, NVFP4MLAPrefillAttInputs
    from lightllm.common.attention.backend.backends.mla.nvfp4_triton_prefill import NVFP4MLAPrefillBackend
    from unit_tests.common.attention.build_info import build_info

    torch.manual_seed(seed=9)
    raw = torch.randn(64, 1, 576, device="cuda", dtype=torch.bfloat16)
    packed = torch.empty(64, 1, 416, device="cuda", dtype=torch.uint8)
    quantize_nvfp4_mla(kv=raw, token_indices=torch.arange(64, device="cuda"), out=packed, rope_dim=64)
    current = raw[[12, 48]].clone().add_(0.25)
    table = torch.arange(64, device="cuda", dtype=torch.int32).reshape(2, 32)
    infer = SimpleNamespace(
        mem_index=torch.tensor([12, 48], device="cuda", dtype=torch.int32),
        max_kv_seq_len=128,
        max_q_seq_len=1,
        req_manager=SimpleNamespace(req_to_token_indexs=table),
        b_req_idx=torch.arange(2, device="cuda", dtype=torch.int32),
        b1_cu_q_seq_len=torch.arange(3, device="cuda", dtype=torch.int32),
        b_seq_len=torch.tensor([13, 17], device="cuda", dtype=torch.int32),
        input_ids=torch.zeros(2, device="cuda", dtype=torch.int32),
    )
    backend = NVFP4MLAPrefillBackend(
        role="main",
        microbatch_index=0,
        att_config=NVFP4MLAAttConfig(
            num_heads=8, kv_lora_rank=512, qk_rope_head_dim=64, softmax_scale=0.0625, dtype=torch.bfloat16
        ),
        build_info=build_info(page_size=4),
    )
    q = torch.randn(2, 8, 512, device="cuda", dtype=torch.bfloat16)
    qr = torch.randn(2, 8, 64, device="cuda", dtype=q.dtype)
    inputs = NVFP4MLAPrefillAttInputs(q_nope=q, q_rope=qr, kv_cache=packed, current_kv=current)
    step = backend.create_att_metadata(infer_state=infer)

    def run():
        return backend.forward(infer_state=infer, att_metadata=step, att_inputs=inputs, out=torch.empty_like(q))

    run()
    torch.cuda.synchronize()
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        run()
    decoded, kr = dequantize(packed=packed), raw[..., 512:].clone()
    decoded[[12, 48]], kr[[12, 48]] = current[..., :512], current[..., 512:]
    indices = table.clone()
    indices.masked_fill_(torch.arange(32, device="cuda")[None, :] >= step.lengths[:, None], -1)
    torch.testing.assert_close(
        actual=run(),
        expected=reference(q=q, kv=decoded, indices=indices, scale=0.0625, qr=qr, kr=kr),
        atol=0.016,
        rtol=0.02,
    )


@requires_nvfp4_cuda
@pytest.mark.parametrize(argnames="prefix", argvalues=[0, 31, 32, 33, 256])
@pytest.mark.parametrize(argnames="causal", argvalues=[False, True])
def test_mla_current_suffix_and_strided_output(prefix: int, causal: bool):
    from lightllm.common.attention.backend.kernels.mla.nvfp4 import prepare_prefill_queries

    dim, rope = 128, 32
    width = prefix + 5
    raw = torch.randn((width, 1, dim + rope), dtype=torch.bfloat16, device="cuda")
    slots = torch.randperm(width, device="cuda")
    table = slots[None, :]
    packed = torch.empty((width, 1, dim * 9 // 16 + 2 * rope), dtype=torch.uint8, device="cuda")
    quantize_nvfp4_mla(kv=raw, token_indices=slots, out=packed, rope_dim=rope)
    current = raw[prefix:].clone() + 0.25
    cu = torch.tensor([0, 5], dtype=torch.int32, device="cuda")
    req, lengths, history, starts = prepare_prefill_queries(
        req_indices=cu[:1], cu_q=cu, seq_lens=cu[:1] + width, num_queries=5, max_q_len=5, causal=causal
    )
    q = torch.randn(5, 8, dim, device="cuda", dtype=raw.dtype)
    qr = torch.randn(5, 8, rope, device="cuda", dtype=raw.dtype)
    dst = torch.zeros(5, 8, dim * 2, device="cuda", dtype=raw.dtype)
    output = nvfp4_mla_attention(
        q=q,
        packed_kv=packed,
        indices=table,
        softmax_scale=0.0625,
        q_rope=qr,
        current_kv=current,
        query_req=req,
        lengths=lengths,
        history=history,
        starts=starts,
        plan=plan_nvfp4_mla(rows=q.shape[0], heads=q.shape[1], max_seq_len=width),
        out=dst[..., ::2],
    )
    decoded = dequantize(packed=packed, dim=dim)[slots]
    decoded[prefix:] = current[..., :dim]
    raw[prefix:] = current
    idx = torch.arange(width, device="cuda").expand(5, -1)
    ref = reference(
        q=q, kv=decoded, indices=idx.masked_fill(idx >= lengths[:, None], -1), scale=0.0625, qr=qr, kr=raw[..., dim:]
    )
    torch.testing.assert_close(actual=output, expected=ref, atol=0.016, rtol=0.02)
    assert not dst[..., 1::2].any()


@pytest.mark.parametrize(
    argnames="model", argvalues=["deepseek2", "deepseek_mtp", "glm4_moe_lite", "glm4_moe_lite_mtp", "internvl"]
)
@pytest.mark.parametrize(argnames="kv_type", argvalues=["None", "nvfp4kv"])
def test_dense_weight_registration_skips_only_unused_expansion(
    monkeypatch: pytest.MonkeyPatch, model: str, kv_type: str
):
    import importlib

    module = "deepseek2_transformer_layer_weight" if model == "internvl" else "transformer_layer_weight"
    weights = importlib.import_module(f"lightllm.models.{model}.layer_weights.{module}")
    cls = next(
        item
        for item in vars(weights).values()
        if isinstance(item, type) and item.__module__ == weights.__name__ and hasattr(item, "_init_qkvo")
    )
    monkeypatch.setattr(target=weights, name="get_env_start_args", value=lambda: SimpleNamespace(llm_kv_type=kv_type))
    for name in ("ROWMMWeight", "ROWBMMWeight", "COLMMWeight"):
        monkeypatch.setattr(target=weights, name=name, value=lambda **kw: kw)
    layer = SimpleNamespace(
        layer_num_=0,
        data_type_=torch.bfloat16,
        q_lora_rank=None,
        n_embed=64,
        q_out_dim=64,
        kv_a_out_dim=64,
        kv_b_out_dim=64,
        num_attention_heads=2,
        qk_nope_head_dim=16,
        kv_lora_rank=32,
        v_head_dim=16,
        o_in_dim=32,
        get_quant_method=lambda name: None,
    )
    cls._init_qkvo(layer)
    assert hasattr(layer, "cc_kv_b_proj_") is (kv_type == "None")
    assert layer.k_b_proj_ and layer.v_b_proj_ and layer.o_weight_


@requires_nvfp4_cuda
def test_nvfp4_mla_prefill_breaks_prefill_cuda_graph_and_replays_new_metadata(monkeypatch: pytest.MonkeyPatch):
    """验证 NVFP4 MLA prefill 经由 _run_att_backend 正确接入 BreakableCudaGraph 并在变长回放时刷新 metadata。"""
    from lightllm.common.attention.backend.backends.mla import NVFP4MLAAttConfig
    from lightllm.common.attention.backend.backends.mla.nvfp4_triton_prefill import NVFP4MLAPrefillBackend
    from lightllm.common.basemodel.prefill_cuda_graph import BreakableCudaGraph
    from lightllm.models.deepseek2.layer_infer import transformer_layer_infer as dense_module
    from unit_tests.common.attention.build_info import build_info

    torch.manual_seed(seed=101)
    rows, heads, nope_dim, rope_dim, latent_dim = 4, 8, 32, 64, 512
    att_config = NVFP4MLAAttConfig(
        num_heads=heads, kv_lora_rank=latent_dim, qk_rope_head_dim=rope_dim, softmax_scale=0.0625, dtype=torch.bfloat16
    )
    backend = NVFP4MLAPrefillBackend(
        role="main", microbatch_index=0, att_config=att_config, build_info=build_info(page_size=4)
    )

    monkeypatch.setattr(target=dense_module.LlamaTransformerLayerInfer, name="_bind_func", value=lambda self: None)
    monkeypatch.setattr(target=dense_module.Deepseek2TransformerLayerInfer, name="_bind_ffn", value=lambda self: None)
    monkeypatch.setattr(
        target=dense_module, name="get_env_start_args", value=lambda: SimpleNamespace(llm_kv_type="nvfp4kv")
    )
    layer = object.__new__(dense_module.Deepseek2TransformerLayerInfer)
    layer._bind_func()
    layer.layer_num_ = 0
    layer.qk_nope_head_dim, layer.qk_rope_head_dim = nope_dim, rope_dim
    layer.kv_lora_rank, layer.tp_q_head_num_ = latent_dim, heads
    layer.alloc_tensor = lambda shape, dtype, device: torch.empty(size=shape, dtype=dtype, device=device)

    raw_cache = torch.randn(32, 1, latent_dim + rope_dim, device="cuda", dtype=torch.bfloat16)
    packed_cache = torch.empty(32, 1, latent_dim * 9 // 16 + rope_dim * 2, device="cuda", dtype=torch.uint8)
    quantize_nvfp4_mla(kv=raw_cache, token_indices=torch.arange(32, device="cuda"), out=packed_cache, rope_dim=rope_dim)
    table = torch.arange(32, device="cuda", dtype=torch.int32).reshape(2, 16)
    state_obj = SimpleNamespace(get_layer_view=lambda logical_layer_id: packed_cache)
    proj_w = torch.randn(heads, nope_dim, latent_dim, device="cuda", dtype=torch.bfloat16) * 0.05
    layer_weight = SimpleNamespace(
        k_b_proj_=SimpleNamespace(bmm=lambda input_tensor: torch.bmm(input=input_tensor, mat2=proj_w))
    )

    def make_infer(b_req: list[int], cu_q: list[int], seq_lens: list[int]) -> SimpleNamespace:
        infer = SimpleNamespace(
            b_req_idx=torch.tensor(b_req, device="cuda", dtype=torch.int32),
            b1_cu_q_seq_len=torch.tensor(cu_q, device="cuda", dtype=torch.int32),
            b_seq_len=torch.tensor(seq_lens, device="cuda", dtype=torch.int32),
            input_ids=torch.zeros(rows, device="cuda", dtype=torch.int64),
            max_q_seq_len=max(b - a for a, b in zip(cu_q[:-1], cu_q[1:])),
            max_kv_seq_len=max(seq_lens),
            req_manager=SimpleNamespace(req_to_token_indexs=table),
            att_state_manager=SimpleNamespace(get_state=lambda **kwargs: state_obj),
            attention_backend_manager=SimpleNamespace(get_backend=lambda **kwargs: backend),
            att_state_role="main",
            microbatch_index=0,
        )
        infer.att_metadata = {att_config: backend.create_att_metadata(infer_state=infer)}
        return infer

    q_buf = torch.randn(rows, heads, nope_dim + rope_dim, device="cuda", dtype=torch.bfloat16)
    kv_buf = torch.randn(rows, 1, latent_dim + rope_dim, device="cuda", dtype=torch.bfloat16)
    capture_infer = make_infer(b_req=[0], cu_q=[0, 4], seq_lens=[4])
    # Warm up Triton compilation before graph capture.
    layer._context_attention_kernel(q=q_buf, kv=kv_buf, infer_state=capture_infer, layer_weight=layer_weight)
    torch.cuda.synchronize()

    from lightllm.platform import get_hardware_backend

    with BreakableCudaGraph(mem_pool=get_hardware_backend().graph.graph_pool_handle()) as graph:
        graph_out = layer._context_attention_kernel(
            q=q_buf, kv=kv_buf, infer_state=capture_infer, layer_weight=layer_weight
        )

    # Replay with completely different batch split and cached history lengths.
    q_buf.copy_(torch.randn_like(q_buf))
    kv_buf.copy_(torch.randn_like(kv_buf))
    replay_infer = make_infer(b_req=[0, 1], cu_q=[0, 1, 4], seq_lens=[10, 13])
    graph.replay(infer_state=replay_infer)
    expected = layer._context_attention_kernel(q=q_buf, kv=kv_buf, infer_state=replay_infer, layer_weight=layer_weight)
    torch.testing.assert_close(actual=graph_out, expected=expected, atol=0.0, rtol=0.0)


@requires_nvfp4_cuda
def test_nvfp4_mla_decode_requires_graph_capacity_and_selector_registration(monkeypatch: pytest.MonkeyPatch):
    """验证类型独立性、check_runtime_available 硬件检查、非 Eager 图容量断言及 CUDA 平台选择器登记。"""
    from lightllm.common.attention.backend import selector as selector_module
    from lightllm.common.attention.backend.backends.mla import (
        MLADecodeAttConfig,
        MLADecodeAttInputs,
        NVFP4MLAAttConfig,
        NVFP4MLAPrefillAttInputs,
    )
    from lightllm.common.attention.backend.backends.mla.nvfp4_triton_decode import NVFP4MLADecodeBackend
    from lightllm.common.attention.backend.backends.mla.nvfp4_triton_prefill import NVFP4MLAPrefillBackend
    from lightllm.common.attention.backend.selector import BackendSelector
    from lightllm.common.types import GraphMode
    from unit_tests.common.attention.build_info import build_info

    assert not issubclass(NVFP4MLAAttConfig, MLADecodeAttConfig)
    assert not issubclass(NVFP4MLAPrefillAttInputs, MLADecodeAttInputs)

    att_config = NVFP4MLAAttConfig(
        num_heads=8, kv_lora_rank=512, qk_rope_head_dim=64, softmax_scale=0.0625, dtype=torch.bfloat16
    )
    info = build_info(page_size=4)
    NVFP4MLAPrefillBackend.check_runtime_available(role="main", att_config=att_config, build_info=info)
    NVFP4MLADecodeBackend.check_runtime_available(role="main", att_config=att_config, build_info=info)

    args = SimpleNamespace(att_backend={}, hardware_platform="cuda", mtp_step=0, enable_ep_moe=False)
    selector = BackendSelector(args=args, build_info=info, role="main")
    assert type(selector.select(att_config=att_config, phase="prefill", microbatch_index=0)) is NVFP4MLAPrefillBackend
    assert type(selector.select(att_config=att_config, phase="decode", microbatch_index=0)) is NVFP4MLADecodeBackend

    with monkeypatch.context() as mp:
        backend_stub = SimpleNamespace(capabilities=SimpleNamespace(supports_fp8=False))
        mp.setattr("lightllm.platform.get_hardware_backend", lambda: backend_stub)
        for backend_cls in (NVFP4MLAPrefillBackend, NVFP4MLADecodeBackend):
            with pytest.raises(NotImplementedError, match="native FP8"):
                backend_cls.check_runtime_available(role="main", att_config=att_config, build_info=info)
        mp.setattr(target=selector_module, name="runtime_is_available", value=lambda **kw: False)
        with pytest.raises(ValueError, match="runtime check failed"):
            selector.select(att_config=att_config, phase="prefill", microbatch_index=0)

    # 验证 create_mla_state 与 NVFP4MLAState 均经由 platform.get_device 解析默认及整型设备。
    from lightllm.common.attention.state.full_att.mla import nvfp4_state as nvfp4_state_mod
    from lightllm.platform import get_runtime

    with monkeypatch.context() as mp:
        mp.setattr(target=nvfp4_state_mod, name="get_device", value=lambda device=None: torch.device("cpu"))
        default_state = create_mla_state(
            config=NVFP4MLAConfig(
                logical_layer_groups=((0,),),
                latent_dim=576,
                rope_dim=64,
                latent_dtype=torch.bfloat16,
            ),
            page_size=4,
        )
        assert default_state.device == torch.device("cpu")

    seen_devices: list[object] = []

    def fake_target_device(device=None):
        seen_devices.append(device)
        return torch.device("meta")

    with monkeypatch.context() as mp:
        mp.setattr(target=get_runtime(), name="target_device", value=fake_target_device)
        int_state = create_mla_state(
            config=NVFP4MLAConfig(
                logical_layer_groups=((0,),),
                latent_dim=576,
                rope_dim=64,
                latent_dtype=torch.bfloat16,
            ),
            page_size=4,
            device=2,
        )
        assert seen_devices == [2]
        assert int_state.device == torch.device("meta")

    no_cap_backend = NVFP4MLADecodeBackend(
        role="main",
        microbatch_index=0,
        att_config=att_config,
        build_info=build_info(page_size=4, graph_max_kv_seq_len=None),
    )
    infer = SimpleNamespace(
        graph_mode=GraphMode.CAPTURE,
        max_kv_seq_len=8,
        b_req_idx=torch.zeros(2, device="cuda", dtype=torch.int32),
        req_manager=SimpleNamespace(req_to_token_indexs=torch.zeros((4, 32), device="cuda", dtype=torch.int32)),
    )
    with pytest.raises(AssertionError, match="CUDA graph kv length capacity"):
        no_cap_backend.create_att_metadata(infer_state=infer)
