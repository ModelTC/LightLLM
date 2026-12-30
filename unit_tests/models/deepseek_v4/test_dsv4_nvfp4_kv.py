"""V4 NVFP4 storage and attention against independent byte/numerical oracles."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.attention.state.bounded_att import (
    BoundedAttentionState,
    FP8E8M0SlidingWindowState,
    NVFP4SlidingWindowState,
)
from lightllm.common.attention.state.full_att import (
    CompressedAttentionState,
    FullAttentionState,
    NVFP4CompressedAttentionState,
)
from lightllm.common.attention.backend.backends.cx_swa import CxSWAAttInputs, NVFP4CxSWAAttConfig
from lightllm.common.attention.backend.backends.cx_swa.nvfp4_fa3_decode import NVFP4CxSWADecodeBackend
from lightllm.common.attention.backend.backends.cx_swa.nvfp4_fa3_prefill import NVFP4CxSWAPrefillBackend
from lightllm.common.attention.backend.manager import AttentionBackendManager
from unit_tests.common.attention.build_info import build_info
from lightllm.models.deepseek_v4.infer_struct import DeepseekV4InferStateInfo
from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel
from lightllm.models.deepseek_v4_mtp.model import DeepseekV4MTPModel
from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel
from unit_tests.common.att_resources.test_nvfp4 import encode_reference, decode_reference

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9),
    reason="NVFP4 CUDA packing requires NVIDIA SM89 or newer",
)
HOPPER = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="NVFP4 native CxSWA attention requires Hopper",
)


def model_config(heads: int = 64):
    return dict(
        num_hidden_layers=3,
        compress_ratios=[4, 128, 0],
        head_dim=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        sliding_window=128,
        num_attention_heads=heads,
    )


@pytest.mark.parametrize(
    argnames="model_class", argvalues=[DeepseekV4TpPartModel, DeepseekV4MTPModel, DeepseekV4DSparkModel]
)
def test_main_and_draft_factories_select_nvfp4(model_class: type):
    config = model_config()
    args = SimpleNamespace(llm_kv_type="nvfp4kv", page_size=256, mtp_step=3)
    ids = (0, 1, 2) if model_class is DeepseekV4TpPartModel else (3, 4)
    full = model_class.create_full_att_states(model_config=config, args=args, model_logical_layer_ids=ids)
    assert [s.config.token_slot_bytes for s in full] == ([129, 3] if ids[0] == 0 else [])
    bounded = model_class.create_bounded_att_states(
        model_config=config, args=args, model_logical_layer_ids=ids, request_capacity=3, device="meta"
    )
    swa = next(s for s in bounded if isinstance(s, NVFP4SlidingWindowState))
    assert swa.__class__.__bases__ == (BoundedAttentionState,)
    assert FP8E8M0SlidingWindowState.__bases__ == (BoundedAttentionState,)
    assert swa.config.kv_bytes == 384
    assert swa.config.logical_layer_ids == ids
    assert swa.swa_buffer.shape[-1] == 384
    assert swa.get_state_type().endswith("nvfp4_block16")
    for state in full:
        assert isinstance(state, NVFP4CompressedAttentionState)
        assert state.__class__.__bases__ == (FullAttentionState,)
        assert CompressedAttentionState.__bases__ == (FullAttentionState,)
        assert state.get_state_type().endswith("nvfp4_block16")
        state.allocate_storage(token_capacity=512)
        assert (
            state.get_layer_view(logical_layer_id=ids[0] if state.config.compress_ratio == 4 else ids[1]).kv.dtype
            == torch.uint8
        )


@pytest.mark.parametrize("layer_id,expected_topk", [(0, 512), (1, None), (2, None)])
def test_v4_layer_reports_index_selection(layer_id, expected_topk):
    from lightllm.models.deepseek_v4.layer_infer.indexer import DeepseekV4IndexInfer
    from lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer import DeepseekV4TransformerLayerInfer

    cfg = dict(model_config(), index_topk=512, index_n_heads=8, rms_norm_eps=1e-6)
    layer = DeepseekV4TransformerLayerInfer.__new__(DeepseekV4TransformerLayerInfer)
    layer.layer_num_ = layer_id
    layer.index_infer = DeepseekV4IndexInfer(layer_id, cfg, tp_world_size=1)
    layer.compress_ratio = cfg["compress_ratios"][layer_id]
    layer.flashmla_q_head_num_ = 16
    layer.v_head_dim = 512
    layer.qk_rope_head_dim = 64
    layer.softmax_scale = 512 ** -0.5
    model = SimpleNamespace(args=SimpleNamespace(llm_kv_type="nvfp4kv"), data_type=torch.bfloat16)
    configs = layer.attention_config(model)
    assert configs.prefill.index_topk == configs.decode.index_topk == expected_topk


@pytest.mark.parametrize("backend_type", [NVFP4CxSWAPrefillBackend, NVFP4CxSWADecodeBackend])
@pytest.mark.parametrize("ratio", [4, 128])
def test_nvfp4_index_selection_is_independent_of_ratio(backend_type, ratio):
    full = NVFP4CxSWAAttConfig(16, 512, 512 ** -0.5, torch.bfloat16, compress_ratio=ratio)
    topk = replace(full, index_topk=512)
    assert len({full, topk}) == 2
    info = build_info(page_size=256, max_seq_len=16 * 1024 * 1024)
    with pytest.raises(NotImplementedError, match="staged capacity"):
        backend_type.check_att_config_supported("main", full, info)
    backend_type.check_att_config_supported("main", topk, info)

    # 只测试步级元数据，跳过设备初始化和 scratch 分配。
    lengths = torch.tensor([127, 129], dtype=torch.int32)
    state = SimpleNamespace(get_cx_swa_shared_lengths={ratio: lengths}.__getitem__)
    backend = SimpleNamespace(att_config=full, workspace={})
    assert backend_type.create_att_metadata(backend, state).shared_lengths is lengths
    backend.att_config = topk
    assert backend_type.create_att_metadata(backend, SimpleNamespace()).shared_lengths is None


def test_v4_c128_shared_lengths_ignore_empty_history():
    state = DeepseekV4InferStateInfo()
    state.dsv4_swa_lengths = torch.tensor([127, 128, 128], dtype=torch.int32)
    state.dsv4_c128_indices = torch.tensor([[-1, -1], [0, -1], [8, 3]], dtype=torch.int32)
    state.dsv4_c128_lengths = torch.tensor([1, 1, 2], dtype=torch.int32)
    assert state.get_cx_swa_shared_lengths(128).tolist() == [127, 129, 130]


@pytest.mark.parametrize("ratio,topk", [(0, 512), (4, 0), (128, -1)])
def test_invalid_index_topk(ratio, topk):
    with pytest.raises(ValueError, match="index_topk"):
        NVFP4CxSWAAttConfig(16, 512, 0.0625, torch.bfloat16, compress_ratio=ratio, index_topk=topk)


def make_backend(
    heads: int,
    ratio: int,
    backend_type: type[NVFP4CxSWAPrefillBackend] | type[NVFP4CxSWADecodeBackend],
    microbatch: int = 0,
):
    config = NVFP4CxSWAAttConfig(
        num_heads=heads,
        v_head_dim=512,
        softmax_scale=512 ** -0.5,
        dtype=torch.bfloat16,
        compress_ratio=ratio,
        index_topk=512 if ratio == 4 else None,
        has_sinks=True,
    )
    return backend_type(
        role="main", microbatch_index=microbatch, att_config=config, build_info=build_info(page_size=256)
    )


def make_runtime(backend: NVFP4CxSWAPrefillBackend | NVFP4CxSWADecodeBackend):
    manager = AttentionBackendManager()
    manager.finish_backend_registration()
    manager._scratch = torch.empty(backend.get_scratch_buffer_bytes(), dtype=torch.uint8, device="cuda")
    infer = DeepseekV4InferStateInfo()
    infer.attention_backend_manager = manager
    return infer


def metadata_for(
    backend: NVFP4CxSWAPrefillBackend | NVFP4CxSWADecodeBackend,
    infer: DeepseekV4InferStateInfo,
    params: dict[str, torch.Tensor | int | float | None],
):
    infer.dsv4_swa_lengths = params["swa_lengths"]
    if params["compress_ratio"] == 128:
        infer.dsv4_c128_indices = params["extra_indices"][:, 0]
        infer.dsv4_c128_lengths = params["extra_lengths"]
    return backend.create_att_metadata(infer_state=infer)


def inputs(
    q: torch.Tensor,
    pool: tuple[torch.Tensor, torch.Tensor | None],
    params: dict[str, torch.Tensor | int | float | None],
):
    swa, extra = pool
    swa_cache = swa[:, : 128 * 384].view(-1, 128, 1, 384)
    compressed = None
    if extra is not None:
        page = 256 // params["compress_ratio"]
        compressed = extra[:, : page * 384].view(-1, page, 1, 384)
    return CxSWAAttInputs(
        q=q,
        swa_cache=swa_cache,
        swa_indices=params["swa_indices"],
        swa_lengths=params["swa_lengths"],
        compressed_cache=compressed,
        compressed_indices=params["extra_indices"],
        compressed_lengths=params["extra_lengths"],
        sink_logits=params["attn_sink"],
    )


def pack_reference(raw: torch.Tensor, page_tokens: int, padding: int = 0):
    count = raw.shape[0]
    values = raw[:, :448].float().reshape(count, 28, 16)
    amax = values.abs().amax(-1)
    scales = (amax / 6).clamp(max=448).to(torch.float8_e4m3fn)
    inv = torch.where(amax > 0, scales.float().reciprocal().clamp(max=torch.finfo(torch.float32).max), 0)
    codes = encode_reference(values=(values * inv[..., None]).clamp(-6, 6)).reshape(count, 224)
    tail = raw[:, 448:].bfloat16().contiguous()
    data = torch.cat((codes, tail.view(torch.uint8)), -1)
    scale_bytes = torch.zeros(count, 32, dtype=torch.uint8, device=raw.device)
    scale_bytes[:, :28] = scales.view(torch.uint8)
    pages = count // page_tokens
    page_bytes = page_tokens * 384
    packed = torch.full((pages, page_bytes + padding), 171, dtype=torch.uint8, device=raw.device)
    packed[:, : page_tokens * 352].view(pages, page_tokens, 352).copy_(data.view(pages, page_tokens, 352))
    packed[:, page_tokens * 352 : page_tokens * 384].view(pages, page_tokens, 32).copy_(
        scale_bytes.view(pages, page_tokens, 32)
    )
    decoded = torch.cat(
        (
            (decode_reference(packed=codes).reshape(count, 28, 16) * scales.float()[..., None]).reshape(count, 448),
            tail.float(),
        ),
        -1,
    ).bfloat16()
    return packed[:, :page_bytes], decoded


@CUDA
@pytest.mark.parametrize(argnames="ratio", argvalues=[4, 128])
def test_compressor_packing_matches_independent_bytes(ratio: int):
    from lightllm.models.deepseek_v4.triton_kernel.compressor import _compress_norm_rope_pack_kernel

    page = 256 // ratio
    stride = page * 384 + 64
    slots = torch.tensor([0, page - 1, -1, page + 1, 2 * page - 1], device="cuda", dtype=torch.int64)
    scratch = torch.ones(5, 512, device="cuda") * (2.0 ** torch.arange(5, device="cuda"))[:, None]
    weight = torch.linspace(-3, 3, 512, device="cuda").bfloat16()
    weight[:16] = 2.0 ** -10
    weight[16:32] = 4096.0
    positions = torch.arange(5, device="cuda", dtype=torch.int32) * ratio
    cos = torch.ones(5 * ratio, 32, device="cuda")
    sin = torch.zeros_like(cos)
    actual = torch.full((3, stride), 171, dtype=torch.uint8, device="cuda")
    _compress_norm_rope_pack_kernel[(5,)](
        compress_scratch=scratch,
        norm_weight=weight,
        rms_eps=0.0,
        position_ids=positions,
        compressed_kv_slots=slots,
        cos_table=cos,
        cos_stride0=cos.stride(0),
        cos_stride1=cos.stride(1),
        sin_table=sin,
        sin_stride0=sin.stride(0),
        sin_stride1=sin.stride(1),
        out_buffer=actual,
        HEAD_DIM=512,
        COMPRESS_RATIO=ratio,
        ROPE_HEAD_DIM=64,
        FP8_MAX=448.0,
        AMAX_MIN=1e-4,
        NOPE_DIM=448,
        QUANT_BLOCK=64,
        SCALE_BYTES=32,
        PAGE_SIZE=page,
        BYTES_PER_PAGE=stride,
        BLOCK=512,
        IS_IN_INDEXER=False,
        KV_QUANT_MODE="nvfp4",
    )
    packed, _ = pack_reference(raw=weight.repeat(3 * page, 1), page_tokens=page)
    expected = torch.full_like(actual, 171)
    for slot in slots.tolist():
        if slot < 0:
            continue
        block, token = divmod(slot, page)
        data = token * 352
        scale = page * 352 + token * 32
        expected[block, data : data + 352] = packed[block, data : data + 352]
        expected[block, scale : scale + 32] = packed[block, scale : scale + 32]
    assert torch.equal(actual, expected)


def reference(
    q: torch.Tensor,
    decoded: torch.Tensor,
    extra_decoded: torch.Tensor | None,
    params: dict[str, torch.Tensor | int | float | None],
    heads: int,
):
    results = []
    for row in range(q.shape[0]):
        chosen = []
        for source, name, length_name in [
            (decoded, "swa_indices", "swa_lengths"),
            (extra_decoded, "extra_indices", "extra_lengths"),
        ]:
            if source is None:
                continue
            index = params[name][row, 0, : int(params[length_name][row])].long()
            chosen.append(source[index[index >= 0]])
        kv = torch.cat(chosen).float()
        scores = q[row, :heads].float() @ kv.T * params["softmax_scale"]
        scores = torch.cat((scores, params["attn_sink"][:heads, None]), -1)
        probabilities = scores.softmax(-1)[:, :-1]
        results.append((probabilities @ kv).to(q.dtype))
    return torch.stack(results)


def attention_case(heads: int, ratio: int, rows: int = 5):
    torch.manual_seed(seed=740 + ratio + heads + rows)
    padded_heads = heads
    q = torch.randn(rows, padded_heads, 512, device="cuda", dtype=torch.bfloat16) * 0.5
    pool, decoded = pack_reference(raw=torch.randn(256, 512, device="cuda", dtype=q.dtype) * 0.3, page_tokens=128)
    page = 256 // ratio if ratio else 1
    extra, extra_decoded = (
        pack_reference(
            raw=torch.randn(3 * page, 512, device="cuda", dtype=q.dtype) * 0.3,
            page_tokens=page,
            padding=128 * 64 // ratio if ratio else 0,
        )
        if ratio
        else (None, None)
    )
    indices = torch.randint(0, 256, (rows, 1, 128), device="cuda", dtype=torch.int32)
    if ratio == 4:
        indices[:, :, ::7] = -1
    indices[0] = -1
    lengths = torch.arange(rows, device="cuda", dtype=torch.int32).mul_(17).clamp_max_(128)
    extra_indices = (
        torch.randint(0, extra_decoded.shape[0], (rows, 1, 128), device="cuda", dtype=torch.int32) if ratio else None
    )
    extra_lengths = lengths.clone() if ratio else None
    if ratio == 4:
        extra_indices[:, :, ::5] = -1
    if ratio == 128:
        extra_indices[0] = -1
        extra_lengths[0] = 1
    params = dict(
        compress_ratio=ratio,
        head_dim_v=512,
        softmax_scale=512 ** -0.5,
        swa_indices=indices,
        swa_lengths=lengths,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        attn_sink=torch.linspace(-3, 3, padded_heads, device="cuda"),
    )
    return q, (pool, extra), decoded, extra_decoded, params


@CUDA
@pytest.mark.parametrize(argnames="heads", argvalues=[8, 16, 64])
@pytest.mark.parametrize(argnames="ratio", argvalues=[0, 4, 128])
@pytest.mark.parametrize(argnames="rows", argvalues=[5, 65])
@HOPPER
def test_prefill_and_decode_match_reference(heads: int, ratio: int, rows: int):
    q, pool, decoded, extra_decoded, params = attention_case(heads=heads, ratio=ratio, rows=rows)
    prefill = make_backend(heads=q.shape[1], ratio=ratio, backend_type=NVFP4CxSWAPrefillBackend)
    decode = make_backend(heads=q.shape[1], ratio=ratio, backend_type=NVFP4CxSWADecodeBackend)
    expected = reference(q=q, decoded=decoded, extra_decoded=extra_decoded, params=params, heads=heads)
    for backend in (prefill, decode):
        infer = make_runtime(backend=backend)
        metadata = metadata_for(backend=backend, infer=infer, params=params)
        out = torch.empty_like(q)
        assert (
            backend.forward(
                infer_state=infer, att_metadata=metadata, att_inputs=inputs(q=q, pool=pool, params=params), out=out
            )
            is out
        )
        # FP32 reference on decoded rows. BF16 accumulation and sink rescaling round the output.
        torch.testing.assert_close(actual=out[:, :heads], expected=expected, rtol=0.02, atol=0.002)


@CUDA
@HOPPER
@pytest.mark.parametrize(argnames="ratio", argvalues=[0, 4, 128])
@pytest.mark.parametrize(argnames="mode", argvalues=["shared", "split_table", "fallback"])
def test_nvfp4_prefill_workspace_dispatch(ratio: int, mode: str):
    """同一批有空行、重复槽和未对齐尾行的输入，分别走整表、分表和逐行回退。"""
    from sgl_kernel import flash_attn
    from lightllm.common.attention.backend.kernels.mla import packed_sparse

    rows, heads = 73, 16
    q, pool, decoded, extra, params = attention_case(heads=heads, ratio=ratio, rows=rows)
    # 多行选中相同的物理页，且一行内同一槽出现两次时 softmax 仍要保留两项。
    params["swa_indices"][1:, 0, :2] = 129
    kv_slots = decoded.shape[0] + (extra.shape[0] if ratio else 0)
    # 分表时仅余 17 KiB，扣除页映射后可容纳 33 行 SWA 或 16 行 SWA + 压缩 KV。
    capacity = {"shared": 1024, "split_table": kv_slots + 17, "fallback": 256}[mode]
    config = NVFP4CxSWAAttConfig(
        num_heads=heads,
        v_head_dim=512,
        softmax_scale=params["softmax_scale"],
        dtype=q.dtype,
        compress_ratio=ratio,
        index_topk=128 if ratio == 4 else None,
        has_sinks=True,
        staged_bytes=capacity * 1024,
    )
    backend = NVFP4CxSWAPrefillBackend(
        role="main", microbatch_index=0, att_config=config, build_info=build_info(page_size=256)
    )
    infer = make_runtime(backend=backend)
    infer.batch_size, infer.total_token_num = 2, 1024
    md = metadata_for(backend=backend, infer=infer, params=params)
    infer.attention_backend_manager._scratch.fill_(255)
    buf = torch.full(size=(rows, heads + 8, 512), fill_value=123, dtype=q.dtype, device=q.device)
    out = buf[:, :heads]
    with patch.object(
        target=flash_attn, attribute="flash_attn_with_kvcache", wraps=flash_attn.flash_attn_with_kvcache
    ) as fa3, patch.object(
        target=packed_sparse, attribute="stage_shared_pages", wraps=packed_sparse.stage_shared_pages
    ) as stage:
        result = backend.forward(
            infer_state=infer, att_metadata=md, att_inputs=inputs(q=q, pool=pool, params=params), out=out
        )
    assert result is out
    assert (buf[:, heads:] == 123).all()
    assert stage.call_count == (0 if mode == "fallback" else 1 + int(ratio != 0))
    expected_calls = {"shared": 1, "split_table": 5 if ratio else 3, "fallback": 73 if ratio else 37}
    assert fa3.call_count == expected_calls[mode]
    expected = reference(q=q, decoded=decoded, extra_decoded=extra, params=params, heads=heads)
    torch.testing.assert_close(actual=out, expected=expected, rtol=0.02, atol=0.002)


@CUDA
@HOPPER
@pytest.mark.parametrize(argnames="ratio", argvalues=[4, 128])
def test_nvfp4_prefill_reuses_scratch_across_sparse_layers(ratio: int):
    """物理池大于 scratch。只解码当前层选中的页，覆盖滑窗偏移、空历史和跨 256 列的页表。"""
    from lightllm.common.attention.backend.kernels.mla import packed_sparse

    heads, rows = 16, 137
    q, _, _, _, params = attention_case(heads=heads, ratio=ratio, rows=rows)
    page = 256 // ratio
    pool, decoded = pack_reference(raw=torch.randn(4096, 512, dtype=q.dtype, device=q.device) * 0.2, page_tokens=128)
    compressed, extra = pack_reference(
        raw=torch.randn(4096, 512, dtype=q.dtype, device=q.device) * 0.2, page_tokens=page, padding=128
    )
    # 一组连续的滑窗，最后两行模拟落在独立 HOLD 页的补齐请求。
    row = torch.arange(rows, dtype=torch.int32, device=q.device)
    window = 1024 + row[:, None] + 127 - torch.arange(128, dtype=torch.int32, device=q.device)
    window[-2:] = 3968 + window[-2:] % 128
    params["swa_indices"] = window[:, None, :]
    params["swa_lengths"].fill_(128)
    params["extra_lengths"] = (row * 7).clamp_(min=1, max=512)
    params["extra_lengths"][-2:] = 1
    params["extra_indices"] = torch.empty(size=(rows, 1, 512), device=q.device, dtype=torch.int32)
    columns = torch.arange(512, dtype=torch.int32, device=q.device)
    config = NVFP4CxSWAAttConfig(
        num_heads=heads,
        v_head_dim=512,
        softmax_scale=params["softmax_scale"],
        dtype=q.dtype,
        compress_ratio=ratio,
        index_topk=512 if ratio == 4 else None,
        has_sinks=True,
        staged_bytes=2 * 1024 * 1024,
    )
    backend = NVFP4CxSWAPrefillBackend(
        role="main", microbatch_index=0, att_config=config, build_info=build_info(page_size=256)
    )
    infer = make_runtime(backend=backend)
    infer.batch_size, infer.total_token_num = 2, 512 * ratio + 2
    md = None
    for offset in (3584, 512):
        selected = params["extra_indices"]
        selected.copy_(columns + (offset if ratio == 4 else 3584))
        selected[0] = -1
        selected[-2:] = -1
        if ratio == 4:
            selected[:, :, ::7] = -1
        if md is None:
            md = metadata_for(backend=backend, infer=infer, params=params)
        # 下一层会复用同一份步级元数据，但 KV 内容和 C4 TopK 均可变化。
        compressed.copy_(compressed.roll(shifts=1, dims=0))
        extra = extra.roll(shifts=page, dims=0)
        infer.attention_backend_manager._scratch.fill_(offset // 256)
        out = torch.empty_like(q)
        with patch.object(
            target=packed_sparse, attribute="stage_shared_pages", wraps=packed_sparse.stage_shared_pages
        ) as stage:
            backend.forward(
                infer_state=infer,
                att_metadata=md,
                att_inputs=inputs(q=q, pool=(pool, compressed), params=params),
                out=out,
            )
        assert stage.call_count == 2
        expected = reference(q=q, decoded=decoded, extra_decoded=extra, params=params, heads=heads)
        torch.testing.assert_close(actual=out, expected=expected, rtol=0.02, atol=0.002)


@CUDA
@HOPPER
def test_c128_topk_compacts_selected_indices_without_shared_history():
    # 模拟逐层 TopK 的输出，首列和中间都可能有 -1，不能按全量历史的前缀读取。
    q, pool, decoded, extra_decoded, params = attention_case(heads=16, ratio=128)
    params["extra_indices"][:, :, ::3] = -1
    config = NVFP4CxSWAAttConfig(
        16, 512, params["softmax_scale"], q.dtype, compress_ratio=128, index_topk=128, has_sinks=True
    )
    backend = NVFP4CxSWADecodeBackend(
        role="main", microbatch_index=0, att_config=config, build_info=build_info(page_size=256)
    )
    infer = make_runtime(backend)
    out = backend.forward(infer, backend.create_att_metadata(infer), inputs(q, pool, params), torch.empty_like(q))
    expected = reference(q, decoded, extra_decoded, params, heads=16)
    torch.testing.assert_close(out, expected, rtol=0.02, atol=0.002)


@CUDA
@pytest.mark.parametrize(argnames="ratio", argvalues=[0, 4, 128])
@HOPPER
def test_two_microbatch_graphs_replay_serially_with_shared_scratch(ratio: int):
    from lightllm.common.basemodel.cuda_graph import CudaGraph

    def make_step(
        backend: NVFP4CxSWAPrefillBackend | NVFP4CxSWADecodeBackend,
        params: dict[str, torch.Tensor | int | float | None],
    ):
        step = DeepseekV4InferStateInfo()
        step.attention_backend_manager = manager
        step.input_ids = torch.zeros(5, dtype=torch.int64, device="cuda")
        step.att_metadata = {backend.att_config: metadata_for(backend=backend, infer=step, params=params)}
        return step

    cases = []
    for slot in range(2):
        q, pool, decoded, extra_decoded, params = attention_case(heads=16, ratio=ratio)
        backend = make_backend(heads=q.shape[1], ratio=ratio, backend_type=NVFP4CxSWADecodeBackend, microbatch=slot)
        if slot == 0:
            manager = make_runtime(backend=backend).attention_backend_manager

        def run(
            steps: tuple[InferStateInfo, ...],
            backend: NVFP4CxSWAPrefillBackend | NVFP4CxSWADecodeBackend = backend,
            q: torch.Tensor = q,
            pool: tuple[torch.Tensor, torch.Tensor | None] = pool,
            params: dict[str, torch.Tensor | int | float | None] = params,
        ):
            step = steps[0]
            return (
                backend.forward(
                    infer_state=step,
                    att_metadata=step.att_metadata[backend.att_config],
                    att_inputs=inputs(q=q, pool=pool, params=params),
                    out=torch.empty_like(q),
                ),
            )

        graph = CudaGraph(
            batch_step_size_before_split=5,
            split_batch_size=5,
            batch_step_size_after_split=5,
            max_batch_size=5,
            max_len_in_batch=16384,
        )
        graph.capture_decode(decode_func=run, infer_states=(make_step(backend=backend, params=params),))
        # Keep the cache allocation alive for the entire CUDA Graph lifetime.
        cases.append((backend, q, decoded, extra_decoded, params, graph, pool))

    for length in (128, 1, 65):
        results = []
        for slot, (backend, q, decoded, extra_decoded, params, graph, _) in enumerate(cases):
            q.normal_()
            params["swa_indices"].random_(0, 256)
            params["swa_lengths"].fill_(length if slot == 0 else 129 - length)
            if ratio:
                params["extra_indices"].random_(0, extra_decoded.shape[0])
                params["extra_lengths"].fill_(length)
                if length == 1:
                    params["extra_indices"][0].fill_(-1)
            # Production prepares fresh metadata outside capture and copies it on replay.
            results.append(graph.replay(infer_states=(make_step(backend=backend, params=params),))[0])
        for out, (_, q, decoded, extra_decoded, params, _, _) in zip(results, cases):
            torch.testing.assert_close(
                actual=out[:, :16],
                expected=reference(q=q, decoded=decoded, extra_decoded=extra_decoded, params=params, heads=16),
                rtol=0.02,
                atol=0.003,
            )


@CUDA
def test_fused_swa_nvfp4_bytes_and_runtime_tail_match_independent_encoder():
    from lightllm.models.deepseek_v4.triton_kernel.norm_rope import fused_kv_norm_rope_to_swa
    from unit_tests.models.deepseek_v4.test_kernels import rope_reference

    tokens = 257
    positions = torch.arange(tokens, device="cuda", dtype=torch.int32)
    kv = torch.ones(tokens, 512, dtype=torch.bfloat16, device="cuda")
    kv[0].zero_()
    weight = torch.linspace(-1.5, 1.5, 512, device="cuda").bfloat16()
    weight[:16] = 2.0 ** -10
    weight[16:32] = 4096.0
    angles = torch.arange(tokens, device="cuda")[:, None].float() * torch.linspace(0.001, 0.05, 32, device="cuda")
    cos, sin = angles.cos(), angles.sin()
    values = kv.float() * torch.rsqrt(kv.float().square().mean(-1, keepdim=True) + 1e-6) * weight.float()
    raw = values.clone()
    raw[:, 448:] = rope_reference(x=values, cos=cos, sin=sin, positions=positions).bfloat16().float()
    padded = torch.cat((raw, torch.zeros(384 - tokens, 512, device="cuda")))
    expected, _ = pack_reference(raw=padded, page_tokens=128)
    buffer = torch.full_like(expected, 73)
    runtime = torch.full((2, 128 * 384), 19, dtype=torch.uint8, device="cuda")
    runtime_slots = torch.where(positions >= tokens - 256, positions % 256, -1)
    fused_kv_norm_rope_to_swa(
        kv=kv,
        kv_norm_weight=weight,
        eps=1e-6,
        cos_table=cos,
        sin_table=sin,
        position_ids=positions,
        swa_write_slots=positions,
        swa_kv_buffer=buffer,
        swa_page_token_num=128,
        swa_runtime_write_slots=runtime_slots,
        req_to_swa=runtime,
        kv_quant_mode="nvfp4",
    )
    # Codes, scales and padding are exact. RoPE keeps the existing fused-FMA
    # numerical tolerance; a separate PyTorch rotation can round one BF16 ULP
    # differently. Runtime and prefill copies must still be byte-identical.
    for token in range(tokens):
        page, offset = divmod(token, 128)
        for begin, count in [(offset * 352, 352), (128 * 352 + offset * 32, 32)]:
            actual_bytes = buffer[page, begin : begin + count]
            expected_bytes = expected[page, begin : begin + count]
            exact = 224 if count == 352 else count
            different = torch.nonzero(actual_bytes[:exact] != expected_bytes[:exact]).flatten()
            assert not different.numel(), (
                token,
                begin,
                different.tolist(),
                actual_bytes[different].tolist(),
                expected_bytes[different].tolist(),
            )
            if count == 352:
                torch.testing.assert_close(
                    actual=actual_bytes[224:].view(torch.bfloat16),
                    expected=expected_bytes[224:].view(torch.bfloat16),
                    rtol=0.01,
                    atol=0.02,
                )
            if token >= tokens - 256:
                runtime_page, runtime_offset = divmod(token % 256, 128)
                target = runtime_offset * 352 if count == 352 else 128 * 352 + runtime_offset * 32
                assert torch.equal(runtime[runtime_page, target : target + count], actual_bytes)


@CUDA
@HOPPER
def test_long_hca_history_uses_bounded_staging_and_rebuilds_lengths():
    q, pool, decoded, _, params = attention_case(heads=16, ratio=128, rows=17)
    backend = make_backend(heads=q.shape[1], ratio=128, backend_type=NVFP4CxSWADecodeBackend)
    extra, extra_decoded = pack_reference(
        raw=torch.randn(8192, 512, dtype=torch.bfloat16, device="cuda") * 0.3, page_tokens=2
    )
    params["extra_indices"] = torch.arange(8192, dtype=torch.int32, device="cuda").view(1, 1, -1).expand(17, 1, -1)
    params["extra_lengths"] = torch.full((17,), 8192, dtype=torch.int32, device="cuda")
    infer = make_runtime(backend=backend)
    for length in (8192, 1, 4097):
        params["extra_lengths"].fill_(length)
        step = metadata_for(backend=backend, infer=infer, params=params)
        out = backend.forward(
            infer_state=infer,
            att_metadata=step,
            att_inputs=inputs(q=q, pool=(pool[0], extra), params=params),
            out=torch.empty_like(q),
        )
        torch.testing.assert_close(
            actual=out[:, :16],
            expected=reference(q=q, decoded=decoded, extra_decoded=extra_decoded, params=params, heads=16),
            rtol=0.02,
            atol=0.002,
        )
    assert backend.staged_bytes == 64 * 1024 * 1024


@pytest.mark.parametrize(argnames="dim,rope", argvalues=[(512, 128), (576, 64)])
def test_reject_layout_incompatible_with_fused_qkv(dim: int, rope: int):
    from lightllm.models.deepseek_v4.config import create_attention_config

    cfg = model_config()
    cfg.update(head_dim=dim, qk_rope_head_dim=rope)
    with pytest.raises(ValueError, match="512.*64"):
        create_attention_config(model_config=cfg, model_logical_layer_ids=(0,), kv_type="nvfp4kv")
    with pytest.raises(ValueError, match="512.*64"):
        NVFP4CxSWAAttConfig(
            num_heads=16,
            v_head_dim=dim,
            softmax_scale=0.0625,
            dtype=torch.bfloat16,
            compress_ratio=4,
            has_sinks=True,
            rope_dim=rope,
        )


def test_nvfp4_cx_swa_backends_follow_phase_base_contract_and_checks(monkeypatch: pytest.MonkeyPatch):
    from lightllm.common.attention.backend.backend import DecodeAttentionBackend, PrefillAttentionBackend
    from lightllm.common.attention.backend.backends.cx_swa.utils import (
        check_nvfp4_cx_swa_runtime,
        require_nvfp4_cx_swa_device,
    )

    assert NVFP4CxSWAPrefillBackend.__bases__ == (PrefillAttentionBackend,)
    assert NVFP4CxSWADecodeBackend.__bases__ == (DecodeAttentionBackend,)

    c128_config = NVFP4CxSWAAttConfig(
        num_heads=16,
        v_head_dim=512,
        softmax_scale=512 ** -0.5,
        dtype=torch.bfloat16,
        compress_ratio=128,
        has_sinks=True,
    )
    NVFP4CxSWAPrefillBackend.check_att_config_supported(
        role="main", att_config=c128_config, build_info=build_info(page_size=256, max_seq_len=1048576)
    )
    with pytest.raises(NotImplementedError, match="staged capacity"):
        NVFP4CxSWADecodeBackend.check_att_config_supported(
            role="main", att_config=c128_config, build_info=build_info(page_size=256, max_seq_len=16 * 1024 * 1024)
        )

    monkeypatch.setattr(torch.version, "hip", "6.0.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    with pytest.raises(NotImplementedError, match="Hopper FA3"):
        require_nvfp4_cx_swa_device()

    monkeypatch.setattr(torch.version, "hip", None)
    sgl_fa3 = pytest.importorskip("sgl_kernel.flash_attn")
    monkeypatch.setattr(sgl_fa3, "is_fa3_supported", lambda: True)
    monkeypatch.setattr(sgl_fa3, "flash_attn_with_kvcache", lambda q, k_cache, v_cache: None)
    with pytest.raises(NotImplementedError, match="only_qv"):
        check_nvfp4_cx_swa_runtime(backend=SimpleNamespace(att_config=c128_config))


@CUDA
@HOPPER
@pytest.mark.parametrize(argnames="ratio", argvalues=[0, 4, 128])
def test_inplace_strided_out_and_no_sink_match_reference(ratio: int):
    q, pool, decoded, extra_decoded, params = attention_case(heads=16, ratio=ratio, rows=9)
    config = NVFP4CxSWAAttConfig(
        num_heads=16,
        v_head_dim=512,
        softmax_scale=512 ** -0.5,
        dtype=torch.bfloat16,
        compress_ratio=ratio,
        index_topk=512 if ratio == 4 else None,
        has_sinks=False,
    )
    backend = NVFP4CxSWAPrefillBackend(
        role="main", microbatch_index=0, att_config=config, build_info=build_info(page_size=256)
    )
    infer = make_runtime(backend=backend)
    params_no_sink = dict(params, attn_sink=None)
    metadata = metadata_for(backend=backend, infer=infer, params=params_no_sink)
    padded_out = torch.full((q.shape[0], 64, 512), 123.0, dtype=torch.bfloat16, device="cuda")
    out_view = padded_out[:, :16]
    returned = backend.forward(
        infer_state=infer,
        att_metadata=metadata,
        att_inputs=inputs(q=q, pool=pool, params=params_no_sink),
        out=out_view,
    )
    assert returned is out_view
    # Unused padded head columns must remain untouched.
    assert (padded_out[:, 16:] == 123.0).all()
    # Reference without sink: empty rows stay 0, nonempty rows use standard softmax.
    expected = []
    for row in range(q.shape[0]):
        chosen = []
        for source, name, length_name in [
            (decoded, "swa_indices", "swa_lengths"),
            (extra_decoded, "extra_indices", "extra_lengths"),
        ]:
            if source is None:
                continue
            index = params[name][row, 0, : int(params[length_name][row])].long()
            chosen.append(source[index[index >= 0]])
        kv = torch.cat(chosen).float()
        if kv.shape[0] == 0:
            expected.append(torch.zeros(16, 512, dtype=q.dtype, device="cuda"))
        else:
            scores = q[row].float() @ kv.T * params["softmax_scale"]
            expected.append((scores.softmax(-1) @ kv).to(q.dtype))
    torch.testing.assert_close(actual=out_view, expected=torch.stack(expected), rtol=0.02, atol=0.002)


@CUDA
def test_nvfp4_large_byte_offsets_above_int32_max():
    from lightllm.common.attention.backend.kernels.mla.packed_sparse import stage_selected_kv
    from lightllm.models.deepseek_v4.triton_kernel.norm_rope import fused_kv_norm_rope_to_swa

    free_bytes, _ = torch.cuda.mem_get_info()
    # Need ~2.3 GiB for a > 2 GiB backing buffer plus working overhead.
    if free_bytes < 4 * 1024 ** 3:
        pytest.skip("requires at least 4 GiB free GPU memory for >2 GiB int64 offset test")
    page_tokens = 128
    page_bytes = page_tokens * 384  # 49152
    # 45000 pages * 49152 bytes = 2,211,840,000 > INT32_MAX (2,147,483,647).
    num_pages = 45000
    target_page = num_pages - 1
    target_slot = target_page * page_tokens + 7
    buf = torch.zeros((num_pages, page_bytes), dtype=torch.uint8, device="cuda")
    kv = torch.randn(1, 512, dtype=torch.bfloat16, device="cuda") * 0.5
    weight = torch.ones(512, dtype=torch.bfloat16, device="cuda")
    cos = torch.ones(8, 32, device="cuda")
    sin = torch.zeros(8, 32, device="cuda")
    pos = torch.tensor([3], dtype=torch.int32, device="cuda")
    slots = torch.tensor([target_slot], dtype=torch.int32, device="cuda")
    fused_kv_norm_rope_to_swa(
        kv=kv,
        kv_norm_weight=weight,
        eps=1e-6,
        cos_table=cos,
        sin_table=sin,
        position_ids=pos,
        swa_write_slots=slots,
        swa_kv_buffer=buf,
        swa_page_token_num=page_tokens,
        kv_quant_mode="nvfp4",
    )
    # Reference encoded on a 1-page buffer at slot 7 must match byte-for-byte.
    ref_buf = torch.zeros((1, page_bytes), dtype=torch.uint8, device="cuda")
    fused_kv_norm_rope_to_swa(
        kv=kv,
        kv_norm_weight=weight,
        eps=1e-6,
        cos_table=cos,
        sin_table=sin,
        position_ids=pos,
        swa_write_slots=torch.tensor([7], dtype=torch.int32, device="cuda"),
        swa_kv_buffer=ref_buf,
        swa_page_token_num=page_tokens,
        kv_quant_mode="nvfp4",
    )
    assert torch.equal(buf[target_page], ref_buf[0])
    # Now gather back from >2 GiB offset via stage_selected_kv and compare to 1-page gather.
    staged_hi = torch.empty((1, 1, 512), dtype=torch.bfloat16, device="cuda")
    staged_lo = torch.empty((1, 1, 512), dtype=torch.bfloat16, device="cuda")
    counts = torch.tensor([1], dtype=torch.int32, device="cuda")
    stage_selected_kv(
        first=buf,
        extra=None,
        indices=slots.view(1, 1),
        extra_indices=None,
        lengths=counts,
        extra_lengths=None,
        selected=None,
        counts=counts,
        staged=staged_hi,
        begin=0,
        count=1,
        first_page=page_tokens,
        extra_page=1,
        rope_dim=64,
    )
    stage_selected_kv(
        first=ref_buf,
        extra=None,
        indices=torch.tensor([[7]], dtype=torch.int32, device="cuda"),
        extra_indices=None,
        lengths=counts,
        extra_lengths=None,
        selected=None,
        counts=counts,
        staged=staged_lo,
        begin=0,
        count=1,
        first_page=page_tokens,
        extra_page=1,
        rope_dim=64,
    )
    assert torch.equal(staged_hi, staged_lo)
    del buf


@CUDA
def test_packed_sparse_dynamic_pool_sizes_do_not_recompile(monkeypatch: pytest.MonkeyPatch):
    import triton
    from lightllm.common.attention.backend.kernels.mla import packed_sparse

    def run_stage(num_first_pages: int, num_extra_pages: int) -> None:
        first = torch.zeros((num_first_pages, 128 * 384), dtype=torch.uint8, device="cuda")
        extra = torch.zeros((num_extra_pages, 64 * 384), dtype=torch.uint8, device="cuda")
        indices = torch.zeros((4, 128), dtype=torch.int32, device="cuda")
        extra_indices = torch.zeros((4, 512), dtype=torch.int32, device="cuda")
        lengths = torch.full((4,), 16, dtype=torch.int32, device="cuda")
        extra_lengths = torch.full((4,), 32, dtype=torch.int32, device="cuda")
        selected = torch.empty(4 * 640, dtype=torch.int32, device="cuda")
        counts = torch.empty(4, dtype=torch.int32, device="cuda")
        staged = torch.empty((4 * 640, 1, 512), dtype=torch.bfloat16, device="cuda")
        packed_sparse.stage_selected_kv(
            first=first,
            extra=extra,
            indices=indices,
            extra_indices=extra_indices,
            lengths=lengths,
            extra_lengths=extra_lengths,
            selected=selected,
            counts=counts,
            staged=staged,
            begin=0,
            count=4,
            first_page=128,
            extra_page=64,
            rope_dim=64,
        )

    # Warm up once, then verify varying pool sizes trigger zero JIT cache misses.
    run_stage(num_first_pages=4, num_extra_pages=6)
    misses: list[str] = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda *args, **kwargs: misses.append(kwargs["repr"]))
    for num_first_pages, num_extra_pages in [(11, 19), (23, 37), (16, 32)]:
        run_stage(num_first_pages=num_first_pages, num_extra_pages=num_extra_pages)
    assert not misses, f"unexpected Triton recompilations for varying pool sizes: {misses}"
