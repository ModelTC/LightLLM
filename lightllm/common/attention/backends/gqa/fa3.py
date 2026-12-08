"""FA3 GQA over the paged cache, unquantized or with a per-head FP8 cache.

Decode groups the rows of one speculative request into one attention request; FA3 MLA decode reuses
that grouping through build_fa3_decode_metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
import triton

from lightllm.common.attention.backend import (
    AttentionBackend,
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from lightllm.common.basemodel.infer_struct import GraphMode
from lightllm.utils.envs_utils import enable_env_vars
from lightllm.utils.log_utils import init_logger
from . import GQAAttConfig, GQAAttInputs, GQAKVScales

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo

logger = init_logger(__name__)


@dataclass(frozen=True)
class FA3GQAPrefillMetadata:
    """Paged-cache metadata for packed prefill queries, one page-table row per request.

    page_table[i, j] is the physical page holding request i's tokens
    [j * page_size, (j + 1) * page_size). cu_seqlens_q/cu_seqlens_k are the int32 cumulative
    query and kv offsets that place each request's new keys in the paged cache.
    """

    page_table: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    page_size: int
    # Per query token: exclusive end of its image span, 0 for text.
    b_image_token_end: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class FA3DecodeMetadata:
    """Paged-cache metadata for decode, one page-table row per attention request.

    With speculative decoding an attention request groups the query rows of one logical
    request; cu_seqlens_q gives the int32 query offsets and cache_seqlens each request's kv
    length. max_seqlen_k is this step's actual maximum, only a kernel-config hint.
    """

    page_table: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    page_size: int


# 设为 1 / TRUE / ON 时，FA3 与 CPU cache 搬运在 GPU 上互相等待。
FA3_CPU_CACHE_SYNC = enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")


def build_fa3_decode_metadata(backend: AttentionBackend, infer_state: InferStateInfo) -> FA3DecodeMetadata:
    """Group query rows into attention requests and fill their page-table rows.

    The constructor set page_size. The page table is this microbatch's cut of the reused buffer.
    A CUDA graph step uses a page table as wide as the graph capacity. Length tensors are this step's
    values; replay copies them into the metadata the graph captured.
    """
    from lightllm.common.basemodel.triton_kernel.fa3_utils import page_table_copy

    page_size = backend.page_size
    cu_seqlens_q, cu_seqlens_k, cache_seqlens, att_req_idx = _group_rows(backend, infer_state)
    rows = att_req_idx.shape[0]
    if infer_state.graph_mode is not GraphMode.EAGER:
        width = backend.graph_max_kv_seq_len
        if width is None:
            raise ValueError(f"a {infer_state.graph_mode.value} step needs the CUDA graph kv length capacity")
    else:
        width = infer_state.max_kv_seq_len
    if rows > backend.max_decode_rows:
        raise RuntimeError(f"FA3 attention batch size {rows} exceeds page-table capacity {backend.max_decode_rows}")
    if width > backend._max_seq_len:
        raise RuntimeError(f"FA3 max KV sequence length {width} exceeds page-table capacity {backend._max_seq_len}")

    buffer = backend.get_page_table(infer_state)
    max_pages = triton.cdiv(width, page_size)
    page_table = buffer[: rows * max_pages].view(rows, max_pages)
    page_table_copy(
        page_table=page_table[:, : triton.cdiv(infer_state.max_kv_seq_len, page_size)],
        req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
        b_req_idx=att_req_idx,
        page_size=page_size,
    )
    return FA3DecodeMetadata(
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=backend.max_decode_rows_per_request,
        max_seqlen_k=infer_state.max_kv_seq_len,
        page_size=page_size,
    )


def fa3_decode_page_table_bytes(backend) -> int:
    """Bytes of one microbatch's int32 page table. The manager sums one cut per instance."""
    # One page table: every decode row, out to the model's maximum sequence length.
    numel = backend.max_decode_rows * triton.cdiv(backend._max_seq_len, backend.page_size)
    return numel * torch.int32.itemsize


def _fa3_decode_page_table(backend, infer_state: InferStateInfo) -> torch.Tensor:
    """This microbatch's int32 page table, cut from the manager's reused buffer."""
    numel = backend.max_decode_rows * triton.cdiv(backend._max_seq_len, backend.page_size)
    flat = infer_state.attention_backend_manager.alloc_reused_bytes(nbytes=numel * torch.int32.itemsize)
    return flat.view(dtype=torch.int32)


def _group_rows(backend: AttentionBackend, infer_state: InferStateInfo):
    """Return int32 query/kv offsets, kv lengths and request slots per attention request."""
    from lightllm.common.basemodel.triton_kernel.gen_prefill_params import (
        gen_cumsum_pad0_tensor,
    )

    rows, batch_size = backend.max_decode_rows_per_request, infer_state.batch_size
    if backend.dynamic_verify:
        from lightllm.common.basemodel.triton_kernel.fa3_utils import (
            build_dynamic_spec_fa3_decode_params,
        )
        from lightllm.common.basemodel.triton_kernel.mtp_utils import (
            build_mtp_shared_group_markers,
        )

        markers = build_mtp_shared_group_markers(
            infer_state.b_req_idx, hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID
        )
        (q_lens, kv_lens, att_req_idx, cache_seqlens,) = build_dynamic_spec_fa3_decode_params(
            b_req_idx=infer_state.b_req_idx,
            b_seq_len=infer_state.b_seq_len,
            b_mark_mtp_shared_group=markers,
            att_batch_size=batch_size,
            hold_req_id=infer_state.req_manager.HOLD_REQUEST_ID,
        )
    elif rows > 1:
        assert batch_size % rows == 0, (
            "FA3 fixed-layout decode requires batch_size to be divisible by the rows per request, "
            f"got batch_size={batch_size}, rows={rows}"
        )
        # The last row of each request sees its longest prefix.
        q_lens = torch.full(
            (batch_size // rows,),
            rows,
            dtype=torch.int32,
            device=infer_state.b_seq_len.device,
        )
        kv_lens = infer_state.b_seq_len[rows - 1 :: rows]
        att_req_idx = infer_state.b_req_idx[rows - 1 :: rows]
        cache_seqlens = kv_lens.contiguous()
    else:
        cu_q, cu_kv = infer_state.b1_cu_q_seq_len, infer_state.b1_cu_kv_seq_len
        return cu_q.int(), cu_kv.int(), infer_state.b_seq_len, infer_state.b_req_idx
    cu_seqlens_q, cu_seqlens_k = gen_cumsum_pad0_tensor(q_lens, kv_lens)
    return cu_seqlens_q.int(), cu_seqlens_k.int(), cache_seqlens, att_req_idx


def _check_gqa_config(att_config: GQAAttConfig) -> None:
    if att_config.dtype not in (torch.float16, torch.bfloat16) or att_config.head_dim > 256:
        raise NotImplementedError(
            f"FA3 GQA supports FP16/BF16 with head_dim <= 256, got {att_config.dtype}, {att_config.head_dim}"
        )
    if att_config.has_alibi:
        raise NotImplementedError("FA3 GQA does not support ALiBi")
    if att_config.kv_quant not in (None, "fp8_per_head"):
        raise NotImplementedError(f"FA3 GQA supports kv_quant None or 'fp8_per_head', got {att_config.kv_quant!r}")
    plain = att_config.sliding_window == (-1, -1) and not att_config.has_sinks
    if att_config.bidirectional_image_spans and (att_config.kv_quant is not None or not plain):
        raise NotImplementedError("FA3 GQA supports bidirectional image spans without KV quantization, window or sinks")
    if att_config.kv_quant is not None and not (plain and att_config.has_default_scale):
        raise NotImplementedError("FA3 GQA with an FP8 cache supports only the default scale without window or sinks")
    if att_config.kv_quant is not None and att_config.dtype != torch.bfloat16:
        # FA3 writes FP8 attention output only as BF16.
        raise NotImplementedError(f"FA3 GQA with an FP8 cache needs a BF16 model, got {att_config.dtype}")


def _check_inputs(att_config: GQAAttConfig, att_inputs: GQAAttInputs) -> None:
    q, scales = att_inputs.q, att_inputs.kv_scales
    assert q.shape[1:] == (att_config.num_heads, att_config.head_dim) and q.dtype == att_config.dtype
    assert att_inputs.k_cache.shape[1:] == (
        att_config.num_kv_heads,
        att_config.head_dim,
    )
    assert (
        att_inputs.sink_logits is not None
    ) == att_config.has_sinks, "sinks must be given exactly when the AttConfig has sinks"
    assert (scales is not None) == (att_config.kv_quant is not None), "kv_scales must be given exactly with kv_quant"
    if scales is not None:
        assert (scales.q_scale is not None) == att_config.has_q_scale


def _paged(cache: torch.Tensor, page_size: int) -> torch.Tensor:
    return cache.view(-1, page_size, cache.shape[1], cache.shape[2])


def _fp8_attention(att_config: GQAAttConfig, att_inputs: GQAAttInputs, att_metadata, out: torch.Tensor) -> None:
    """Quantize q per KV head and run FA3 over the FP8 cache with [requests, kv_heads] descales."""
    from lightllm.common.basemodel.triton_kernel.quantization.q_per_head_fp8_quant import (
        q_per_head_fp8_quant,
        q_per_head_static_fp8_quant,
    )
    from lightllm.utils.sgl_utils import flash_attn_with_kvcache

    kv_heads, scales = att_config.num_kv_heads, att_inputs.kv_scales
    requests = att_metadata.cache_seqlens.shape[0]
    q = att_inputs.q.reshape(att_inputs.q.shape[0], kv_heads, -1)
    if scales.q_scale is None:
        # Without a static scale, quantize each request's queries with their own per-head scale.
        cu_seqlens_q = att_metadata.cu_seqlens_q
        q, q_scale = q_per_head_fp8_quant(
            q=q,
            seq_lens=cu_seqlens_q[1:] - cu_seqlens_q[:-1],
            b1_start_loc=cu_seqlens_q,
        )
    else:
        q = q_per_head_static_fp8_quant(q=q, scales=scales.q_scale)
        q_scale = scales.q_scale.view(1, kv_heads).expand(requests, kv_heads)

    flash_attn_with_kvcache(
        q=q.reshape(-1, att_config.num_heads, att_config.head_dim),
        k_cache=_paged(att_inputs.k_cache, att_metadata.page_size).view(torch.float8_e4m3fn),
        v_cache=_paged(att_inputs.v_cache, att_metadata.page_size).view(torch.float8_e4m3fn),
        q_descale=q_scale.view(requests, kv_heads),
        k_descale=scales.k_scale.view(1, kv_heads).expand(requests, kv_heads),
        v_descale=scales.v_scale.view(1, kv_heads).expand(requests, kv_heads),
        page_table=att_metadata.page_table,
        cache_seqlens=att_metadata.cache_seqlens,
        cu_seqlens_q=att_metadata.cu_seqlens_q,
        cu_seqlens_k_new=att_metadata.cu_seqlens_k,
        max_seqlen_q=att_metadata.max_seqlen_q,
        causal=att_config.causal,
        window_size=(-1, -1),
        softcap=0.0,
        return_softmax_lse=False,
        out=out,
    )


class FA3GQAPrefillBackend(PrefillAttentionBackend[GQAAttConfig, FA3GQAPrefillMetadata, GQAAttInputs]):
    """Supports any scale, causal or non-causal attention, one- or two-sided windows and sinks.

    A per-head FP8 cache (kv_quant='fp8_per_head') supports the default scale without window or
    sinks; q is quantized per KV head with the static q scale, or dynamically per request.
    """

    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: GQAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        if att_config.bidirectional_image_spans:
            from lightllm.utils.neo_fa3_utils import HAS_NEO_FA3, NEO_FA3_INSTALL_HINT

            if not HAS_NEO_FA3:
                raise NotImplementedError(
                    "FA3 bidirectional image spans need FA3 with image_token_end support.\n" + NEO_FA3_INSTALL_HINT
                )
        self.page_size = build_info.page_size
        if att_config.kv_quant is not None:
            # TODO: use the cache's page size once FP8 FA3 supports multi-token pages.
            logger.warning(f"FP8 FA3 temporarily uses page size 1 with model page_size={build_info.page_size}")
            self.page_size = 1

    # --- 属性 ---

    @property
    def requires_cpu_cache_sync(self) -> bool:
        return FA3_CPU_CACHE_SYNC

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FA3GQAPrefillMetadata:
        """Build a fresh page table for the step's requests."""
        from lightllm.common.basemodel.triton_kernel.fa3_utils import page_table_copy

        page_table = torch.empty(
            (
                infer_state.batch_size,
                triton.cdiv(infer_state.max_kv_seq_len, self.page_size),
            ),
            dtype=torch.int32,
            device=infer_state.b_seq_len.device,
        )
        page_table_copy(
            page_table=page_table,
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_req_idx=infer_state.b_req_idx,
            page_size=self.page_size,
        )
        return FA3GQAPrefillMetadata(
            page_table=page_table,
            cache_seqlens=infer_state.b_seq_len,
            cu_seqlens_q=infer_state.b1_cu_q_seq_len.int(),
            cu_seqlens_k=infer_state.b1_cu_kv_seq_len.int(),
            max_seqlen_q=infer_state.max_q_seq_len,
            page_size=self.page_size,
            b_image_token_end=getattr(infer_state, "b_image_token_end", None),
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FA3GQAPrefillMetadata,
        att_inputs: GQAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out with q's shape, dtype and device.

        Cache slots form complete pages and the current queries' KV is already in the cache.
        Q/K/V are read-only; out must not overlap them. FA3 manages its own scratch, so forward
        does not call alloc_func.
        """
        config = self.att_config
        _check_inputs(config, att_inputs)
        if config.kv_quant is not None:
            _fp8_attention(config, att_inputs, att_metadata, out)
            return out

        paged_cache = dict(
            q=att_inputs.q,
            k_cache=_paged(att_inputs.k_cache, att_metadata.page_size),
            v_cache=_paged(att_inputs.v_cache, att_metadata.page_size),
            page_table=att_metadata.page_table,
            cache_seqlens=att_metadata.cache_seqlens,
            cu_seqlens_q=att_metadata.cu_seqlens_q,
            cu_seqlens_k_new=att_metadata.cu_seqlens_k,
            max_seqlen_q=att_metadata.max_seqlen_q,
            softmax_scale=config.softmax_scale,
            causal=config.causal,
            softcap=0.0,
            return_softmax_lse=False,
        )
        if config.bidirectional_image_spans:
            from lightllm.utils.neo_fa3_utils import flash_attn_with_kvcache_neo

            assert att_metadata.b_image_token_end is not None, "bidirectional image spans need b_image_token_end"
            # The Neo FA3 build returns its own output, so copy it into out.
            result = flash_attn_with_kvcache_neo(
                **paged_cache,
                window_size=(-1, -1),
                k_descale=None,
                v_descale=None,
                image_token_end=att_metadata.b_image_token_end,
            )
            out.copy_(result)
        else:
            from lightllm.utils.sgl_utils import flash_attn_with_kvcache

            flash_attn_with_kvcache(
                **paged_cache,
                window_size=config.sliding_window,
                sinks=att_inputs.sink_logits,
                out=out,
            )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        _check_gqa_config(att_config)

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run one request of this AttConfig through FA3 prefill."""
        page_size = 1 if att_config.kv_quant is not None else build_info.page_size
        heads, kv_heads, dim = (
            att_config.num_heads,
            att_config.num_kv_heads,
            att_config.head_dim,
        )
        q = torch.randn(page_size, heads, dim, dtype=att_config.dtype, device="cuda")
        cache_shape = (page_size, kv_heads, dim)
        if att_config.kv_quant is None:
            k_cache = torch.randn(cache_shape, dtype=att_config.dtype, device="cuda")
            v_cache = torch.randn(cache_shape, dtype=att_config.dtype, device="cuda")
        else:
            k_cache = torch.randn(cache_shape, device="cuda").to(torch.float8_e4m3fn)
            v_cache = torch.randn(cache_shape, device="cuda").to(torch.float8_e4m3fn)
        page_table = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
        cache_seqlens = torch.tensor([page_size], dtype=torch.int32, device="cuda")
        cu = torch.tensor([0, page_size], dtype=torch.int32, device="cuda")
        out = torch.empty_like(q)
        sinks = torch.zeros(heads, dtype=att_config.dtype, device="cuda") if att_config.has_sinks else None
        if att_config.kv_quant is not None:
            scales = torch.ones(kv_heads, dtype=torch.float32, device="cuda")
            q_scale = scales if att_config.has_q_scale else None
            _fp8_attention(
                att_config,
                GQAAttInputs(
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    kv_scales=GQAKVScales(k_scale=scales, v_scale=scales, q_scale=q_scale),
                ),
                FA3GQAPrefillMetadata(
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu,
                    cu_seqlens_k=cu,
                    max_seqlen_q=page_size,
                    page_size=page_size,
                ),
                out,
            )
        elif att_config.bidirectional_image_spans:
            from lightllm.utils.neo_fa3_utils import flash_attn_with_kvcache_neo

            result = flash_attn_with_kvcache_neo(
                q=q,
                k_cache=_paged(k_cache, page_size),
                v_cache=_paged(v_cache, page_size),
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu,
                cu_seqlens_k_new=cu,
                max_seqlen_q=page_size,
                softmax_scale=att_config.softmax_scale,
                causal=att_config.causal,
                window_size=(-1, -1),
                softcap=0.0,
                return_softmax_lse=False,
                k_descale=None,
                v_descale=None,
                image_token_end=torch.full((page_size,), page_size, dtype=torch.int32, device="cuda"),
            )
            out.copy_(result)
        else:
            from lightllm.utils.sgl_utils import flash_attn_with_kvcache

            flash_attn_with_kvcache(
                q=q,
                k_cache=_paged(k_cache, page_size),
                v_cache=_paged(v_cache, page_size),
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu,
                cu_seqlens_k_new=cu,
                max_seqlen_q=page_size,
                softmax_scale=att_config.softmax_scale,
                causal=att_config.causal,
                window_size=att_config.sliding_window,
                softcap=0.0,
                return_softmax_lse=False,
                sinks=sinks,
                out=out,
            )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")


class FA3GQADecodeBackend(DecodeAttentionBackend[GQAAttConfig, FA3DecodeMetadata, GQAAttInputs]):
    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: GQAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        self.page_size = build_info.page_size
        self._max_seq_len = build_info.max_seq_len
        self.max_decode_rows = build_info.max_decode_rows
        if att_config.kv_quant is not None:
            # TODO: use the cache's page size once FP8 FA3 supports multi-token pages.
            logger.warning(f"FP8 FA3 temporarily uses page size 1 with model page_size={build_info.page_size}")
            self.page_size = 1
        self.graph_max_kv_seq_len = build_info.graph_max_kv_seq_len
        self.max_decode_rows_per_request = build_info.max_decode_rows_per_request
        self.dynamic_verify = build_info.dynamic_verify

    # --- 属性 ---
    requires_cpu_cache_sync = FA3GQAPrefillBackend.requires_cpu_cache_sync

    # --- 缓冲 ---
    def get_reused_buffer_bytes(self) -> int:
        return fa3_decode_page_table_bytes(self)

    # --- 每步 ---
    def get_page_table(self, infer_state: InferStateInfo) -> torch.Tensor:
        """This microbatch's page table, cut from the reused buffer."""
        return _fa3_decode_page_table(self, infer_state)

    def create_att_metadata(self, infer_state: InferStateInfo) -> FA3DecodeMetadata:
        return build_fa3_decode_metadata(self, infer_state)

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FA3DecodeMetadata,
        att_inputs: GQAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out with q's shape; layout rules match prefill.

        q has one row per batch row; the attention state groups them into attention requests.
        """
        from lightllm.utils.sgl_utils import flash_attn_with_kvcache_autotune

        config = self.att_config
        _check_inputs(config, att_inputs)
        if config.kv_quant is not None:
            _fp8_attention(config, att_inputs, att_metadata, out)
            return out

        flash_attn_with_kvcache_autotune(
            q=att_inputs.q,
            k_cache=_paged(att_inputs.k_cache, att_metadata.page_size),
            v_cache=_paged(att_inputs.v_cache, att_metadata.page_size),
            page_table=att_metadata.page_table,
            cache_seqlens=att_metadata.cache_seqlens,
            cu_seqlens_q=att_metadata.cu_seqlens_q,
            # The KV is already in the cache, so no new K/V segments are appended.
            cu_seqlens_k_new=None,
            max_seqlen_q=att_metadata.max_seqlen_q,
            max_seqlen_k=att_metadata.max_seqlen_k,
            softmax_scale=config.softmax_scale,
            causal=config.causal,
            window_size=config.sliding_window,
            softcap=0.0,
            return_softmax_lse=False,
            sinks=att_inputs.sink_logits,
            out=out,
        )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        _check_gqa_config(att_config)
        if att_config.bidirectional_image_spans:
            raise NotImplementedError("bidirectional image spans apply to prefill only")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run one query row of this AttConfig through FA3 decode."""
        page_size = 1 if att_config.kv_quant is not None else build_info.page_size
        heads, kv_heads, dim = (
            att_config.num_heads,
            att_config.num_kv_heads,
            att_config.head_dim,
        )
        q = torch.randn(1, heads, dim, dtype=att_config.dtype, device="cuda")
        cache_shape = (page_size, kv_heads, dim)
        if att_config.kv_quant is None:
            k_cache = torch.randn(cache_shape, dtype=att_config.dtype, device="cuda")
            v_cache = torch.randn(cache_shape, dtype=att_config.dtype, device="cuda")
        else:
            k_cache = torch.randn(cache_shape, device="cuda").to(torch.float8_e4m3fn)
            v_cache = torch.randn(cache_shape, device="cuda").to(torch.float8_e4m3fn)
        page_table = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
        cache_seqlens = torch.tensor([page_size], dtype=torch.int32, device="cuda")
        cu_q = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        cu_k = torch.tensor([0, page_size], dtype=torch.int32, device="cuda")
        out = torch.empty_like(q)
        sinks = torch.zeros(heads, dtype=att_config.dtype, device="cuda") if att_config.has_sinks else None
        if att_config.kv_quant is not None:
            scales = torch.ones(kv_heads, dtype=torch.float32, device="cuda")
            q_scale = scales if att_config.has_q_scale else None
            _fp8_attention(
                att_config,
                GQAAttInputs(
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    kv_scales=GQAKVScales(k_scale=scales, v_scale=scales, q_scale=q_scale),
                ),
                FA3DecodeMetadata(
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    max_seqlen_q=1,
                    max_seqlen_k=page_size,
                    page_size=page_size,
                ),
                out,
            )
        else:
            from lightllm.utils.sgl_utils import flash_attn_with_kvcache_autotune

            flash_attn_with_kvcache_autotune(
                q=q,
                k_cache=_paged(k_cache, page_size),
                v_cache=_paged(v_cache, page_size),
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_q,
                cu_seqlens_k_new=None,
                max_seqlen_q=1,
                max_seqlen_k=page_size,
                softmax_scale=att_config.softmax_scale,
                causal=att_config.causal,
                window_size=att_config.sliding_window,
                softcap=0.0,
                return_softmax_lse=False,
                sinks=sinks,
                out=out,
            )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
