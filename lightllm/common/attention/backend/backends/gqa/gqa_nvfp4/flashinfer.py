"""FlashInfer GQA operating directly on NVFP4 page views."""

from typing import TYPE_CHECKING
import inspect
from collections.abc import Callable

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo, DecodeAttentionBackend
from . import NVFP4AttConfig
from ..gqa_noquant import GQAAttInputs

from ..gqa_noquant.flashinfer_decode import FlashInferGQADecodeBackend, FlashInferGQADecodeMetadata
from ..gqa_noquant.flashinfer_prefill import FlashInferGQAPrefillBackend, FlashInferGQAPrefillMetadata
from ..gqa_noquant.utils import check_flashinfer_gqa_config
from . import NVFP4DeviceBackend

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


def nvfp4_paged_views(k: torch.Tensor, v: torch.Tensor, page_size: int, head_dim: int):
    """Expose packed K/V and their E4M3 scales without copying the cache."""
    k = k.view(-1, page_size, k.shape[1], k.shape[2])
    v = v.view(-1, page_size, v.shape[1], v.shape[2])
    half_dim = head_dim // 2
    return (
        (k[..., :half_dim], v[..., :half_dim]),
        (k[..., half_dim:].view(torch.float8_e4m3fn), v[..., half_dim:].view(torch.float8_e4m3fn)),
    )


class NVFP4FlashInferBase(NVFP4DeviceBackend):
    def __init__(self, role: str, microbatch_index: int, att_config: NVFP4AttConfig, build_info: AttentionBuildInfo):
        if torch.cuda.get_device_capability() == (10, 7):
            raise NotImplementedError("NVFP4 FlashInfer is unavailable on this GPU")
        super().__init__(role=role, microbatch_index=microbatch_index, att_config=att_config, build_info=build_info)
        self._dtypes["kv_data_type"] = torch.uint8

    @classmethod
    def check_att_config_supported(cls, role: str, att_config: NVFP4AttConfig, build_info: AttentionBuildInfo):
        check_flashinfer_gqa_config(att_config=att_config)
        if att_config.head_dim not in (128, 256):
            raise NotImplementedError("NVFP4 FlashInfer requires head_dim 128 or 256")

    @classmethod
    def check_runtime_available(cls, role: str, att_config: NVFP4AttConfig, build_info: AttentionBuildInfo):
        from ... import configure_flashinfer_jit_arch

        configure_flashinfer_jit_arch()
        import flashinfer

        decode = issubclass(cls, DecodeAttentionBackend)
        wrapper_type = (
            flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper
            if decode
            else flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper
        )
        if "kv_cache_sf" not in inspect.signature(wrapper_type.run).parameters:
            raise NotImplementedError("NVFP4 FlashInfer requires KV scale support")
        device = "cuda"
        page_size = cls(role=role, microbatch_index=0, att_config=att_config, build_info=build_info).infer_page_size
        q = torch.zeros(1, att_config.num_heads, att_config.head_dim, dtype=att_config.dtype, device=device)
        row = torch.zeros(
            page_size, att_config.num_kv_heads, att_config.head_dim * 9 // 16, dtype=torch.uint8, device=device
        )
        # Each E2M1 nibble is +1. With a scale of 0.5 every output must be 0.5.
        row[..., : att_config.head_dim // 2] = 0x22
        row[..., att_config.head_dim // 2 :] = 0x30
        starts = torch.tensor([0, 1], dtype=torch.int32, device=device)
        pages = torch.zeros(1, dtype=torch.int32, device=device)
        last = torch.full((1,), page_size, dtype=torch.int32, device=device)
        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        if decode:
            wrapper = wrapper_type(float_workspace_buffer=workspace, kv_layout="NHD", use_tensor_cores=True)
            wrapper.plan(
                indptr=starts,
                indices=pages,
                last_page_len=last,
                num_qo_heads=att_config.num_heads,
                num_kv_heads=att_config.num_kv_heads,
                head_dim=att_config.head_dim,
                page_size=page_size,
                q_data_type=att_config.dtype,
                kv_data_type=torch.uint8,
            )
        else:
            wrapper = wrapper_type(float_workspace_buffer=workspace, kv_layout="NHD")
            wrapper.plan(
                qo_indptr=starts,
                paged_kv_indptr=starts,
                paged_kv_indices=pages,
                paged_kv_last_page_len=last,
                num_qo_heads=att_config.num_heads,
                num_kv_heads=att_config.num_kv_heads,
                head_dim_qk=att_config.head_dim,
                page_size=page_size,
                causal=True,
                q_data_type=att_config.dtype,
                kv_data_type=torch.uint8,
            )
        cache, scales = nvfp4_paged_views(k=row, v=row, page_size=page_size, head_dim=att_config.head_dim)
        out = wrapper.run(q=q, paged_kv_cache=cache, kv_cache_sf=scales)
        if not torch.allclose(out, torch.full_like(out, 0.5), atol=0.004, rtol=0):
            raise RuntimeError("FlashInfer NVFP4 runtime check failed to apply the KV scales")

    def forward(
        self,
        infer_state: "InferStateInfo",
        att_metadata: FlashInferGQADecodeMetadata | FlashInferGQAPrefillMetadata,
        att_inputs: GQAAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ):
        cache, scales = nvfp4_paged_views(
            k=att_inputs.k_cache,
            v=att_inputs.v_cache,
            page_size=att_metadata.infer_page_size,
            head_dim=self.att_config.head_dim,
        )
        att_metadata.wrapper.run(q=att_inputs.q, paged_kv_cache=cache, kv_cache_sf=scales, out=out)
        return out


class NVFP4FlashInferPrefillBackend(NVFP4FlashInferBase, FlashInferGQAPrefillBackend):
    """FlashInfer reads NVFP4 pages and per-block scales directly."""


class NVFP4FlashInferDecodeBackend(NVFP4FlashInferBase, FlashInferGQADecodeBackend):
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: NVFP4AttConfig, build_info: AttentionBuildInfo):
        super().check_att_config_supported(role=role, att_config=att_config, build_info=build_info)
        if build_info.max_decode_rows_per_request != 1:
            raise NotImplementedError("NVFP4 FlashInfer decode supports one query per request")
