"""FlashInfer GQA operating directly on NVFP4 page views."""

import inspect

import torch

from ..gqa_noquant.flashinfer_decode import FlashInferGQADecodeBackend
from ..gqa_noquant.flashinfer_prefill import FlashInferGQAPrefillBackend
from ..gqa_noquant.utils import check_flashinfer_gqa_config
from . import NVFP4DeviceBackend


def nvfp4_paged_views(k, v, page_size, head_dim):
    """Expose packed K/V and their E4M3 scales without copying the cache."""
    k = k.view(-1, page_size, k.shape[1], k.shape[2])
    v = v.view(-1, page_size, v.shape[1], v.shape[2])
    half_dim = head_dim // 2
    return (
        (k[..., :half_dim], v[..., :half_dim]),
        (k[..., half_dim:].view(torch.float8_e4m3fn), v[..., half_dim:].view(torch.float8_e4m3fn)),
    )


class _NVFP4FlashInfer(NVFP4DeviceBackend):
    def __init__(self, role, microbatch_index, att_config, build_info):
        super().__init__(role=role, microbatch_index=microbatch_index, att_config=att_config, build_info=build_info)
        self._dtypes["kv_data_type"] = torch.uint8

    @classmethod
    def check_att_config_supported(cls, role, att_config, build_info):
        check_flashinfer_gqa_config(att_config=att_config)
        if att_config.head_dim not in (128, 256):
            raise NotImplementedError("NVFP4 FlashInfer requires head_dim 128 or 256")

    @classmethod
    def check_runtime_available(cls, role, att_config, build_info):
        import flashinfer

        if torch.cuda.get_device_capability() == (10, 7):
            raise NotImplementedError("NVFP4 FlashInfer is unavailable on this GPU")
        wrapper_type = (
            flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper
            if cls.is_decode
            else flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper
        )
        if "kv_cache_sf" not in inspect.signature(wrapper_type.run).parameters:
            raise NotImplementedError("NVFP4 FlashInfer requires KV scale support")
        device = "cuda"
        page_size = build_info.page_size
        q = torch.zeros(1, att_config.num_heads, att_config.head_dim, dtype=att_config.dtype, device=device)
        row = torch.zeros(
            page_size, att_config.num_kv_heads, att_config.head_dim * 9 // 16, dtype=torch.uint8, device=device
        )
        row[..., att_config.head_dim // 2 :] = 0x38  # E4M3 representation of 1.
        starts = torch.tensor([0, 1], dtype=torch.int32, device=device)
        pages = torch.zeros(1, dtype=torch.int32, device=device)
        last = torch.full((1,), page_size, dtype=torch.int32, device=device)
        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        dims = (att_config.num_heads, att_config.num_kv_heads, att_config.head_dim, page_size)
        if cls.is_decode:
            wrapper = wrapper_type(workspace, "NHD", use_tensor_cores=True)
            wrapper.plan(starts, pages, last, *dims, q_data_type=att_config.dtype, kv_data_type=torch.uint8)
        else:
            wrapper = wrapper_type(workspace, "NHD")
            wrapper.plan(
                starts, starts, pages, last, *dims, causal=True, q_data_type=att_config.dtype, kv_data_type=torch.uint8
            )
        cache, scales = nvfp4_paged_views(row, row, page_size, att_config.head_dim)
        out = wrapper.run(q, cache, kv_cache_sf=scales)
        if not torch.isfinite(out).all():
            raise RuntimeError("FlashInfer NVFP4 runtime check returned a non-finite value")

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        cache, scales = nvfp4_paged_views(
            att_inputs.k_cache,
            att_inputs.v_cache,
            att_metadata.infer_page_size,
            self.att_config.head_dim,
        )
        att_metadata.wrapper.run(att_inputs.q, cache, kv_cache_sf=scales, out=out)
        return out


class NVFP4FlashInferPrefillBackend(_NVFP4FlashInfer, FlashInferGQAPrefillBackend):
    is_decode = False


class NVFP4FlashInferDecodeBackend(_NVFP4FlashInfer, FlashInferGQADecodeBackend):
    is_decode = True

    @classmethod
    def check_att_config_supported(cls, role, att_config, build_info):
        super().check_att_config_supported(role, att_config, build_info)
        if build_info.max_decode_rows_per_request != 1:
            raise NotImplementedError("NVFP4 FlashInfer decode supports one query per request")
