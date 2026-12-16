import dataclasses
import inspect
import os
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import triton
try:
    import flash_mla as flashmla
except ImportError:
    flashmla = None


def _check_flashmla_supports_out(module) -> bool:
    if module is None:
        return False
    try:
        return "out" in inspect.signature(module.flash_mla_with_kvcache).parameters
    except (TypeError, ValueError, AttributeError):
        return False


_FLASHMLA_SUPPORTS_OUT = _check_flashmla_supports_out(flashmla)
PREFILL_SWA_1L_SCRATCH_ENV = "LIGHTLLM_PREFILL_SWA_1L_SCRATCH"
_FLASHMLA_SM90_MAX_SAFE_Q_ROWS = 11_520
_FLASHMLA_Q_SLICE_ROWS = 8_192


def is_prefill_swa_1l_scratch_enabled() -> bool:
    raw = os.getenv(PREFILL_SWA_1L_SCRATCH_ENV, "0").strip().lower()
    return raw in ("1", "true", "yes", "on")

from lightllm.common.attention_state.bounded_att import FP8E8M0SlidingWindowState
from lightllm.common.attention_state.full_att.compressed_att.compressed_att_state import CompressedAttentionState

from ..base_att import AttControl, BaseAttBackend, BaseDecodeAttState, BasePrefillAttState

if TYPE_CHECKING:
    from .compact_prefill import CompactPrefill
    from flash_mla.flash_mla_interface import FlashMLASchedMeta
    from lightllm.common.basemodel.infer_struct import InferStateInfo


class DeepseekV4FlashMlaFp8SparseAttBackend(BaseAttBackend):
    """FlashMLA layouts and operator workspace; forward states own sparse metadata."""

    def __init__(self, model):
        super().__init__(model=model)

        attn_tp_world_size = 1 if getattr(model, "enable_prefill_cp", False) else model.tp_world_size_
        self.tp_q_head_num = model.config["num_attention_heads"] // attn_tp_world_size
        # Sparse FlashMLA uses 64-head tiles; TP can leave fewer local Q heads.
        self.padded_q_head_num = ((self.tp_q_head_num + 63) // 64) * 64
        manager = model.att_state_manager
        role = model.att_state_role
        (swa_state,) = (
            state
            for state in manager.get_bounded_attention_states(role)
            if isinstance(state, FP8E8M0SlidingWindowState)
        )
        self.swa_config = swa_state.config
        self.compressed_configs = {
            state.config.compress_ratio: state.config
            for state in manager.get_full_attention_states(role)
            if isinstance(state, CompressedAttentionState)
        }
        self.layer_compress_ratios = dict.fromkeys(self.swa_config.logical_layer_ids, 0)
        for ratio, config in self.compressed_configs.items():
            for layer_group in config.logical_layer_groups:
                self.layer_compress_ratios.update(dict.fromkeys(layer_group, ratio))
        self.compress_ratios = tuple(dict.fromkeys(self.layer_compress_ratios.values()))

    @classmethod
    def get_swa_prefill_workspace(cls, model, swa_config):
        """由 backend 复用计算临时区；模型在 KV 容量评估前调用，以计入实际显存占用。"""

        page_token_num = swa_config.page_token_size
        max_forward_tokens = max(model.batch_max_tokens, model.max_req_num) + 2 * model.tp_world_size_
        capacity = (
            triton.cdiv(
                max_forward_tokens + model.max_req_num * (swa_config.window_size + 2 * page_token_num), page_token_num
            )
            * page_token_num
        )
        if model.args.run_mode == "decode":
            # D 节点初始化仍会对 HOLD 请求执行一次 prefill；只保留末尾的 HOLD 页，
            # 不为普通请求预留长 prefill 临时区，实际请求的前缀由 P 节点传入。
            capacity = 0
        regions = 1 + int(model.args.enable_prefill_microbatch_overlap)
        # 每个 microbatch 使用独立临时区；最后一页留给 HOLD 请求。
        token_num = regions * capacity + page_token_num
        # 物理行宽由 SWA 原子配置给出，backend 仅决定 workspace 的 token 容量。
        slot_bytes = swa_config.get_packed_kv_bytes(page_token_num) // page_token_num
        use_1l_scratch = (
            is_prefill_swa_1l_scratch_enabled()
            and model.args.run_mode == "prefill"
            and not model.args.enable_prefill_microbatch_overlap
            and not getattr(model.args, "enable_prefill_cudagraph", False)
            and len(swa_config.logical_layer_ids) > 1
        )
        layer_count = 1 if use_1l_scratch else len(swa_config.logical_layer_ids)
        buffer = cls.get_gpu_workspace_buffer(
            key_name=f"deepseek_v4_swa_prefill_{model.att_state_role}",
            workspace_size=layer_count * token_num * slot_bytes,
            dtype=torch.uint8,
        )
        return buffer.view(layer_count, token_num, slot_bytes), capacity

    def get_att_input_params(self, infer_state, logical_layer_id: int):
        state = infer_state.swa_state
        swa_buffer = state.get_layer_view(logical_layer_id=logical_layer_id)
        config = state.config
        packed_page_bytes = config.get_packed_kv_bytes(config.page_token_size)
        swa = swa_buffer.view(-1, packed_page_bytes)
        ratio = self.layer_compress_ratios[logical_layer_id]
        compressed_kv = infer_state.get_compressed_kv_view(logical_layer_id=logical_layer_id).kv if ratio else None
        if infer_state.is_prefill:
            prefill_state = infer_state.prefill_att_state
            storage_layer = config.logical_layer_ids.index(logical_layer_id)
            if prefill_state.swa_buffer.shape[0] == 1 and len(config.logical_layer_ids) > 1:
                # Stage this layer's SWA prefix into scratch[0] on its first access (before fused KV write).
                # Note: on a mixed DP step, the *parent* encoder state has decoder_is_dummy=True while
                # running real encoder layers 0..19 (with dsv4_swa_runtime_write_slots set to a Tensor).
                # Only the shallow-copied 1-row HOLD decoder child sets dsv4_swa_runtime_write_slots=None.
                is_dummy_decoder_child = (
                    getattr(infer_state, "decoder_is_dummy", False)
                    and getattr(infer_state, "dsv4_swa_runtime_write_slots", "set") is None
                )
                if prefill_state._lazy_staged_layer != storage_layer:
                    if not is_dummy_decoder_child and prefill_state._lazy_swa_state is not None:
                        from lightllm.models.deepseek_v4.triton_kernel.swa_cache import (
                            copy_swa_prefix_layer_to_workspace,
                        )

                        copy_swa_prefix_layer_to_workspace(
                            swa_state=prefill_state._lazy_swa_state,
                            prefill_state=prefill_state,
                            storage_layer=storage_layer,
                            b_req_idx=prefill_state._lazy_b_req_idx,
                            b_ready_cache_len=prefill_state._lazy_b_ready_cache_len,
                        )
                    prefill_state._lazy_staged_layer = storage_layer
                swa = prefill_state.swa_buffer[0].view(-1, packed_page_bytes)
            else:
                swa = prefill_state.swa_buffer[storage_layer].view(-1, packed_page_bytes)
        return swa, compressed_kv

    def _flashmla_att(
        self,
        q: torch.Tensor,
        packed_kv: Tuple[torch.Tensor, Optional[torch.Tensor]],
        nsa_dict: dict,
        sched_meta: "FlashMLASchedMeta",
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Attend to SWA plus optional compressed KV and return all padded Q heads."""
        swa_packed, compressed_packed = packed_kv
        # 原子配置提供计算视图；backend 不再计算编码字节数或解释压缩块布局。
        compressed_cache = None
        if compressed_packed is not None:
            config = self.compressed_configs[nsa_dict["compress_ratio"]]
            compressed_cache = config.get_attention_view(packed_kv=compressed_packed)
        swa_cache = self.swa_config.get_attention_view(packed_kv=swa_packed)

        if (
            q.shape[0] > _FLASHMLA_SM90_MAX_SAFE_Q_ROWS
            and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        ):
            # SM90 FlashMLA sparse scheduler smem caps single-call Q rows at 11,622; slice eager prefill safely.
            target_out = (
                out
                if out is not None
                else torch.empty((q.shape[0], q.shape[1], nsa_dict["head_dim_v"]), dtype=q.dtype, device=q.device)
            )
            extra_indices = nsa_dict.get("extra_indices")
            extra_lengths = nsa_dict.get("extra_lengths")
            for start in range(0, q.shape[0], _FLASHMLA_Q_SLICE_ROWS):
                end = min(start + _FLASHMLA_Q_SLICE_ROWS, q.shape[0])
                slice_meta = flashmla.get_mla_metadata()[0]
                slice_dict = {
                    **nsa_dict,
                    "swa_indices": nsa_dict["swa_indices"][start:end],
                    "swa_lengths": nsa_dict["swa_lengths"][start:end],
                    "extra_indices": extra_indices[start:end] if extra_indices is not None else None,
                    "extra_lengths": extra_lengths[start:end] if extra_lengths is not None else None,
                }
                self._flashmla_att(
                    q[start:end],
                    packed_kv,
                    slice_dict,
                    slice_meta,
                    out=target_out[start:end],
                )
            return target_out

        kwargs = dict(
            q=q.unsqueeze(1),
            k_cache=swa_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=nsa_dict["head_dim_v"],
            tile_scheduler_metadata=sched_meta,
            num_splits=None,
            softmax_scale=nsa_dict["softmax_scale"],
            causal=False,
            is_fp8_kvcache=True,
            indices=nsa_dict["swa_indices"],
            attn_sink=nsa_dict["attn_sink"],
            topk_length=nsa_dict["swa_lengths"],
            extra_k_cache=compressed_cache,
            extra_indices_in_kvcache=nsa_dict.get("extra_indices"),
            extra_topk_length=nsa_dict.get("extra_lengths"),
        )
        if _FLASHMLA_SUPPORTS_OUT and out is not None:
            kwargs["out"] = out.unsqueeze(1)
            padded_out, _ = flashmla.flash_mla_with_kvcache(**kwargs)
            return padded_out[:, 0]

        padded_out, _ = flashmla.flash_mla_with_kvcache(**kwargs)
        result = padded_out[:, 0]
        if out is not None:
            out.copy_(result)
            return out
        return result

    def create_att_prefill_state(self, infer_state: "InferStateInfo") -> "_PrefillAttState":
        return _PrefillAttState(backend=self)

    def create_att_decode_state(self, infer_state: "InferStateInfo") -> "_DecodeAttState":
        return _DecodeAttState(backend=self)


@dataclasses.dataclass
class _PrefillAttState(BasePrefillAttState):
    _compact: Optional["CompactPrefill"] = None
    sched_meta_by_ratio: dict[int, "FlashMLASchedMeta"] | None = None
    _lazy_swa_state: object | None = None
    _lazy_b_req_idx: Optional[torch.Tensor] = None
    _lazy_b_ready_cache_len: Optional[torch.Tensor] = None
    _lazy_staged_layer: Optional[int] = None

    def prepare_swa_workspace(self, infer_state):
        from lightllm.models.deepseek_v4.triton_kernel.swa_cache import (
            prepare_swa_prefill_workspace,
            prepare_swa_prefill_workspace_offsets,
        )

        swa_state = infer_state.swa_state
        self.swa_buffer, capacity = self.backend.get_swa_prefill_workspace(self.backend.model, swa_state.config)
        self.HOLD_SWA_SLOT = self.swa_buffer.shape[1] - swa_state.config.page_token_size
        self.prefill_token_ranges = torch.zeros(
            (swa_state.request_capacity, 2), dtype=torch.int32, device=self.swa_buffer.device
        )
        self.swa_prefill_workspace_offsets = torch.full(
            (swa_state.request_capacity,), -1, dtype=torch.int32, device=self.swa_buffer.device
        )
        if self.swa_buffer.shape[0] == 1 and len(swa_state.config.logical_layer_ids) > 1:
            prepare_swa_prefill_workspace_offsets(
                swa_state=swa_state,
                prefill_state=self,
                b_req_idx=infer_state.b_req_idx,
                b_ready_cache_len=infer_state.b_ready_cache_len,
                b_seq_len=infer_state.b_seq_len,
                workspace_base=infer_state.microbatch_index * capacity,
            )
            self._lazy_swa_state = swa_state
            self._lazy_b_req_idx = infer_state.b_req_idx
            self._lazy_b_ready_cache_len = infer_state.b_ready_cache_len
            self._lazy_staged_layer = None
        else:
            self._lazy_swa_state = None
            self._lazy_b_req_idx = None
            self._lazy_b_ready_cache_len = None
            self._lazy_staged_layer = None
            prepare_swa_prefill_workspace(
                swa_state=swa_state,
                prefill_state=self,
                b_req_idx=infer_state.b_req_idx,
                b_ready_cache_len=infer_state.b_ready_cache_len,
                b_seq_len=infer_state.b_seq_len,
                workspace_base=infer_state.microbatch_index * capacity,
            )

    def init_state(self):
        self._compact = None
        self.sched_meta_by_ratio = {ratio: flashmla.get_mla_metadata()[0] for ratio in self.backend.compress_ratios}

    def _compact_attention(self, q, k, meta):
        from .compact_prefill import CompactPrefill, unpack_pages

        config = self.backend.compressed_configs[2]
        layer = meta["cp_sparse_layer"]
        group = next(group for group in config.logical_layer_groups if layer in group)
        if layer == group[0]:
            self._compact = None
        if (
            q.shape[1:] != (64, 512)
            or q.dtype != torch.bfloat16
            or not hasattr(flashmla, "flash_mla_sparse_fwd")
            or torch.cuda.is_current_stream_capturing()
            or torch.cuda.get_device_capability(q.device) != (9, 0)
        ):
            return None
        swa = self.backend.swa_config.get_attention_view(k[0])
        extra = config.get_attention_view(k[1])
        if swa.shape[1:] != (128, 1, 584) or extra.shape[1:] != (64, 1, 584):
            return None
        if layer == group[0]:
            self._compact = CompactPrefill.prepare(swa, extra, meta)
        plan = self._compact
        if layer == group[-1]:
            self._compact = None
        if plan is None or plan.source != extra.data_ptr() or plan.selection is not meta["extra_indices"]:
            return None
        # Compressed KV is shared across this group, but SWA is rewritten every layer.
        unpack_pages(swa, plan.swa_pages, plan.kv[: plan.swa_rows])
        if not getattr(self.backend, "_compact_logged", False):
            from lightllm.utils.log_utils import init_logger

            init_logger(__name__).info(f"CP sparse prefill active: layer={layer}, q={q.shape[0]}, kv={plan.kv.shape[0]}")
            self.backend._compact_logged = True
        return flashmla.flash_mla_sparse_fwd(
            q, plan.kv, plan.indices, meta["softmax_scale"], attn_sink=meta["attn_sink"]
        )[0]

    def prefill_att(
        self,
        q: torch.Tensor,
        k: Tuple[torch.Tensor, Optional[torch.Tensor]],
        v: torch.Tensor,
        att_control: AttControl = AttControl(),
        alloc_func=torch.empty,
        *,
        out: torch.Tensor = None,
    ) -> torch.Tensor:
        nsa_dict = att_control.nsa_prefill_dict
        if "cp_sparse_layer" in nsa_dict:
            result = self._compact_attention(q, k, nsa_dict)
            if result is not None:
                if out is not None:
                    result = out.copy_(result)
                return result[:, : self.backend.tp_q_head_num]
        if out is None and _FLASHMLA_SUPPORTS_OUT:
            out = alloc_func((q.shape[0], q.shape[1], nsa_dict["head_dim_v"]), dtype=q.dtype, device=q.device)

        padded_out = self.backend._flashmla_att(
            q,
            k,
            nsa_dict,
            self.sched_meta_by_ratio[nsa_dict["compress_ratio"]],
            out=out,
        )
        return padded_out[:, : self.backend.tp_q_head_num]


@dataclasses.dataclass
class _DecodeAttState(BaseDecodeAttState):
    sched_meta_by_ratio: dict[int, "FlashMLASchedMeta"] | None = None
    capture_sched_meta_by_ratio: dict[int, "FlashMLASchedMeta"] | None = None

    def init_state(self):
        self.sched_meta_by_ratio = {ratio: flashmla.get_mla_metadata()[0] for ratio in self.backend.compress_ratios}
        # Keep capture metadata untouched by warmup so its GPU planning kernels enter the graph.
        self.capture_sched_meta_by_ratio = {
            ratio: flashmla.get_mla_metadata()[0] for ratio in self.backend.compress_ratios
        }

    def decode_att(
        self,
        q: torch.Tensor,
        k: Tuple[torch.Tensor, Optional[torch.Tensor]],
        v: torch.Tensor,
        att_control: AttControl = AttControl(),
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        nsa_dict = att_control.nsa_decode_dict
        sched_meta_by_ratio = (
            self.capture_sched_meta_by_ratio if torch.cuda.is_current_stream_capturing() else self.sched_meta_by_ratio
        )
        out = (
            alloc_func((q.shape[0], q.shape[1], nsa_dict["head_dim_v"]), dtype=q.dtype, device=q.device)
            if _FLASHMLA_SUPPORTS_OUT
            else None
        )
        padded_out = self.backend._flashmla_att(
            q,
            k,
            nsa_dict,
            sched_meta_by_ratio[nsa_dict["compress_ratio"]],
            out=out,
        )
        return padded_out[:, : self.backend.tp_q_head_num]


DSV4_NSA_BACKENDS = {
    "fp8kv_dsa": {
        "flashmla_sparse": "nsa.dsv4_fp8_flashmla_sparse:DeepseekV4FlashMlaFp8SparseAttBackend",
    },
    "fp4kv_dsa": {
        "flashmla_sparse": "nsa.dsv4_fp8_flashmla_sparse:DeepseekV4FlashMlaFp8SparseAttBackend",
    },
}
