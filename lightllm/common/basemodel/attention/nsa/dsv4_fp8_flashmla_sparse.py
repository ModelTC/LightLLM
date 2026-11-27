import dataclasses
import functools
import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import triton
from vllm.v1.attention.ops import flashmla

from lightllm.utils.device_utils import is_sm90_gpu

from ..base_att import AttControl, BaseAttBackend, BaseDecodeAttState, BasePrefillAttState

if TYPE_CHECKING:
    from vllm.third_party.flashmla.flash_mla_interface import FlashMLASchedMeta
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@functools.lru_cache(maxsize=1)
def _load_v41_sparse_decode_planner():
    from torch.utils.cpp_extension import load

    source = Path(__file__).parent / "csrc" / "flashmla_v41_sparse_plan.cu"
    cache_key = b"\0".join(
        [source.read_bytes(), str(torch.__version__).encode(), torch.version.cuda.encode(), b"sm90a"]
    )
    return load(
        name=f"lightllm_v41_flashmla_plan_{hashlib.sha256(cache_key).hexdigest()[:16]}",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        verbose=False,
    )


class DeepseekV4FlashMlaFp8SparseAttBackend(BaseAttBackend):
    """FlashMLA layouts and operator workspace; forward states own sparse metadata."""

    def __init__(self, model):
        super().__init__(model=model)
        self.cache_config = model.req_manager.cache_config
        self.tp_q_head_num = model.config["num_attention_heads"] // model.tp_world_size_
        # Sparse FlashMLA uses 64-head tiles; TP can leave fewer local Q heads.
        self.padded_q_head_num = ((self.tp_q_head_num + 63) // 64) * 64
        self._flashmla_workspace_op = getattr(torch.ops._flashmla_C, "sparse_decode_fwd_with_workspace", None)
        self.compress_ratios = tuple(dict.fromkeys(model.config["compress_ratios"]))
        self.sparse_decode_planner = None
        if (
            os.getenv("LIGHTLLM_DSV41_FAST_FLASHMLA_PLAN") == "1"
            and model.config.get("model_type") == "deepseek_v41"
            and model.args.run_mode == "decode"
            and self.padded_q_head_num == 64
            and is_sm90_gpu()
        ):
            self.sparse_decode_planner = _load_v41_sparse_decode_planner()
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            self.sparse_decode_partitions = props.multi_processor_count

    @classmethod
    def get_swa_prefill_workspace(cls, model):
        """由 backend 复用计算临时区；模型在 KV 容量评估前调用，以计入实际显存占用。"""
        config = model.req_manager.cache_config
        page_token_num = config.swa_page_token_num
        if model.args.run_mode == "decode":
            # D only needs the reserved HOLD page for the startup padding prefill.
            capacity = 0
        else:
            max_forward_tokens = max(model.batch_max_tokens, model.max_req_num) + 2 * model.tp_world_size_
            capacity = (
                triton.cdiv(
                    max_forward_tokens + model.max_req_num * (config.sliding_window + 2 * page_token_num),
                    page_token_num,
                )
                * page_token_num
            )
        regions = 1 + int(model.args.enable_prefill_microbatch_overlap)
        # 每个 microbatch 使用独立临时区；最后一页留给 HOLD 请求。
        token_num = regions * capacity + page_token_num
        buffer = cls.get_gpu_workspace_buffer(
            key_name="deepseek_v4_swa_prefill",
            workspace_size=config.layer_num * token_num * config.swa_slot_bytes,
            dtype=torch.uint8,
        )
        return buffer.view(config.layer_num, token_num, config.swa_slot_bytes), capacity

    def get_att_input_params(self, infer_state, layer_index):
        from lightllm.models.deepseek_v4.triton_kernel.cache_io import view_swa_kv

        swa, compressed_kv = infer_state.req_manager.get_att_input_params(layer_index)
        if infer_state.is_prefill:
            swa = view_swa_kv(infer_state.prefill_att_state.swa_buffer[layer_index], self.cache_config)
        return swa, compressed_kv

    def _flashmla_att(
        self,
        q: torch.Tensor,
        packed_kv: Tuple[torch.Tensor, Optional[torch.Tensor]],
        nsa_dict: dict,
        sched_meta: "FlashMLASchedMeta",
        out: torch.Tensor,
        split_workspace=None,
    ) -> torch.Tensor:
        """Attend to SWA plus optional compressed KV and return all padded Q heads."""
        swa_packed, compressed_packed = packed_kv
        config = self.cache_config
        bytes_per_token = config.kv_bytes
        # A singleton page can lose its padded stride under view(), which Blackwell FlashMLA needs.
        compressed_cache = None
        if compressed_packed is not None:
            page_size = config.compressed_kv_token_alignment // nsa_dict["compress_ratio"]
            compressed_cache = compressed_packed.as_strided(
                (compressed_packed.shape[0], page_size, 1, bytes_per_token),
                (compressed_packed.stride(0), bytes_per_token, bytes_per_token, 1),
            )
        swa_cache = swa_packed.as_strided(
            (swa_packed.shape[0], config.swa_page_token_num, 1, bytes_per_token),
            (swa_packed.stride(0), bytes_per_token, bytes_per_token, 1),
        )

        if split_workspace is not None:
            padded_out, _, metadata, num_splits = self._flashmla_workspace_op(
                q.unsqueeze(1),
                swa_cache,
                nsa_dict["swa_indices"],
                nsa_dict["swa_lengths"],
                nsa_dict["attn_sink"],
                sched_meta.tile_scheduler_metadata,
                sched_meta.num_splits,
                compressed_cache,
                nsa_dict.get("extra_indices"),
                nsa_dict.get("extra_lengths"),
                nsa_dict["head_dim_v"],
                nsa_dict["softmax_scale"],
                out.unsqueeze(1),
                *split_workspace,
            )
            sched_meta.tile_scheduler_metadata = metadata
            sched_meta.num_splits = num_splits
        else:
            padded_out, _ = flashmla.flash_mla_with_kvcache(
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
                out=out.unsqueeze(1),
            )
        return padded_out[:, 0]

    def create_att_prefill_state(self, infer_state: "InferStateInfo") -> "_PrefillAttState":
        return _PrefillAttState(backend=self)

    def create_att_decode_state(self, infer_state: "InferStateInfo") -> "_DecodeAttState":
        return _DecodeAttState(backend=self)


@dataclasses.dataclass
class _PrefillAttState(BasePrefillAttState):
    split_workspace: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    sched_meta_by_ratio: dict[int, "FlashMLASchedMeta"] | None = None

    def prepare_swa_workspace(self, infer_state):
        from lightllm.models.deepseek_v4.triton_kernel.swa_cache import prepare_swa_prefill_workspace

        workspace = infer_state.dsv4_workspace
        if workspace.flashmla_prefill_o_accum is not None:
            self.split_workspace = (
                workspace.flashmla_prefill_o_accum[infer_state.microbatch_index],
                workspace.flashmla_prefill_lse_accum[infer_state.microbatch_index],
            )
        requests = infer_state.req_manager
        self.swa_buffer, capacity = self.backend.get_swa_prefill_workspace(self.backend.model)
        self.HOLD_SWA_SLOT = self.swa_buffer.shape[1] - self.backend.cache_config.swa_page_token_num
        self.prefill_token_ranges = torch.zeros(
            (requests.max_request_num + 1, 2), dtype=torch.int32, device=self.swa_buffer.device
        )
        self.swa_prefill_workspace_offsets = torch.full(
            (requests.max_request_num + 1,), -1, dtype=torch.int32, device=self.swa_buffer.device
        )
        prepare_swa_prefill_workspace(
            requests,
            self,
            infer_state.b_req_idx,
            infer_state.b_ready_cache_len,
            infer_state.b_seq_len,
            infer_state.microbatch_index * capacity,
        )

    def init_state(self):
        self.sched_meta_by_ratio = {ratio: flashmla.get_mla_metadata()[0] for ratio in self.backend.compress_ratios}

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
        if out is None:
            out = alloc_func((q.shape[0], q.shape[1], nsa_dict["head_dim_v"]), dtype=q.dtype, device=q.device)

        padded_out = self.backend._flashmla_att(
            q,
            k,
            nsa_dict,
            self.sched_meta_by_ratio[nsa_dict["compress_ratio"]],
            out=out,
            split_workspace=self.split_workspace,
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
        sched_meta = sched_meta_by_ratio[nsa_dict["compress_ratio"]]
        planner = self.backend.sparse_decode_planner
        # The specialized planner writes FlashMLA's eight-int SM descriptors.
        # Its shared memory is two int32 arrays, which fit below 48 KiB here.
        if planner is not None and sched_meta.tile_scheduler_metadata is None and q.shape[0] <= 4096:
            swa_lengths = nsa_dict["swa_lengths"]
            extra_lengths = nsa_dict.get("extra_lengths")
            sched_meta.tile_scheduler_metadata = torch.empty(
                (self.backend.sparse_decode_partitions, 8), dtype=torch.int32, device=q.device
            )
            sched_meta.num_splits = torch.empty((q.shape[0] + 1,), dtype=torch.int32, device=q.device)
            planner.plan(
                swa_lengths,
                extra_lengths if extra_lengths is not None else swa_lengths,
                sched_meta.tile_scheduler_metadata,
                sched_meta.num_splits,
                extra_lengths is not None,
            )
        out = alloc_func((q.shape[0], q.shape[1], nsa_dict["head_dim_v"]), dtype=q.dtype, device=q.device)
        padded_out = self.backend._flashmla_att(q, k, nsa_dict, sched_meta, out=out)
        return padded_out[:, : self.backend.tp_q_head_num]


DSV4_NSA_BACKENDS = {"fp8kv_dsa": {"flashmla_sparse": DeepseekV4FlashMlaFp8SparseAttBackend}}
