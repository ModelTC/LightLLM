"""Decode graph variants for small, globally bounded expert-parallel batches."""

from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from lightllm.distributed import dist_group_manager

if TYPE_CHECKING:
    from .basemodel import TpPartBaseModel
    from .cuda_graph import CudaGraph


class EPDecodeGraphs:
    def __init__(self):
        # 每个本地补齐批次对应一张独立的图，和常规图共用内存池。
        self.graphs = {}
        # 最大可用图桶。0 表示没有捕获额外图。
        self.max_batch_size = 0

    def warmup(self, model: "TpPartBaseModel", graph: "CudaGraph") -> None:
        sizes = self.compact_graph_sizes(model=model, batch_sizes=graph.cuda_graph_batch_sizes)
        if not sizes:
            return

        # Model construction and capture finish before serving starts. Change
        # only this model's EP executors, and restore eager behavior on exit.
        owners = [layer.experts.fuse_moe_impl for layer in model.trans_layers_weight if hasattr(layer, "experts")]
        try:
            for owner in owners:
                owner.compact_decode = True
            graph.warmup_batches(model=model, batch_sizes=sizes, graphs=self.graphs)
            self.max_batch_size = sizes[-1]
        finally:
            for owner in owners:
                owner.compact_decode = False

    def select(self, batch_size: int, max_requests: Optional[int], regular: dict) -> dict:
        if batch_size > self.max_batch_size or max_requests is None or max_requests > self.max_batch_size:
            return regular
        return self.graphs

    @staticmethod
    def compact_graph_sizes(model: "TpPartBaseModel", batch_sizes: Sequence[int]) -> Tuple[int, ...]:
        """Find graph buckets in which even a fully concentrated expert fits."""
        args = model.args
        if (
            not args.enable_ep_moe
            or args.dp <= 1
            or args.dp != args.tp
            or args.mtp_mode is not None
            or args.enable_prefill_microbatch_overlap
            or args.enable_decode_microbatch_overlap
        ):
            return ()

        from .triton_kernel.fused_moe.grouped_fused_moe_ep.decode_fp8 import CompactDecodeGemm
        from .layer_weights.meta_weights.fused_moe.impl import FuseMoeDeepGEMM

        world = dist.get_world_size()
        # All source ranks use the same bucket list. The largest eligible
        # bucket bounds padding too, including the dummy token on an idle rank.
        sizes = tuple(size for size in batch_sizes if size * world <= CompactDecodeGemm.tile_rows)
        if not sizes:
            return ()
        experts = [layer.experts for layer in model.trans_layers_weight if hasattr(layer, "experts")]
        eligible = (
            model.data_type == torch.bfloat16
            and dist_group_manager.ep_buffer is not None
            and torch.cuda.get_device_capability()[0] == 9
            and bool(experts)
            and all(
                isinstance(getattr(layer, "fuse_moe_impl", None), FuseMoeDeepGEMM)
                and layer.quant_method.method_name == "fp8w8a8-b128-deepgemm"
                and CompactDecodeGemm.supports(weight=layer.w13.weight, scale=layer.w13.weight_scale)
                and CompactDecodeGemm.supports(weight=layer.w2.weight, scale=layer.w2.weight_scale)
                for layer in experts
            )
        )
        # Capture itself calls collectives. Agree once at startup even if
        # ranks have different device capabilities or weight layouts.
        enabled = torch.tensor(data=int(eligible), device="cuda", dtype=torch.int32)
        dist.all_reduce(tensor=enabled, op=dist.ReduceOp.MIN)
        return sizes if enabled.item() else ()
