"""Hopper (SM90) FlashInfer CuTeDSL MegaMoE for FP8-B128 (EP16 + NCCL GIN) and MXFP4/NVFP4 (EP2/4/8)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Optional, Set, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
    lightllm_per_token_group_quant_fp8,
)
from lightllm.common.quantization.flashinfer_fp4_moe import (
    FLASHINFER_SM90_MXFP4_MOE_METHOD,
    FLASHINFER_SM90_NVFP4_MOE_METHOD,
    FlashInferSm90Fp4MoeQuantizationMethod,
    fold_nvfp4_scales,
    interleave_fp4_fp8,
    interleave_gate_up_8,
    nvfp4_kperm_payload,
    nvfp4_kperm_tensor,
    nvfp4_swap_kperm_scale_pairs,
    preprocess_humming_mxfp4_chunk,
)
from lightllm.utils.device_utils import is_sm90_gpu
from lightllm.utils.envs_utils import (
    get_deepep_num_max_dispatch_tokens_per_rank,
    get_deepep_num_max_dispatch_tokens_per_rank_decode,
    get_deepep_num_max_dispatch_tokens_per_rank_prefill,
    get_flashinfer_gin_fp4_mode,
    get_flashinfer_gin_prefill_cluster_scale,
    get_flashinfer_gin_symm_arena_mb,
    get_flashinfer_moe_tree,
    get_redundancy_expert_num,
)
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


def resolve_knob_cache_path(fp4_mode: Optional[str] = None) -> Optional[Path]:
    """返回内置 H100 FlashInfer GIN 调优配置 JSON 路径。"""
    cache_dir = Path(__file__).resolve().parents[3] / "all_kernel_configs/flashinfer_gin"
    if fp4_mode == "mxfp4":
        return cache_dir / "h100_ep8_mxfp4.json"
    if fp4_mode is None:
        return cache_dir / "h100_ep16_b128.json"
    return None


def select_gin_capacity(run_mode: str) -> int:
    """按服务运行角色选择 GIN 最大单卡 dispatch token 容量。"""
    if run_mode == "decode":
        return get_deepep_num_max_dispatch_tokens_per_rank_decode()
    if run_mode == "prefill":
        return get_deepep_num_max_dispatch_tokens_per_rank_prefill()
    return get_deepep_num_max_dispatch_tokens_per_rank()


def init_flashinfer_gin_for_ep(
    group_manager: Any,
    args: Any,
    global_world_size: int,
    n_routed_experts: int,
    num_experts_per_tok: int,
    hidden_size: int,
    moe_intermediate_size: int,
    expert_quant_method_names: Optional[Set[str]],
) -> bool:
    """在 EP 初始化阶段装配 SM90 FlashInfer GIN 实例；返回 True 表示独占模式（跳过 DeepEP buffer）。"""
    fp4_mode = get_flashinfer_gin_fp4_mode()
    redundancy_num = get_redundancy_expert_num()
    capacity = select_gin_capacity(run_mode=args.run_mode)

    if fp4_mode is not None:
        expected_quant = FLASHINFER_SM90_NVFP4_MOE_METHOD if fp4_mode == "nvfp4" else FLASHINFER_SM90_MXFP4_MOE_METHOD
        if not (
            is_sm90_gpu()
            and args.nnodes == 1
            and global_world_size in (2, 4, 8)
            and args.tp == args.dp == global_world_size
            and args.run_mode in ("prefill", "decode", "normal")
            and redundancy_num == 0
            and expert_quant_method_names == {expected_quant}
            and (n_routed_experts, num_experts_per_tok, hidden_size, moe_intermediate_size) == (384, 6, 5120, 2304)
        ):
            raise RuntimeError(
                f"FI_GIN_FP4 ({fp4_mode}) requires SM90 single-node EP2/4/8 DeepSeek-V4/V4.1, "
                f"got nnodes={args.nnodes} ws={global_world_size} tp={args.tp} dp={args.dp} "
                f"mode={args.run_mode} redundancy={redundancy_num} quant={expert_quant_method_names}"
            )
        group_manager.ep_buffer = None
        group_manager.ep_mega_moe_buffer = None
        group_manager.ep_non_overlap_num_sms = None
        group_manager._set_num_sms_for_deep_gemm(0)
        group_manager.fi_gin = FlashInferGin(capacity=capacity, role=args.run_mode, fp4_mode=fp4_mode)
        if args.mtp_mode == "dspark" and args.run_mode != "prefill":
            group_manager.fi_gin_draft = FlashInferGin(capacity=capacity, role="draft", fp4_mode=fp4_mode)
        logger.info(
            "FI_GIN_FP4 exclusive mode=%s role=%s ws=%d cap=%d draft=%s DeepEP buffers=0",
            fp4_mode,
            args.run_mode,
            global_world_size,
            capacity,
            group_manager.fi_gin_draft is not None,
        )
        return True

    if not (
        is_sm90_gpu()
        and args.nnodes == 2
        and global_world_size == 16
        and args.tp == args.dp == 16
        and args.run_mode in ("prefill", "decode")
        and redundancy_num == 0
        and expert_quant_method_names == {"fp8w8a8-b128-deepgemm"}
        and (n_routed_experts, num_experts_per_tok, hidden_size, moe_intermediate_size) == (384, 6, 5120, 2304)
    ):
        raise RuntimeError(
            f"FI_GIN requires SM90 2x8 EP16 FP8 B128 DeepSeek-V4/V4.1, "
            f"got nnodes={args.nnodes} ws={global_world_size} tp={args.tp} dp={args.dp} "
            f"mode={args.run_mode} redundancy={redundancy_num} quant={expert_quant_method_names}"
        )
    if args.mtp_mode == "dspark":
        group_manager.ep_buffer = None
        group_manager.ep_mega_moe_buffer = None
        group_manager.ep_non_overlap_num_sms = None
        group_manager._set_num_sms_for_deep_gemm(0)
        group_manager.fi_gin = FlashInferGin(capacity=capacity, role=args.run_mode)
        if args.run_mode == "decode":
            group_manager.fi_gin_draft = FlashInferGin(capacity=capacity, role="draft")
        logger.info("FI_GIN exclusive role=%s DeepEP buffers=0", args.run_mode)
        return True

    group_manager.fi_gin = FlashInferGin(capacity=capacity, role=args.run_mode)
    return False


def stage_fp4_megamoe_inputs(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    buf: Any,
    *,
    kperm: int = 0,
) -> None:
    """Stage BF16 activations & routing into SM90 FP4 MegaMoE symmetric buffer in 1 kernel."""
    n, hidden = x.shape
    capacity = buf.x.shape[0]
    assert kperm in (0, 32, 64), f"Unsupported NVFP4 kperm={kperm}; expected 0, 32, or 64"
    assert kperm == 0 or hidden % kperm == 0, f"hidden={hidden} must be divisible by kperm={kperm}"
    if n == 0:
        buf.topk_idx.fill_(-1)
        return
    assert (
        ids.stride(1) == 1
        and weights.stride(1) == 1
        and buf.x_sf.stride(1) == 1
        and buf.topk_idx.stride(1) == 1
        and buf.topk_weights.stride(1) == 1
    ), "stage_fp4_megamoe_inputs requires unit inner stride for routing and scale tensors"
    topk = ids.shape[1]
    block_topk = triton.next_power_of_2(topk)
    if kperm == 0 and hidden == 5120 and x.stride(1) == 1 and buf.x.stride(1) == 1:
        tail_rows = 64
        tail_ctas = (capacity - n + tail_rows - 1) // tail_rows
        _stage_fp4_megamoe_inputs_5120_kernel[(n + tail_ctas,)](
            x_ptr=x,
            x_stride_m=x.stride(0),
            x_q_ptr=buf.x,
            x_q_stride_m=buf.x.stride(0),
            x_sf_ptr=buf.x_sf,
            x_sf_stride_m=buf.x_sf.stride(0),
            topk_ids_ptr=ids,
            topk_ids_stride_m=ids.stride(0),
            topk_weights_ptr=weights,
            topk_weights_stride_m=weights.stride(0),
            topk_idx_out_ptr=buf.topk_idx,
            topk_idx_out_stride_m=buf.topk_idx.stride(0),
            topk_weights_out_ptr=buf.topk_weights,
            topk_weights_out_stride_m=buf.topk_weights.stride(0),
            num_tokens=n,
            capacity=capacity,
            TOPK=topk,
            BLOCK_TOPK=block_topk,
            TAIL_ROWS=tail_rows,
            num_warps=8,
        )
        return
    block_h = triton.next_power_of_2(hidden)
    _stage_fp4_megamoe_inputs_kernel[(capacity,)](
        x_ptr=x,
        x_stride_m=x.stride(0),
        x_stride_k=x.stride(1),
        x_q_ptr=buf.x,
        x_q_stride_m=buf.x.stride(0),
        x_q_stride_k=buf.x.stride(1),
        x_sf_ptr=buf.x_sf,
        x_sf_stride_m=buf.x_sf.stride(0),
        topk_ids_ptr=ids,
        topk_ids_stride_m=ids.stride(0),
        topk_weights_ptr=weights,
        topk_weights_stride_m=weights.stride(0),
        topk_idx_out_ptr=buf.topk_idx,
        topk_idx_out_stride_m=buf.topk_idx.stride(0),
        topk_weights_out_ptr=buf.topk_weights,
        topk_weights_out_stride_m=buf.topk_weights.stride(0),
        num_tokens=n,
        capacity=capacity,
        HIDDEN=hidden,
        BLOCK_H=block_h,
        TOPK=topk,
        BLOCK_TOPK=block_topk,
        KPERM=kperm,
        num_warps=8,
    )


class FlashInferGin:
    """SM90 FlashInfer CuTeDSL MegaMoE 通信与执行封装（支持 EP16 FP8-B128 + NCCL GIN 与 EP2/4/8 MXFP4/NVFP4）。"""

    fp4_mode: Optional[str] = None
    nvfp4_kperm: int = 0

    # All EP ranks must use the same capacity, even on an empty local microbatch.
    def __init__(self, capacity: int, role: str, fp4_mode: Optional[str] = None) -> None:
        assert capacity > 0, f"capacity must be positive, got {capacity}"
        # Overlay an optional SM90 MegaMoE FlashInfer tree without replacing FlashInfer sampling.
        import flashinfer

        tree = get_flashinfer_moe_tree()
        if tree and tree not in flashinfer.__path__:
            flashinfer.__path__.insert(0, tree)

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.role = role
        self.capacity = capacity
        self.fp4_mode = fp4_mode
        self.nvfp4_kperm = 64 if fp4_mode == "nvfp4" else 0
        self.experts, self.topk = (128, 3) if role == "draft" else (384, 6)
        assert (
            self.experts % self.world_size == 0
        ), f"experts={self.experts} must be divisible by world_size={self.world_size}"
        self.local_experts = self.experts // self.world_size
        self.launched = False

        if fp4_mode is not None:
            _ensure_single_node_symm_shim(capacity=capacity)
            prefill_cs = get_flashinfer_gin_prefill_cluster_scale()
            if fp4_mode == "mxfp4":
                cache = resolve_knob_cache_path(fp4_mode="mxfp4")
                fp8_default_cache = str(resolve_knob_cache_path(fp4_mode=None))
                if cache is not None and cache.is_file() and torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3":
                    cur_cache = os.environ.get("FLASHINFER_MOE_EP_KNOB_CACHE", "")
                    if not cur_cache or cur_cache == fp8_default_cache:
                        os.environ["FLASHINFER_MOE_EP_KNOB_CACHE"] = str(cache)
                cutedsl_megamoe = _import_sm90_cutedsl_megamoe()
                self.launch = cutedsl_megamoe.hopper_mxfp4_mega_moe
                self.buf = cutedsl_megamoe.get_symm_buffer_for_hopper_mxfp4_mega_moe(
                    self.experts,
                    capacity,
                    self.topk,
                    5120,
                    2304,
                    self.rank,
                    self.world_size,
                    gate_up_clamp=10.0,
                    cluster_scale=prefill_cs if role == "prefill" else None,
                )
            elif fp4_mode == "nvfp4":
                cutedsl_megamoe = _import_sm90_cutedsl_megamoe()
                self.launch = cutedsl_megamoe.hopper_nvfp4_mega_moe
                self.buf = cutedsl_megamoe.get_symm_buffer_for_hopper_nvfp4_mega_moe(
                    self.experts,
                    capacity,
                    self.topk,
                    5120,
                    2304,
                    self.rank,
                    self.world_size,
                    gate_up_clamp=10.0,
                    nvfp4_kperm=self.nvfp4_kperm,
                    cluster_scale=prefill_cs if role == "prefill" else None,
                )
            else:
                raise ValueError(f"Unsupported fp4_mode={fp4_mode!r}")

            self.buf.topk_weights.zero_()
            cfg = self.buf._frontend.config
            if self.rank == 0:
                logger.info(
                    "FI_GIN_FP4 mode=%s role=%s ws=%d cap=%d experts=%d topk=%d tiler=%s cluster=%s "
                    "dispatch=%s fc2_k=%d cs=%.2f cpb=%s reg=%s cache=%s",
                    fp4_mode,
                    role,
                    self.world_size,
                    capacity,
                    self.experts,
                    self.topk,
                    cfg.mma_tiler_mnk,
                    cfg.cluster_shape_mnk,
                    cfg.dispatch_mode,
                    cfg.fc2_act_scale_k,
                    cfg.cluster_scale,
                    getattr(cfg, "compact_pull_buffer", False),
                    getattr(cfg, "warpgroup_reg_budget", None),
                    os.environ.get("FLASHINFER_MOE_EP_KNOB_CACHE", ""),
                )
            logger.info("FI_GIN ready rank=%d role=%s cap=%d mode=%s", self.rank, role, capacity, fp4_mode)
            return

        # FP8 B128 path (dual-node EP16 with NCCL GIN or single-node NVLink).
        cutedsl_megamoe = _import_sm90_cutedsl_megamoe()
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.knob_cache import resolve_knobs

        cache = resolve_knob_cache_path(fp4_mode=None)
        if cache is not None and cache.is_file() and torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3":
            os.environ.setdefault("FLASHINFER_MOE_EP_KNOB_CACHE", str(cache))

        ranks_per_node = min(8, self.world_size)
        enable_nccl_gin = self.world_size > ranks_per_node
        if not enable_nccl_gin:
            _ensure_single_node_symm_shim(capacity=capacity)
        knobs, source = resolve_knobs(
            dtype="fp8_e4m3",
            fp8_scale_mode="blockwise",
            world_size=self.world_size,
            hidden=5120,
            intermediate=2304,
            num_experts=self.experts,
            topk=self.topk,
            max_tokens=capacity,
            gate_up_clamp=10.0,
            ranks_per_node=ranks_per_node,
        )
        if self.rank == 0:
            logger.info("FI_GIN role=%s cap=%d knobs=%s %s", role, capacity, source, knobs)
        self.launch = cutedsl_megamoe.hopper_fp8_mega_moe
        logger.info("FI_GIN init rank=%d role=%s cap=%d nccl=%s", self.rank, role, capacity, torch.cuda.nccl.version())
        # Leave SMs for cache and transfer streams during eager prefill.
        self.buf = cutedsl_megamoe.get_symm_buffer_for_hopper_fp8_mega_moe(
            self.experts,
            capacity,
            self.topk,
            5120,
            2304,
            self.rank,
            self.world_size,
            kind="fp8_e4m3",
            fp8_scale_mode="blockwise",
            gate_up_clamp=10.0,
            ranks_per_node=ranks_per_node,
            enable_nccl_gin=enable_nccl_gin,
            cluster_scale=0.90 if role == "prefill" else None,
        )
        self.buf.topk_weights.zero_()
        logger.info("FI_GIN ready rank=%d role=%s cap=%d", self.rank, role, capacity)

    @torch.no_grad()
    def prepare(self, w13: Any, w2: Any) -> None:
        if hasattr(w13, "_fi_gin_weights"):
            return
        if self.fp4_mode == "mxfp4":
            with FlashInferSm90Fp4MoeQuantizationMethod.convert_gpu_lock:
                if not hasattr(w13, "_fi_gin_weights"):
                    self._prepare_mxfp4(w13=w13, w2=w2)
            return
        if self.fp4_mode == "nvfp4":
            with FlashInferSm90Fp4MoeQuantizationMethod.convert_gpu_lock:
                if not hasattr(w13, "_fi_gin_weights"):
                    self._prepare_nvfp4(w13=w13, w2=w2)
            return

        local = self.local_experts
        gate_up, s13 = w13.weight, w13.weight_scale
        down, s2 = w2.weight, w2.weight_scale
        if (
            gate_up.shape != (local, 4608, 5120)
            or down.shape != (local, 5120, 2304)
            or s13.shape != (local, 36, 40)
            or s2.shape != (local, 40, 18)
            or gate_up.dtype != torch.float8_e4m3fn
            or down.dtype != gate_up.dtype
            or s13.dtype != torch.float32
            or s2.dtype != torch.float32
        ):
            raise ValueError(
                f"FI_GIN expected SM90 FP8 B128, got {[(t.shape, t.dtype) for t in (gate_up, s13, down, s2)]}"
            )
        # FC1 consumes 8 gate rows, 8 up rows, ... . Each B128 row block now
        # contains both legs. Pair their dequant scales and rescale the bytes
        # before interleaving. Retain the original allocation, not a second
        # copy of all layers. Process one expert at a time to bound scratch.
        for w, sf in zip(gate_up.unbind(), s13.unbind()):
            orig = sf.reshape(2, 18, 40)
            paired = orig.amax(0)
            ratio = orig / torch.where(paired == 0, torch.ones_like(paired), paired)
            x = w.view(2, 18, 16, 8, 40, 128).float()
            x.mul_(ratio[:, :, None, None, :, None])
            packed = x.to(w.dtype).permute(1, 2, 0, 3, 4, 5)
            w.view(18, 16, 2, 8, 40, 128).copy_(packed)
            sf.view(18, 2, 40).copy_(paired[:, None, :])
        w13._fi_gin_weights = (
            (gate_up.transpose(1, 2), s13.contiguous(), None, None),
            (down.transpose(1, 2), s2.contiguous(), None, None),
        )

    def run(
        self,
        x: torch.Tensor,
        w13: Any,
        ids: torch.Tensor,
        weights: torch.Tensor,
        limit: Optional[float],
        alloc: Callable,
    ) -> torch.Tensor:
        n = x.shape[0]
        if n > self.capacity or x.shape[1] != 5120 or ids.shape != (n, self.topk) or limit != 10.0:
            raise ValueError(f"Unexpected FI_GIN forward {x.shape} ids={ids.shape} limit={limit}")
        b = self.buf
        w1, w2 = w13._fi_gin_weights
        out = alloc(x.shape, device=x.device, dtype=x.dtype)

        if self.fp4_mode is not None:
            stage_fp4_megamoe_inputs(x=x, ids=ids, weights=weights, buf=b, kperm=self.nvfp4_kperm)
            # An idle rank (n=0) must still participate in collective dispatch/combine
            # with all local topk_idx masked to -1.
            if n:
                self.launch(out, w1, w2, b, num_tokens=n, sync=False, direct_output=True)
            else:
                self.launch(None, w1, w2, b, num_tokens=self.capacity, sync=False)
            if not self.launched and not torch.cuda.is_current_stream_capturing():
                logger.info(
                    "FI_GIN launched rank=%d role=%s n=%d cap=%d mode=%s topk=%d",
                    self.rank,
                    self.role,
                    n,
                    self.capacity,
                    self.fp4_mode,
                    self.topk,
                )
                self.launched = True
            return out

        if n:
            x_contig = x.contiguous()
            lightllm_per_token_group_quant_fp8(
                x=x_contig,
                group_size=128,
                x_q=b.x[:n],
                x_s=b.x_sf[:n],
                eps=1e-4,
                dtype=b.x.dtype,
                use_packed_ue8m0=False,
            )
            b.topk_idx[:n].copy_(ids)
            b.topk_weights[:n].copy_(weights)
        if n < self.capacity:
            b.topk_idx[n:].fill_(-1)
        # The public frontend skips n=0. An idle rank must still participate
        # in dispatch/combine for other ranks, with all local routes masked.
        if n:
            self.launch(out, w1, w2, b, num_tokens=n, sync=False)
        else:
            self.launch(None, w1, w2, b, num_tokens=self.capacity, sync=False)
        if not self.launched and not torch.cuda.is_current_stream_capturing():
            logger.info(
                "FI_GIN launched rank=%d role=%s n=%d cap=%d B128 topk=%d",
                self.rank,
                self.role,
                n,
                self.capacity,
                self.topk,
            )
            self.launched = True
        return out

    @torch.no_grad()
    def _prepare_mxfp4(self, w13: Any, w2: Any) -> None:
        local = self.local_experts
        gate_up, s13 = w13.weight, w13.weight_scale
        down, s2 = w2.weight, w2.weight_scale
        if (
            gate_up.shape != (local, 4608, 2560)
            or down.shape != (local, 5120, 1152)
            or s13.shape != (local, 4608, 160)
            or s2.shape != (local, 5120, 72)
            or gate_up.dtype != torch.uint8
            or down.dtype != torch.uint8
            or s13.dtype != torch.uint8
            or s2.dtype != torch.uint8
        ):
            raise ValueError(
                f"FI_GIN MXFP4 expected packed E2M1/E8M0 uint8, got "
                f"{[(t.shape, t.dtype) for t in (gate_up, s13, down, s2)]}"
            )
        device = gate_up.device
        # 逐专家原地重排权重，将初始化阶段的临时显存开销控制在单专家粒度。
        prep_chunk = 1
        fc1_off = s13.view(local, 72, 40, 16, 16)
        fc1_res64 = torch.empty((local,), dtype=torch.float32, device=device)
        for b in range(0, local, prep_chunk):
            e = min(b + prep_chunk, local)
            p_i = interleave_gate_up_8(tensor=gate_up[b:e], intermediate=2304)
            s_i = interleave_gate_up_8(tensor=s13[b:e], intermediate=2304)
            w_proc, off, res64 = preprocess_humming_mxfp4_chunk(payload=p_i, raw_e8m0=s_i)
            gate_up[b:e].copy_(w_proc)
            fc1_off[b:e].copy_(off)
            fc1_res64[b:e].copy_(res64)
            del p_i, s_i, w_proc, off, res64

        fc2_off = s2.view(local, 80, 18, 16, 16)
        fc2_res64 = torch.empty((local,), dtype=torch.float32, device=device)
        for b in range(0, local, prep_chunk):
            e = min(b + prep_chunk, local)
            w_proc, off, res64 = preprocess_humming_mxfp4_chunk(payload=down[b:e], raw_e8m0=s2[b:e])
            down[b:e].copy_(w_proc)
            fc2_off[b:e].copy_(off)
            fc2_res64[b:e].copy_(res64)
            del w_proc, off, res64

        w13.weight_scale = fc1_off
        w2.weight_scale = fc2_off
        ones = torch.ones((1,), dtype=torch.float32, device=device)
        w13._fi_gin_weights = (
            (gate_up.transpose(1, 2), fc1_off, ones, fc1_res64),
            (down.transpose(1, 2), fc2_off, ones, fc2_res64),
        )

    @torch.no_grad()
    def _prepare_nvfp4(self, w13: Any, w2: Any) -> None:
        local = self.local_experts
        gate_up, s13 = w13.weight, w13.weight_scale
        down, s2 = w2.weight, w2.weight_scale
        g13 = w13.global_scale
        g2 = w2.global_scale
        if (
            gate_up.shape != (local, 4608, 2560)
            or down.shape != (local, 5120, 1152)
            or s13.shape != (local, 4608, 320)
            or s2.shape != (local, 5120, 144)
            or gate_up.dtype != torch.uint8
            or down.dtype != torch.uint8
            or s13.dtype != torch.uint8
            or s2.dtype != torch.uint8
            or g13 is None
            or g2 is None
            or g13.shape != (local,)
            or g2.shape != (local,)
        ):
            raise ValueError(
                f"FI_GIN NVFP4 expected packed E2M1/E4M3 uint8 + global_scale, got "
                f"{[(t.shape, t.dtype) for t in (gate_up, s13, down, s2)]} g={(g13 is not None, g2 is not None)}"
            )
        device = gate_up.device
        kperm = self.nvfp4_kperm
        prep_chunk = 1

        fc1_sf = s13.view(local, 72, 40, 32, 16)
        for b in range(0, local, prep_chunk):
            e = min(b + prep_chunk, local)
            chunk = e - b
            p = gate_up[b:e]
            s = s13[b:e]
            if kperm:
                p = nvfp4_kperm_payload(payload=p, kperm=kperm)
                p = nvfp4_kperm_tensor(tensor=p.view(chunk, 2, 2304, -1), dim=2, kperm=kperm).view(chunk, 4608, -1)
                s = nvfp4_kperm_tensor(tensor=s.view(chunk, 2, 2304, -1), dim=2, kperm=kperm).view(chunk, 4608, -1)
            p = interleave_gate_up_8(tensor=p, intermediate=2304)
            s = interleave_gate_up_8(tensor=s, intermediate=2304)
            if kperm:
                s = nvfp4_swap_kperm_scale_pairs(s)
            p_interleaved = interleave_fp4_fp8(p)
            gate_up[b:e].copy_(p_interleaved)
            s_folded = fold_nvfp4_scales(s)
            fc1_sf[b:e].copy_(s_folded)
            del p, s, p_interleaved, s_folded

        fc2_sf = s2.view(local, 80, 18, 32, 16)
        for b in range(0, local, prep_chunk):
            e = min(b + prep_chunk, local)
            p = down[b:e]
            s = s2[b:e]
            if kperm:
                p = nvfp4_kperm_payload(payload=p, kperm=kperm)
                s = nvfp4_swap_kperm_scale_pairs(s)
            p_interleaved = interleave_fp4_fp8(p)
            down[b:e].copy_(p_interleaved)
            s_folded = fold_nvfp4_scales(s)
            fc2_sf[b:e].copy_(s_folded)
            del p, s, p_interleaved, s_folded

        w13.weight_scale = fc1_sf
        w2.weight_scale = fc2_sf
        ones = torch.ones((1,), dtype=torch.float32, device=device)
        w13._fi_gin_weights = (
            (gate_up.transpose(1, 2), fc1_sf, ones, (g13.to(torch.float32) * 8.0).contiguous()),
            (down.transpose(1, 2), fc2_sf, ones, (g2.to(torch.float32) * 8.0).contiguous()),
        )


def _import_sm90_cutedsl_megamoe() -> Any:
    try:
        from flashinfer.moe_ep.shims.sm90 import cutedsl_megamoe
    except ImportError as exc:
        raise RuntimeError(
            "LIGHTLLM_FLASHINFER_GIN requires flashinfer.moe_ep.shims.sm90.cutedsl_megamoe; "
            "install a FlashInfer SM90 MegaMoE build or point LIGHTLLM_FLASHINFER_MOE_TREE to it."
        ) from exc
    return cutedsl_megamoe


class _SingleNodeSymmArena:
    """Single contiguous NVLink symmetric slab backed by PyTorch ``_symmetric_memory``.

    FlashInfer SM90 MegaMoE kernels index every symmetric tensor (``x``, ``x_sf``,
    ``topk_idx``, ``topk_weights``, ``output_activation``, ``shared_workspace``)
    through one shared ``peer_offsets`` vector. Sub-allocating all symmetric
    tensors from a single ``_symmetric_memory.empty`` slab guarantees identical
    peer address deltas across all local GPUs without requiring ``nvshmem4py``.
    """

    # 进程级单机 NVLink 对称内存池实例，供所有 SM90 MegaMoE 实例共享同一 peer_offsets
    _arena: Optional["_SingleNodeSymmArena"] = None
    # 是否已完成单机对称内存 shim 安装（含已检测到 nvshmem4py 的情况）
    _installed: bool = False

    def __init__(self, size_bytes: int) -> None:
        import torch.distributed._symmetric_memory as symm_mem

        assert size_bytes > 0, f"size_bytes must be positive, got {size_bytes}"
        self.size_bytes = size_bytes
        self.slab = symm_mem.empty((size_bytes,), dtype=torch.uint8, device="cuda")
        self.slab.zero_()
        self.hdl = symm_mem.rendezvous(self.slab, group=dist.group.WORLD)
        self.local_base = int(self.slab.data_ptr())
        ws = dist.get_world_size()
        rank = dist.get_rank()
        ptrs = [int(self.hdl.buffer_ptrs[r]) for r in range(ws)]
        if ptrs[rank] != self.local_base:
            raise RuntimeError(f"SymmArena local ptr mismatch: {ptrs[rank]} != {self.local_base}")
        self.peer_offsets = tuple(p - self.local_base for p in ptrs)
        self.free_blocks = [(0, size_bytes)]
        self.allocs = {}
        self.cur_used = 0
        self.peak_used = 0
        dist.barrier()

    def alloc(self, shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        elem_size = torch.empty((), dtype=dtype).element_size()
        numel = 1
        for d in shape:
            numel *= d
        nbytes = max(256, ((numel * elem_size + 255) // 256) * 256)
        for i, (off, sz) in enumerate(self.free_blocks):
            if sz >= nbytes:
                if sz == nbytes:
                    self.free_blocks.pop(i)
                else:
                    self.free_blocks[i] = (off + nbytes, sz - nbytes)
                t = self.slab[off : off + numel * elem_size].view(dtype).reshape(shape)
                t.zero_()
                self.allocs[int(t.data_ptr())] = (off, nbytes)
                self.cur_used += nbytes
                if self.cur_used > self.peak_used:
                    self.peak_used = self.cur_used
                return t
        raise RuntimeError(
            f"SingleNodeSymmArena OOM requesting {nbytes} bytes "
            f"(used={self.cur_used}/{self.size_bytes}; set LIGHTLLM_FI_GIN_SYMM_ARENA_MB higher)."
        )

    def free(self, tensor: Optional[torch.Tensor]) -> None:
        if tensor is None:
            return
        entry = self.allocs.pop(int(tensor.data_ptr()), None)
        if entry is None:
            return
        self.cur_used -= entry[1]
        self.free_blocks.append(entry)
        self.free_blocks.sort()
        merged = []
        for off, sz in self.free_blocks:
            if merged and merged[-1][0] + merged[-1][1] == off:
                merged[-1] = (merged[-1][0], merged[-1][1] + sz)
            else:
                merged.append((off, sz))
        self.free_blocks = merged

    def compute_peer_offsets(self, sym_tensor: torch.Tensor, world_size: int) -> Tuple[int, Tuple[int, ...]]:
        ptr = int(sym_tensor.data_ptr())
        if not (self.local_base <= ptr < self.local_base + self.size_bytes):
            raise RuntimeError(f"Tensor ptr {ptr} outside SingleNodeSymmArena [{self.local_base}, +{self.size_bytes})")
        return ptr, self.peer_offsets[:world_size]


def _ensure_single_node_symm_shim(capacity: int) -> None:
    """Install a repo-local single-node NVLink symmetric-memory adapter when nvshmem4py is absent."""
    if _SingleNodeSymmArena._installed:
        return
    try:
        import nvshmem.core  # noqa: F401

        _SingleNodeSymmArena._installed = True
        return
    except ImportError:
        pass

    env_mb = get_flashinfer_gin_symm_arena_mb()
    if env_mb is not None:
        arena_mb = env_mb
    elif capacity <= 1024:
        arena_mb = 256
    elif capacity <= 4096:
        arena_mb = 512
    else:
        arena_mb = 1024

    if _SingleNodeSymmArena._arena is None:
        _SingleNodeSymmArena._arena = _SingleNodeSymmArena(size_bytes=arena_mb * 1024 * 1024)
        if dist.get_rank() == 0:
            logger.info("FI_GIN installed PyTorch _symmetric_memory NVLink arena (%d MB)", arena_mb)

    cutedsl_megamoe = _import_sm90_cutedsl_megamoe()
    from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe import comm, hopper_fp8, hopper_mxfp4, hopper_nvfp4

    def _sym_zeros(shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return _SingleNodeSymmArena._arena.alloc(shape=shape, dtype=dtype)

    def _free_sym(tensor: Optional[torch.Tensor]) -> None:
        if _SingleNodeSymmArena._arena is not None:
            _SingleNodeSymmArena._arena.free(tensor=tensor)

    def _peer_offsets(sym_tensor: torch.Tensor, world_size: int) -> Tuple[int, Tuple[int, ...]]:
        return _SingleNodeSymmArena._arena.compute_peer_offsets(sym_tensor=sym_tensor, world_size=world_size)

    for mod in (comm, hopper_fp8, hopper_mxfp4, hopper_nvfp4, cutedsl_megamoe):
        if hasattr(mod, "sym_zeros"):
            mod.sym_zeros = _sym_zeros
        if hasattr(mod, "free_sym_tensor"):
            mod.free_sym_tensor = _free_sym
        if hasattr(mod, "_compute_peer_offsets"):
            mod._compute_peer_offsets = _peer_offsets

    _SingleNodeSymmArena._installed = True


@triton.jit(do_not_specialize=["num_tokens", "capacity"])
def _stage_fp4_megamoe_inputs_kernel(
    x_ptr: tl.tensor,
    x_stride_m: tl.int64,
    x_stride_k: tl.int64,
    x_q_ptr: tl.tensor,
    x_q_stride_m: tl.int64,
    x_q_stride_k: tl.int64,
    x_sf_ptr: tl.tensor,
    x_sf_stride_m: tl.int64,
    topk_ids_ptr: tl.tensor,
    topk_ids_stride_m: tl.int64,
    topk_weights_ptr: tl.tensor,
    topk_weights_stride_m: tl.int64,
    topk_idx_out_ptr: tl.tensor,
    topk_idx_out_stride_m: tl.int64,
    topk_weights_out_ptr: tl.tensor,
    topk_weights_out_stride_m: tl.int64,
    num_tokens: int,
    capacity: int,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    KPERM: tl.constexpr,
):
    """Single-launch CUDA-graph-safe stager for SM90 MXFP4 / NVFP4 MegaMoE.

    Performs per-token full-hidden FP8 E4M3 quantization, replicates the FP32
    scale into the 4-column wire, optionally applies NVFP4 K-permutation
    (``KPERM=64``), copies routing metadata, and masks tail rows ``[n:cap)``
    with ``-1``.
    """
    row = tl.program_id(0).to(tl.int64)
    topk_offs = tl.arange(0, BLOCK_TOPK)
    topk_mask = topk_offs < TOPK
    topk_idx_out_stride_m_i64 = tl.cast(topk_idx_out_stride_m, tl.int64)

    if row >= num_tokens:
        if row < capacity:
            tl.store(
                topk_idx_out_ptr + row * topk_idx_out_stride_m_i64 + topk_offs,
                tl.full((BLOCK_TOPK,), -1, dtype=tl.int64),
                mask=topk_mask,
            )
        return

    # 保持 cols / dst_cols 为 int32，仅把标量 stride 提升为 int64 防止地址乘法溢出（D-08）。
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < HIDDEN
    x_stride_m_i64 = tl.cast(x_stride_m, tl.int64)
    x_stride_k_i64 = tl.cast(x_stride_k, tl.int64)
    x_val = tl.load(
        x_ptr + row * x_stride_m_i64 + cols * x_stride_k_i64,
        mask=col_mask,
        other=0.0,
    ).to(tl.float32)

    amax = tl.max(tl.abs(x_val), axis=0)
    scale = tl.maximum(tl.div_rn(amax, 448.0), 1.0e-30)
    q_val = tl.minimum(tl.maximum(tl.div_rn(x_val, scale), -448.0), 448.0).to(tl.float8e4nv)

    if KPERM == 64:
        # Inverse of pi(p) = 16*c + 8*i + 4*h + j for p = 32*i + 16*h + 4*c + j
        chunk = cols >> 6
        rem = cols & 63
        c = rem >> 4
        i = (rem >> 3) & 1
        h = (rem >> 2) & 1
        j = rem & 3
        dst_cols = (chunk << 6) | (i << 5) | (h << 4) | (c << 2) | j
    elif KPERM == 32:
        # Inverse of pi(p) = 16*a + 8*b + 4*h + j for p = 16*h + 8*a + 4*b + j
        chunk = cols >> 5
        rem = cols & 31
        ab = rem >> 3
        h = (rem >> 2) & 1
        j = rem & 3
        dst_cols = (chunk << 5) | (h << 4) | (ab << 2) | j
    else:
        dst_cols = cols

    x_q_stride_m_i64 = tl.cast(x_q_stride_m, tl.int64)
    x_q_stride_k_i64 = tl.cast(x_q_stride_k, tl.int64)
    tl.store(
        x_q_ptr + row * x_q_stride_m_i64 + dst_cols * x_q_stride_k_i64,
        q_val,
        mask=col_mask,
    )

    sf_offs = tl.arange(0, 4)
    tl.store(x_sf_ptr + row * tl.cast(x_sf_stride_m, tl.int64) + sf_offs, scale)

    ids = tl.load(topk_ids_ptr + row * tl.cast(topk_ids_stride_m, tl.int64) + topk_offs, mask=topk_mask, other=-1).to(
        tl.int64
    )
    wts = tl.load(
        topk_weights_ptr + row * tl.cast(topk_weights_stride_m, tl.int64) + topk_offs, mask=topk_mask, other=0.0
    ).to(tl.float32)
    tl.store(topk_idx_out_ptr + row * topk_idx_out_stride_m_i64 + topk_offs, ids, mask=topk_mask)
    tl.store(topk_weights_out_ptr + row * tl.cast(topk_weights_out_stride_m, tl.int64) + topk_offs, wts, mask=topk_mask)


@triton.jit(do_not_specialize=["num_tokens", "capacity"])
def _stage_fp4_megamoe_inputs_5120_kernel(
    x_ptr: tl.tensor,
    x_stride_m: tl.int64,
    x_q_ptr: tl.tensor,
    x_q_stride_m: tl.int64,
    x_sf_ptr: tl.tensor,
    x_sf_stride_m: tl.int64,
    topk_ids_ptr: tl.tensor,
    topk_ids_stride_m: tl.int64,
    topk_weights_ptr: tl.tensor,
    topk_weights_stride_m: tl.int64,
    topk_idx_out_ptr: tl.tensor,
    topk_idx_out_stride_m: tl.int64,
    topk_weights_out_ptr: tl.tensor,
    topk_weights_out_stride_m: tl.int64,
    num_tokens: int,
    capacity: int,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    TAIL_ROWS: tl.constexpr,
):
    """Fast-path SM90 MXFP4 stager specialized for contiguous H=5120 (zero power-of-2 waste)."""
    pid = tl.program_id(0).to(tl.int64)
    topk_offs = tl.arange(0, BLOCK_TOPK)
    topk_mask = topk_offs < TOPK
    topk_idx_out_stride_m_i64 = tl.cast(topk_idx_out_stride_m, tl.int64)

    if pid >= num_tokens:
        tail_idx = pid - tl.cast(num_tokens, tl.int64)
        # 保持 tail_offs 向量为 int32，仅把标量行基址与步长保持为 int64（D-08）。
        tail_base = tl.cast(num_tokens, tl.int64) + tail_idx * TAIL_ROWS
        tail_offs = tl.arange(0, TAIL_ROWS)
        tail_rem = tl.minimum(tl.cast(capacity, tl.int64) - tail_base, TAIL_ROWS).to(tl.int32)
        rmask = tail_offs < tail_rem
        tail_base_ptr = topk_idx_out_ptr + tail_base * topk_idx_out_stride_m_i64
        tl.store(
            tail_base_ptr + tail_offs[:, None] * topk_idx_out_stride_m_i64 + topk_offs[None, :],
            tl.full((TAIL_ROWS, BLOCK_TOPK), -1, dtype=tl.int64),
            mask=rmask[:, None] & topk_mask[None, :],
        )
        return

    row = pid
    c0 = tl.arange(0, 1024)
    x_row = x_ptr + row * tl.cast(x_stride_m, tl.int64)
    x0 = tl.load(x_row + c0).to(tl.float32)
    x1 = tl.load(x_row + (c0 + 1024)).to(tl.float32)
    x2 = tl.load(x_row + (c0 + 2048)).to(tl.float32)
    x3 = tl.load(x_row + (c0 + 3072)).to(tl.float32)
    x4 = tl.load(x_row + (c0 + 4096)).to(tl.float32)

    m01 = tl.maximum(tl.abs(x0), tl.abs(x1))
    m23 = tl.maximum(tl.abs(x2), tl.abs(x3))
    amax = tl.max(tl.maximum(tl.maximum(m01, m23), tl.abs(x4)), axis=0)
    scale = tl.maximum(tl.div_rn(amax, 448.0), 1.0e-30)

    xq_row = x_q_ptr + row * tl.cast(x_q_stride_m, tl.int64)
    tl.store(xq_row + c0, tl.minimum(tl.maximum(tl.div_rn(x0, scale), -448.0), 448.0).to(tl.float8e4nv))
    tl.store(xq_row + (c0 + 1024), tl.minimum(tl.maximum(tl.div_rn(x1, scale), -448.0), 448.0).to(tl.float8e4nv))
    tl.store(xq_row + (c0 + 2048), tl.minimum(tl.maximum(tl.div_rn(x2, scale), -448.0), 448.0).to(tl.float8e4nv))
    tl.store(xq_row + (c0 + 3072), tl.minimum(tl.maximum(tl.div_rn(x3, scale), -448.0), 448.0).to(tl.float8e4nv))
    tl.store(xq_row + (c0 + 4096), tl.minimum(tl.maximum(tl.div_rn(x4, scale), -448.0), 448.0).to(tl.float8e4nv))

    sf_offs = tl.arange(0, 4)
    tl.store(x_sf_ptr + row * tl.cast(x_sf_stride_m, tl.int64) + sf_offs, scale)

    ids = tl.load(topk_ids_ptr + row * tl.cast(topk_ids_stride_m, tl.int64) + topk_offs, mask=topk_mask, other=-1).to(
        tl.int64
    )
    wts = tl.load(
        topk_weights_ptr + row * tl.cast(topk_weights_stride_m, tl.int64) + topk_offs, mask=topk_mask, other=0.0
    ).to(tl.float32)
    tl.store(topk_idx_out_ptr + row * topk_idx_out_stride_m_i64 + topk_offs, ids, mask=topk_mask)
    tl.store(topk_weights_out_ptr + row * tl.cast(topk_weights_out_stride_m, tl.int64) + topk_offs, wts, mask=topk_mask)


__all__ = [
    "FlashInferGin",
    "init_flashinfer_gin_for_ep",
    "resolve_knob_cache_path",
    "select_gin_capacity",
    "stage_fp4_megamoe_inputs",
]
