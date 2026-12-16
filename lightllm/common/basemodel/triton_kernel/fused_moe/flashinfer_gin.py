"""Hopper dual-node CuTeDSL MegaMoE for B128 main and DSpark experts."""

import os
from pathlib import Path

import torch
import torch.distributed as dist

from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
    lightllm_per_token_group_quant_fp8,
)
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


class FlashInferGin:
    # All EP ranks must use the same capacity, even on an empty local microbatch.
    def __init__(self, capacity, role):
        # Overlay the pinned SM90 package without replacing FlashInfer sampling.
        import flashinfer

        tree = os.getenv("LIGHTLLM_FLASHINFER_MOE_TREE")
        if tree and tree not in flashinfer.__path__:
            flashinfer.__path__.insert(0, tree)
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe import (
            get_symm_buffer_for_hopper_fp8_mega_moe,
            hopper_fp8_mega_moe,
        )

        self.rank = dist.get_rank()
        self.role = role
        self.capacity = capacity
        self.experts, self.topk = (128, 3) if role == "draft" else (384, 6)
        cache = Path(__file__).resolve().parents[3] / "all_kernel_configs/flashinfer_gin/h100_ep16_b128.json"
        if cache.is_file() and torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3":
            os.environ.setdefault("FLASHINFER_MOE_EP_KNOB_CACHE", str(cache))
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.knob_cache import resolve_knobs

        knobs, source = resolve_knobs(
            dtype="fp8_e4m3", fp8_scale_mode="blockwise", world_size=16, hidden=5120,
            intermediate=2304, num_experts=self.experts, topk=self.topk, max_tokens=capacity,
            gate_up_clamp=10.0, ranks_per_node=8,
        )
        if self.rank == 0:
            logger.info("FI_GIN role=%s cap=%d knobs=%s %s", role, capacity, source, knobs)
        self.launched = False
        self.launch = hopper_fp8_mega_moe
        logger.info("FI_GIN init rank=%d role=%s cap=%d nccl=%s", self.rank, role, capacity, torch.cuda.nccl.version())
        # Leave SMs for cache and transfer streams during eager prefill.
        if role != "draft" and os.getenv("LIGHTLLM_GIN_TRACE") == "1":
            self._trace_stages()
        self.buf = get_symm_buffer_for_hopper_fp8_mega_moe(
            self.experts, capacity, self.topk, 5120, 2304, self.rank, 16,
            kind="fp8_e4m3",
            fp8_scale_mode="blockwise",
            gate_up_clamp=10.0,
            ranks_per_node=8,
            enable_nccl_gin=True,
            cluster_scale=0.90 if role == "prefill" else None,
        )
        self.buf.topk_weights.zero_()
        logger.info("FI_GIN ready rank=%d role=%s cap=%d", self.rank, role, capacity)

    def _trace_stages(self):
        # FlashInfer records the GPU timer in pinned memory, indexed by CTA
        # and phase. Snapshot only these timestamps, including during a stall.
        import threading
        import time
        from pathlib import Path

        stamps = torch.zeros((256, 64), dtype=torch.int32, pin_memory=True)
        self._progress = stamps
        os.environ["MEGA_GIN_DEBUG_ADDR"] = str(stamps.data_ptr())
        dst = Path(os.environ["RUN_DIR"]) / f"gin-progress-{self.rank}.bin"

        def record():
            view = stamps.numpy()
            while True:
                time.sleep(3)
                tmp = dst.with_suffix(".tmp")
                tmp.write_bytes(view.tobytes())
                tmp.replace(dst)

        threading.Thread(target=record, name="gin-progress", daemon=True).start()

    @torch.no_grad()
    def prepare(self, w13, w2):
        local = self.experts // 16
        if hasattr(w13, "_fi_gin_weights"):
            return
        gate_up, s13 = w13.weight, w13.weight_scale
        down, s2 = w2.weight, w2.weight_scale
        if (gate_up.shape != (local, 4608, 5120) or down.shape != (local, 5120, 2304)
                or s13.shape != (local, 36, 40) or s2.shape != (local, 40, 18)
                or gate_up.dtype != torch.float8_e4m3fn or down.dtype != gate_up.dtype
                or s13.dtype != torch.float32 or s2.dtype != torch.float32):
            raise ValueError(f"FI_GIN expected SM90 FP8 B128, got {[(t.shape, t.dtype) for t in (gate_up,s13,down,s2)]}")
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

    def run(self, x, w13, ids, weights, limit, alloc):
        n = x.shape[0]
        if n > self.capacity or x.shape[1] != 5120 or ids.shape != (n, self.topk) or limit != 10.0:
            raise ValueError(f"Unexpected FI_GIN forward {x.shape} ids={ids.shape} limit={limit}")
        b = self.buf
        if n:
            lightllm_per_token_group_quant_fp8(
                x=x, group_size=128, x_q=b.x[:n], x_s=b.x_sf[:n], eps=1e-4, dtype=b.x.dtype,
                topk_ids=ids, topk_weights=weights, topk_ids_out=b.topk_idx[:n],
                topk_weights_out=b.topk_weights[:n], use_packed_ue8m0=False,
            )
        if n < self.capacity:
            b.topk_idx[n:].fill_(-1)
        out = alloc(x.shape, device=x.device, dtype=x.dtype)
        w1, w2 = w13._fi_gin_weights
        # The public frontend skips n=0. An idle rank must still participate
        # in dispatch/combine for other ranks, with all local routes masked.
        if n:
            self.launch(out, w1, w2, b, num_tokens=n, sync=False)
        else:
            self.launch(None, w1, w2, b, num_tokens=self.capacity, sync=False)
        if not self.launched and not torch.cuda.is_current_stream_capturing():
            logger.info("FI_GIN launched rank=%d role=%s n=%d cap=%d B128 topk=%d", self.rank, self.role, n, self.capacity, self.topk)
            self.launched = True
        return out
