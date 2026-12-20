from __future__ import annotations

import importlib.util
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist

from lightllm.distributed import dist_group_manager
from lightllm.utils.device_utils import is_sm100_gpu
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_NVLS_EXT_PATH = (
    Path(__file__).resolve().parents[3]
    / "cuda_kernel"
    / "dsv4_sm103"
    / "p2p_moe_mc_ext.so"
)
_AUTOTUNE_CACHE_PATH = os.getenv(
    "LIGHTLLM_TRTLLM_MOE_AUTOTUNE_CACHE",
    "/root/.cache/lightllm-b300/fi_trtllm_moe_autotune_1536.json",
)
_AUTOTUNE_LOADED = False
_NVLS_BUFFERS: Dict[tuple, Dict[str, Any]] = {}


@lru_cache(maxsize=1)
def _load_nvls_ext():
    if not _NVLS_EXT_PATH.is_file():
        return None
    spec = importlib.util.spec_from_file_location("p2p_moe_mc_ext", str(_NVLS_EXT_PATH))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def is_nvls_trtllm_moe_enabled() -> bool:
    return os.getenv("LIGHTLLM_TRTLLM_NVLS_MOE", "0").strip().lower() in ("1", "true", "yes", "on")


def use_sm103_nvls_trtllm_moe(
    quant_method: Any,
    *,
    is_prefill: bool = False,
    num_experts: Optional[int] = None,
    topk: Optional[int] = None,
    w13: Any = None,
) -> bool:
    if not is_nvls_trtllm_moe_enabled():
        return False
    if w13 is not None and getattr(w13, "_nvls_trtllm_state", None) is None:
        return False
    if quant_method is None or not is_sm100_gpu():
        return False
    if getattr(quant_method, "method_name", None) != "fp4fp8-b32-deepgemm":
        return False
    if num_experts is not None:
        ne = int(num_experts)
        if ne == 384:
            if topk is not None and int(topk) != 6:
                return False
        elif ne == 128 and not is_prefill:
            if topk is not None and int(topk) != 3:
                return False
        else:
            return False
    elif topk is not None and int(topk) not in (3, 6):
        return False
    group = getattr(dist_group_manager, "deepep_group", None)
    if group is None or dist.get_world_size(group) not in (4, 8):
        return False
    return _load_nvls_ext() is not None


def _ensure_autotune_loaded() -> None:
    global _AUTOTUNE_LOADED
    if _AUTOTUNE_LOADED:
        return
    _AUTOTUNE_LOADED = True
    try:
        from flashinfer.autotuner import AutoTuner

        for path in _AUTOTUNE_CACHE_PATH.split(":"):
            path = path.strip()
            if path and os.path.isfile(path):
                AutoTuner.get().load_configs(path)
                logger.info("Loaded FlashInfer TRTLLM-Gen MoE autotune cache from %s", path)
    except Exception as exc:
        logger.warning("Failed to load FlashInfer autotune cache %s: %s", _AUTOTUNE_CACHE_PATH, exc)


def get_or_create_nvls_trtllm_buffer(
    max_tokens_per_rank: int = 384,
    hidden: int = 5120,
    topk: int = 6,
) -> Dict[str, Any]:
    group = getattr(dist_group_manager, "deepep_group", None)
    if group is None:
        raise RuntimeError("NVLS TRTLLM-Gen MoE requires dist_group_manager.deepep_group")
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    assert world in (4, 8), f"NVLS TRTLLM-Gen MoE requires EP world_size in (4, 8), got {world}"

    topk = max(int(topk), 6)
    key = (id(group), int(max_tokens_per_rank), int(hidden), topk)
    buf = _NVLS_BUFFERS.get(key)
    if buf is not None:
        return buf

    import torch.distributed._symmetric_memory as symm_mem

    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    m_tot_max = max_tokens_per_rank * world
    sf_off = ((m_tot_max * hidden + 255) // 256) * 256
    topk_off = ((sf_off + m_tot_max * (hidden // 32) + 255) // 256) * 256
    ag_slot_bytes = ((topk_off + m_tot_max * topk * 4 + 255) // 256) * 256

    symm_ag = [symm_mem.empty((ag_slot_bytes,), dtype=torch.uint8, device=device) for _ in range(2)]
    hdl_ag = [symm_mem.rendezvous(b, group) for b in symm_ag]
    symm_rs = [symm_mem.empty((m_tot_max, hidden), dtype=torch.bfloat16, device=device) for _ in range(2)]
    hdl_rs = [symm_mem.rendezvous(b, group) for b in symm_rs]

    if hdl_ag[0].multicast_ptr == 0 or hdl_rs[0].multicast_ptr == 0:
        raise RuntimeError("NVLS multicast_ptr is 0 on this device/group")

    buf = {
        "symm_ag": symm_ag,
        "hdl_ag": hdl_ag,
        "symm_rs": symm_rs,
        "hdl_rs": hdl_rs,
        "ag_mc_ptrs": [int(h.multicast_ptr) for h in hdl_ag],
        "rs_mc_ptrs": [int(h.multicast_ptr) for h in hdl_rs],
        "sig_ptrs": tuple(int(p) for p in hdl_ag[0].signal_pad_ptrs),
        "ag_counter": torch.zeros(1, dtype=torch.int32, device=device),
        "ag_epoch": torch.ones(1, dtype=torch.int32, device=device),
        "rs_counter": torch.zeros(1, dtype=torch.int32, device=device),
        "rs_epoch": torch.ones(1, dtype=torch.int32, device=device),
        "sf_off": sf_off,
        "topk_off": topk_off,
        "max_tokens_per_rank": max_tokens_per_rank,
        "hidden": hidden,
        "topk": topk,
        "rank": rank,
        "world": world,
    }
    _NVLS_BUFFERS[key] = buf
    logger.info(
        "Initialized NVLS TRTLLM-Gen MoE double-buffer: max_tokens_per_rank=%d, hidden=%d, topk=%d, ag_mc=%s",
        max_tokens_per_rank,
        hidden,
        topk,
        [hex(p) for p in buf["ag_mc_ptrs"]],
    )
    return buf


def prepare_nvls_trtllm_weights(w13: Any, w2: Any) -> Dict[str, Any]:
    state = getattr(w13, "_nvls_trtllm_state", None)
    if state is not None:
        return state

    _ensure_autotune_loaded()
    from flashinfer import block_scale_interleave, reorder_rows_for_gated_act_gemm
    from flashinfer.quantization.fp4_quantization import (
        get_shuffle_matrix_a_row_indices,
        get_shuffle_matrix_sf_a_row_indices,
    )

    w13_q_raw, w13_sf_raw = w13.weight, w13.weight_scale
    w2_q_raw, w2_sf_raw = w2.weight, w2.weight_scale
    device = w13_q_raw.device

    num_local_experts = int(w13_q_raw.shape[0])
    inter = int(w13_q_raw.shape[1] // 2)
    hidden = int(w13_q_raw.shape[2] * 2)

    w13_q = w13_q_raw.contiguous().view(torch.uint8)
    w13_sf = w13_sf_raw.contiguous().view(torch.uint8)
    w2_q = w2_q_raw.contiguous().view(torch.uint8)
    w2_sf = w2_sf_raw.contiguous().view(torch.uint8)

    # LightLLM stores w13 as [gate | up]; FlashInfer TRTLLM-Gen expects [up | gate].
    w13_ug = torch.cat([w13_q[:, inter:, :], w13_q[:, :inter, :]], dim=1).contiguous()
    w13_sf_ug = torch.cat([w13_sf[:, inter:, :], w13_sf[:, :inter, :]], dim=1).contiguous()

    perm_cache = getattr(prepare_nvls_trtllm_weights, "_perm_cache", None)
    if perm_cache is None:
        perm_cache = {}
        prepare_nvls_trtllm_weights._perm_cache = perm_cache
    perm_key = (device, inter, hidden)
    perms = perm_cache.get(perm_key)
    if perms is None:
        ar_13 = torch.arange(2 * inter, dtype=torch.int64, device=device).unsqueeze(1)
        reord_13 = reorder_rows_for_gated_act_gemm(ar_13).squeeze(1)
        idx_w13 = reord_13[get_shuffle_matrix_a_row_indices(w13_ug[0], 128).to(device)]
        idx_w13_sf = reord_13[get_shuffle_matrix_sf_a_row_indices(w13_sf_ug[0], 128).to(device)]
        idx_w2 = get_shuffle_matrix_a_row_indices(w2_q[0], 128).to(device)
        idx_w2_sf = get_shuffle_matrix_sf_a_row_indices(w2_sf[0], 128).to(device)
        perms = (idx_w13, idx_w13_sf, idx_w2, idx_w2_sf)
        perm_cache[perm_key] = perms
    idx_w13, idx_w13_sf, idx_w2, idx_w2_sf = perms

    w13_shuf = w13_ug.index_select(1, idx_w13)
    w13_sf_shuf = block_scale_interleave(w13_sf_ug.index_select(1, idx_w13_sf)).view(
        num_local_experts, 2 * inter, hidden // 32
    )
    w2_shuf = w2_q.index_select(1, idx_w2)
    w2_sf_shuf = block_scale_interleave(w2_sf.index_select(1, idx_w2_sf)).view(
        num_local_experts, hidden, inter // 32
    )

    del w13_ug, w13_sf_ug

    state = {
        "w13_shuf": w13_shuf,
        "w13_sf_shuf_e4m3": w13_sf_shuf.view(torch.float8_e4m3fn),
        "w2_shuf": w2_shuf,
        "w2_sf_shuf_e4m3": w2_sf_shuf.view(torch.float8_e4m3fn),
        "num_local_experts": num_local_experts,
        "inter": inter,
        "hidden": hidden,
        "clamp_cache": {},
    }
    w13._nvls_trtllm_state = state

    if os.getenv("LIGHTLLM_MEGA_MOE_RELEASE_RAW_WEIGHTS", "1").strip() != "0":
        for t in (w13_q_raw, w13_sf_raw, w2_q_raw, w2_sf_raw):
            if t is not None and t.untyped_storage().size() > 0:
                t.untyped_storage().resize_(0)

    return state


def nvls_trtllm_moe_impl(
    hidden_states: torch.Tensor,
    w13: Any,
    w2: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    layer_idx: int,
    num_experts: int = 384,
    activation_clamp: Optional[float] = 10.0,
    shared_out: Optional[torch.Tensor] = None,
    is_prefill: bool = False,
    infer_state: Any = None,
    shared_ready_event: Optional[torch.cuda.Event] = None,
) -> torch.Tensor:
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe

    mod = _load_nvls_ext()
    assert mod is not None, "p2p_moe_mc_ext.so not loaded"

    state = getattr(w13, "_nvls_trtllm_state", None)
    if state is None:
        state = prepare_nvls_trtllm_weights(w13, w2)

    num_tokens = int(hidden_states.shape[0])
    hidden = state["hidden"]
    inter = state["inter"]
    num_local_experts = state["num_local_experts"]
    topk = int(topk_ids.shape[1])

    if is_prefill:
        max_cap = int(
            os.getenv(
                "LIGHTLLM_PREFILL_TRTLLM_NVLS_MAX_TOKENS",
                os.getenv("NUM_MAX_DISPATCH_TOKENS_PER_RANK_PREFILL", "16640"),
            )
            or "16640"
        )
    else:
        max_cap = int(os.getenv("LIGHTLLM_MEGA_MOE_MAX_TOKENS", "640") or "640")
    if max_cap <= 0:
        max_cap = 16640 if is_prefill else 640
    buf = get_or_create_nvls_trtllm_buffer(max_tokens_per_rank=max_cap, hidden=hidden, topk=topk)
    assert num_tokens <= buf["max_tokens_per_rank"], (
        f"NVLS TRTLLM-Gen MoE num_tokens={num_tokens} > max_tokens_per_rank={buf['max_tokens_per_rank']}"
    )

    rank = buf["rank"]
    world = buf["world"]
    slot = int(layer_idx) & 1
    if is_prefill:
        phase = 1 if int(layer_idx) >= 20 else 0
        counts = None
        if infer_state is not None:
            cache = getattr(infer_state, "_nvls_prefill_dp_counts", None)
            if cache is not None:
                counts = cache.get(phase)
        if counts is None:
            sync_group = getattr(dist_group_manager, "nvls_dp_sync_group", None)
            assert sync_group is not None, "Prefill NVLS TRTLLM-Gen MoE requires nvls_dp_sync_group"
            local_t = torch.tensor([num_tokens], dtype=torch.int64)
            gathered = [torch.empty(1, dtype=torch.int64) for _ in range(world)]
            dist.all_gather(gathered, local_t, group=sync_group)
            counts = [int(t.item()) for t in gathered]
            if infer_state is not None:
                cache = getattr(infer_state, "_nvls_prefill_dp_counts", None)
                if cache is None:
                    cache = {}
                    infer_state._nvls_prefill_dp_counts = cache
                cache[phase] = counts
        assert counts[rank] == num_tokens, f"NVLS Prefill rank={rank} count mismatch {counts[rank]} vs {num_tokens}"
        m_tot = sum(counts)
        if m_tot == 0:
            return shared_out if shared_out is not None else torch.empty_like(hidden_states)
        row_offset = sum(counts[:rank])
        tune_max = 133120 if world == 8 else 66560
    else:
        m_tot = num_tokens * world
        row_offset = rank * num_tokens
        if int(num_experts) == 128:
            tune_max = 2048 if world == 8 else 1024
        else:
            if world == 8:
                tune_max = 4096 if m_tot <= 4096 else 133120
            else:
                tune_max = 1536 if m_tot <= 1536 else 66560
    sf_off = buf["sf_off"]
    topk_off = buf["topk_off"]
    sig_ptrs = buf["sig_ptrs"]
    ag_push_fn = mod.p2p_mc_ag_push_off_w8 if world == 8 else mod.p2p_mc_ag_push_off
    ag_quant_push_fn = mod.p2p_mc_ag_quant_push_off_w8 if world == 8 else mod.p2p_mc_ag_quant_push_off
    rs_bf16_fn = mod.p2p_mc_rs_bf16_off_w8 if world == 8 else mod.p2p_mc_rs_bf16_off

    clamp_t = None
    if activation_clamp is not None:
        clamp_key = float(activation_clamp)
        clamp_t = state["clamp_cache"].get(clamp_key)
        if clamp_t is None:
            clamp_t = torch.full((num_local_experts,), clamp_key, dtype=torch.float32, device=hidden_states.device)
            state["clamp_cache"][clamp_key] = clamp_t

    topk_ids_c = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
    topk_w_c = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.float().contiguous()

    q_fp8 = getattr(hidden_states, "_sm103_fp8_q", None)
    moe_sf = getattr(hidden_states, "_sm103_moe_sf", None)
    if (
        q_fp8 is not None
        and moe_sf is not None
        and q_fp8.shape[0] == num_tokens
        and moe_sf.shape[0] == num_tokens
        and q_fp8.is_contiguous()
        and moe_sf.is_contiguous()
    ):
        ag_push_fn(
            q_fp8,
            moe_sf,
            topk_ids_c,
            topk_w_c,
            num_tokens,
            rank,
            row_offset,
            buf["ag_mc_ptrs"][slot],
            sf_off,
            topk_off,
            *sig_ptrs,
            buf["ag_counter"],
            buf["ag_epoch"],
        )
    elif is_prefill and num_tokens >= 512 and hidden_states.dtype == torch.bfloat16:
        import flashinfer
        x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        q_fi, sf_fi = flashinfer.mxfp8_quantize(x_c, is_sf_swizzled_layout=False)
        ag_push_fn(
            q_fi,
            sf_fi,
            topk_ids_c,
            topk_w_c,
            num_tokens,
            rank,
            row_offset,
            buf["ag_mc_ptrs"][slot],
            sf_off,
            topk_off,
            *sig_ptrs,
            buf["ag_counter"],
            buf["ag_epoch"],
        )
    else:
        x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        ag_quant_push_fn(
            x_c,
            topk_ids_c,
            topk_w_c,
            num_tokens,
            rank,
            row_offset,
            buf["ag_mc_ptrs"][slot],
            sf_off,
            topk_off,
            *sig_ptrs,
            buf["ag_counter"],
            buf["ag_epoch"],
        )

    symm_ag_s = buf["symm_ag"][slot]
    x_all = symm_ag_s[: m_tot * hidden].view(torch.float8_e4m3fn).view(m_tot, hidden)
    sf_all = symm_ag_s[sf_off : sf_off + m_tot * (hidden // 32)].view(torch.float8_e4m3fn).view(m_tot, hidden // 32)
    topk_all = symm_ag_s[topk_off : topk_off + m_tot * topk * 4].view(torch.int32).view(m_tot, topk)
    rs_view = buf["symm_rs"][slot][:m_tot]

    trtllm_fp4_block_scale_routed_moe(
        topk_all,
        None,
        x_all,
        sf_all,
        state["w13_shuf"],
        state["w13_sf_shuf_e4m3"],
        None,
        None,
        None,
        clamp_t,
        state["w2_shuf"],
        state["w2_sf_shuf_e4m3"],
        None,
        None,
        None,
        None,
        int(num_experts),
        topk,
        None,
        None,
        inter,
        rank * num_local_experts,
        num_local_experts,
        None,
        0,
        True,
        True,
        3,
        None,
        rs_view,
        tune_max_num_tokens=tune_max,
    )

    output = torch.empty_like(hidden_states)
    if shared_ready_event is not None:
        torch.cuda.current_stream(hidden_states.device).wait_event(shared_ready_event)
    sh_c = None
    if shared_out is not None:
        sh_c = shared_out if shared_out.is_contiguous() else shared_out.contiguous()
    rs_bf16_fn(
        output,
        sh_c,
        num_tokens,
        rank,
        row_offset,
        buf["rs_mc_ptrs"][slot],
        *sig_ptrs,
        buf["rs_counter"],
        buf["rs_epoch"],
    )
    return output
