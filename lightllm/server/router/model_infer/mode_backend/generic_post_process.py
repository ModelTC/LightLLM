import os
import threading
import numpy as np
import torch
import triton
import triton.language as tl
from typing import List, Optional, Tuple
from lightllm.common.basemodel.triton_kernel.post_process.apply_penalty import apply_penalty
from lightllm.common.basemodel.triton_kernel.post_process.apply_penalty_gpu_cache import apply_penalty_gpu_cache
from lightllm.common.basemodel.triton_kernel.post_process.apply_invalid_token import apply_invalid_token_ids
from lightllm.common.basemodel.triton_kernel.local_vocab_topk import local_vocab_greedy_logprob, local_vocab_ranked_topk
from lightllm.common.basemodel.triton_kernel.post_process.apply_constraint_mask import apply_constraint_mask
from lightllm.server.router.model_infer.infer_batch import InferReq, g_infer_context
from lightllm.server.router.model_infer.pin_mem_manager import g_pin_mem_manager
from lightllm.utils.envs_utils import get_env_start_args

_TLS_FAST_FLAGS = threading.local()


@triton.jit
def _categorical_sample_partial(
    logits,
    stride_b: tl.constexpr,
    temperatures,
    row_seeds,
    row_offsets,
    scratch_f32,
    winners,
    vocab: tl.constexpr,
    chunks: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    # Each block processes BLOCK_Q * 4 tokens using one Philox rand4x call per quartet (4x less RNG ALU).
    b = tl.program_id(0)
    chunk = tl.program_id(1)
    q = chunk * BLOCK_Q + tl.arange(0, BLOCK_Q)
    base_v = q * 4

    seed = tl.load(row_seeds + b)
    base_offset = tl.load(row_offsets + b)
    u0, u1, u2, u3 = tl.rand4x(seed, base_offset + q.to(tl.int64))

    if HAS_TEMP:
        inv_temp = 1.0 / tl.load(temperatures + b)
    else:
        inv_temp = 1.0

    row_ptr = logits + b * stride_b

    # Quartet lane 0
    v0 = base_v
    m0 = v0 < vocab
    s0 = tl.where(m0, tl.load(row_ptr + v0, mask=m0, other=-float("inf")).to(tl.float32) * inv_temp, -float("inf"))
    f0 = s0 > -float("inf")
    g0 = -tl.log(tl.maximum(-tl.log(tl.maximum(u0, 1e-20)), 1e-20))
    p0 = tl.where(f0, s0 + g0, -float("inf"))

    # Quartet lane 1
    v1 = base_v + 1
    m1 = v1 < vocab
    s1 = tl.where(m1, tl.load(row_ptr + v1, mask=m1, other=-float("inf")).to(tl.float32) * inv_temp, -float("inf"))
    f1 = s1 > -float("inf")
    g1 = -tl.log(tl.maximum(-tl.log(tl.maximum(u1, 1e-20)), 1e-20))
    p1 = tl.where(f1, s1 + g1, -float("inf"))

    # Quartet lane 2
    v2 = base_v + 2
    m2 = v2 < vocab
    s2 = tl.where(m2, tl.load(row_ptr + v2, mask=m2, other=-float("inf")).to(tl.float32) * inv_temp, -float("inf"))
    f2 = s2 > -float("inf")
    g2 = -tl.log(tl.maximum(-tl.log(tl.maximum(u2, 1e-20)), 1e-20))
    p2 = tl.where(f2, s2 + g2, -float("inf"))

    # Quartet lane 3
    v3 = base_v + 3
    m3 = v3 < vocab
    s3 = tl.where(m3, tl.load(row_ptr + v3, mask=m3, other=-float("inf")).to(tl.float32) * inv_temp, -float("inf"))
    f3 = s3 > -float("inf")
    g3 = -tl.log(tl.maximum(-tl.log(tl.maximum(u3, 1e-20)), 1e-20))
    p3 = tl.where(f3, s3 + g3, -float("inf"))

    # Online logsumexp across all 4 lanes
    q_max = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
    chunk_max = tl.max(q_max, axis=0)
    q_sum = (
        tl.where(f0, tl.exp(s0 - chunk_max), 0.0)
        + tl.where(f1, tl.exp(s1 - chunk_max), 0.0)
        + tl.where(f2, tl.exp(s2 - chunk_max), 0.0)
        + tl.where(f3, tl.exp(s3 - chunk_max), 0.0)
    )
    chunk_sum = tl.sum(q_sum, axis=0)

    # Best Gumbel-perturbed token across all 4 lanes (tie-break to lowest token id)
    best_p = p0
    best_v = tl.where(m0, v0, 2147483647)
    best_s = s0

    take1 = (p1 > best_p) | ((p1 == best_p) & m1 & (v1 < best_v))
    best_p = tl.where(take1, p1, best_p)
    best_v = tl.where(take1, v1, best_v)
    best_s = tl.where(take1, s1, best_s)

    take2 = (p2 > best_p) | ((p2 == best_p) & m2 & (v2 < best_v))
    best_p = tl.where(take2, p2, best_p)
    best_v = tl.where(take2, v2, best_v)
    best_s = tl.where(take2, s2, best_s)

    take3 = (p3 > best_p) | ((p3 == best_p) & m3 & (v3 < best_v))
    best_p = tl.where(take3, p3, best_p)
    best_v = tl.where(take3, v3, best_v)
    best_s = tl.where(take3, s3, best_s)

    chunk_best = tl.max(best_p, axis=0)
    chunk_win = tl.min(tl.where((best_p == chunk_best) & (best_v < vocab), best_v, 2147483647), axis=0)
    chunk_win_logit = tl.max(tl.where(best_v == chunk_win, best_s, -float("inf")), axis=0)

    # scratch_f32 layout: [4, batch, chunks] => (maxima, sums, best_scores, winner_logits)
    plane = tl.num_programs(0) * chunks
    out_off = b * chunks + chunk
    tl.store(scratch_f32 + out_off, chunk_max)
    tl.store(scratch_f32 + plane + out_off, chunk_sum)
    tl.store(scratch_f32 + 2 * plane + out_off, chunk_best)
    tl.store(scratch_f32 + 3 * plane + out_off, chunk_win_logit)
    tl.store(winners + out_off, chunk_win)


@triton.jit
def _categorical_sample_finish(
    scratch_f32,
    winners,
    out_token_ids,
    out_logprobs,
    batch_size,
    chunks: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.arange(0, BLOCK_C)
    valid = c < chunks
    plane = batch_size * chunks
    row_base = b * chunks + c

    m = tl.load(scratch_f32 + row_base, mask=valid, other=-float("inf"))
    s = tl.load(scratch_f32 + plane + row_base, mask=valid, other=0.0)
    bs = tl.load(scratch_f32 + 2 * plane + row_base, mask=valid, other=-float("inf"))
    wl = tl.load(scratch_f32 + 3 * plane + row_base, mask=valid, other=-float("inf"))
    w = tl.load(winners + row_base, mask=valid, other=2147483647)

    row_max = tl.max(m, axis=0)
    row_sum = tl.sum(tl.where((m > -float("inf")) & valid, s * tl.exp(m - row_max), 0.0), axis=0)

    best_score = tl.max(bs, axis=0)
    win_id = tl.min(tl.where((bs == best_score) & valid, w, 2147483647), axis=0)
    win_logit = tl.max(tl.where((w == win_id) & valid, wl, -float("inf")), axis=0)

    logprob = tl.where(row_sum > 0.0, win_logit - (row_max + tl.log(row_sum)), -float("inf"))
    tl.store(out_token_ids + b, win_id.to(tl.int64))
    tl.store(out_logprobs + b, logprob)


def _advance_generator_seed_offset(generator: torch.Generator, increment: int) -> Tuple[int, int]:
    """Read (seed, offset) from a CUDA Philox generator and advance its CPU-tracked offset without GPU sync."""
    state = generator.get_state()
    seed_t, offset_t = state.view(torch.int64)
    cur_seed = int(seed_t.item())
    cur_offset = int(offset_t.item())
    aligned_inc = ((increment + 3) // 4) * 4
    new_offset = cur_offset + aligned_inc
    generator.set_state(torch.tensor([cur_seed, new_offset], dtype=torch.int64, device="cpu").view(torch.uint8))
    return cur_seed, cur_offset


def _fused_categorical_sample_from_logits(
    logits: torch.Tensor,
    reqs: List[InferReq],
    b_temperatures: Optional[torch.Tensor],
    exist_req_use_random_seed: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass temperature-scaled Gumbel-Max categorical sampling + exact normalized logprob."""
    batch, vocab = logits.shape
    device = logits.device
    quartets_per_row = (vocab + 3) // 4
    step_inc = ((quartets_per_row + 3) // 4) * 4

    rng_cpu = g_pin_mem_manager.alloc_pin_tensor("cat_sample_rng", 2 * batch, torch.int64)
    rng_np = rng_cpu.numpy()
    seeds_np = rng_np[:batch]
    offsets_np = rng_np[batch:]

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    default_gen = torch.cuda.default_generators[dev_idx]
    if not exist_req_use_random_seed:
        g_seed, g_offset = _advance_generator_seed_offset(default_gen, batch * step_inc)
        seeds_np[:] = g_seed
        offsets_np[:] = g_offset + np.arange(batch, dtype=np.int64) * step_inc
    else:
        unseeded_positions: List[int] = []
        gen_groups: List[Tuple[torch.Generator, List[int]]] = []
        gen_map = {}
        for i, req in enumerate(reqs):
            gen = req.generator if req is not None else None
            if gen is None:
                unseeded_positions.append(i)
            else:
                gid = id(gen)
                g_idx = gen_map.get(gid)
                if g_idx is None:
                    gen_map[gid] = len(gen_groups)
                    gen_groups.append((gen, [i]))
                else:
                    gen_groups[g_idx][1].append(i)
        if unseeded_positions:
            g_seed, g_offset = _advance_generator_seed_offset(default_gen, len(unseeded_positions) * step_inc)
            for k, pos in enumerate(unseeded_positions):
                seeds_np[pos] = g_seed
                offsets_np[pos] = g_offset + k * step_inc
        # Advance each unique seeded generator ONCE per step instead of once per verify row.
        for gen, positions in gen_groups:
            s_g, o_g = _advance_generator_seed_offset(gen, len(positions) * step_inc)
            for k, pos in enumerate(positions):
                seeds_np[pos] = s_g
                offsets_np[pos] = o_g + k * step_inc

    rng_gpu = rng_cpu.cuda(non_blocking=True)
    row_seeds = rng_gpu[:batch]
    row_offsets = rng_gpu[batch:]

    BLOCK_Q = 512  # 512 quartets = 2048 tokens/CTA
    chunks = triton.cdiv(vocab, BLOCK_Q * 4)
    scratch_f32 = torch.empty((4, batch, chunks), dtype=torch.float32, device=device)
    winners = torch.empty((batch, chunks), dtype=torch.int32, device=device)
    out_token_ids = torch.empty((batch,), dtype=torch.int64, device=device)
    out_logprobs = torch.empty((batch,), dtype=torch.float32, device=device)

    has_temp = b_temperatures is not None
    temp_arg = b_temperatures if has_temp else scratch_f32
    _categorical_sample_partial[(batch, chunks)](
        logits,
        logits.stride(0),
        temp_arg,
        row_seeds,
        row_offsets,
        scratch_f32,
        winners,
        vocab=vocab,
        chunks=chunks,
        HAS_TEMP=has_temp,
        BLOCK_Q=BLOCK_Q,
        num_warps=4,
    )
    _categorical_sample_finish[(batch,)](
        scratch_f32,
        winners,
        out_token_ids,
        out_logprobs,
        batch,
        chunks=chunks,
        BLOCK_C=max(16, triton.next_power_of_2(chunks)),
        num_warps=4,
    )
    return out_token_ids, out_logprobs


def _inspect_fast_sample_flags(reqs: List[InferReq]) -> Tuple[bool, bool, bool]:
    """Return (need_token_penalty, need_eos_penalty, all_temp_one) with O(unique_reqs) host checks."""
    need_token_penalty = False
    need_eos_penalty = False
    all_temp_one = True
    prev_req = None
    for req in reqs:
        if req is prev_req and prev_req is not None:
            continue
        prev_req = req
        if req is None:
            return True, True, False
        sp = getattr(req, "sampling_param", None)
        shm = getattr(sp, "shm_param", None) if sp is not None else None
        if shm is None:
            return True, True, False

        if not need_token_penalty:
            flag = getattr(req, "need_out_token_id_statistics", None)
            if flag is not None:
                need_token_penalty = bool(flag)
            else:
                need_token_penalty = not (
                    getattr(shm, "presence_penalty", 0.0) == 0.0
                    and getattr(shm, "frequency_penalty", 0.0) == 0.0
                    and getattr(shm, "repetition_penalty", 1.0) == 1.0
                )

        if not need_eos_penalty:
            out_token_len = req.get_cur_total_len() - req.shm_req.input_len
            if out_token_len < shm.min_new_tokens - 1:
                need_eos_penalty = True
            else:
                decay_after, decay_factor = shm.exponential_decay_length_penalty.to_tuple()
                if decay_factor != 1.0 and out_token_len > decay_after:
                    need_eos_penalty = True

        if all_temp_one and shm.temperature != 1.0:
            all_temp_one = False

    return need_token_penalty, need_eos_penalty, all_temp_one


def _apply_active_constraint_mask(
    logits: torch.Tensor,
    reqs: List[InferReq],
    b_req_idx: torch.Tensor,
    sampling_params_manager,
    b_mtp_index: Optional[torch.Tensor],
) -> None:
    """Copy only active constrained bitmask rows H2D instead of the full (max_req+1, width, words) table."""
    req_to_bitmask = sampling_params_manager.req_to_bitmask
    req_to_bitmask_enabled = sampling_params_manager.req_to_bitmask_enabled
    enabled_np = req_to_bitmask_enabled.numpy()
    slot_map = {}
    active_req_ids: List[int] = []
    for req in reqs:
        if req is None:
            continue
        r_idx = req.req_idx
        if r_idx not in slot_map and enabled_np[r_idx]:
            slot_map[r_idx] = len(active_req_ids)
            active_req_ids.append(r_idx)

    num_active = len(active_req_ids)
    if num_active == 0:
        return

    # Fall back to full-table copy only when at least half of all request slots are constrained.
    if num_active * 2 >= req_to_bitmask.shape[0]:
        apply_constraint_mask(
            logits=logits,
            b_req_idx=b_req_idx,
            req_to_bitmask=req_to_bitmask.cuda(non_blocking=True),
            req_to_bitmask_enabled=req_to_bitmask_enabled.cuda(non_blocking=True),
            vocab_size=sampling_params_manager.vocab_size,
            b_mtp_index=b_mtp_index,
        )
        return

    if num_active == 1:
        r0 = active_req_ids[0]
        compact_bitmask_gpu = req_to_bitmask[r0 : r0 + 1].cuda(non_blocking=True)
    else:
        width, words = req_to_bitmask.shape[1], req_to_bitmask.shape[2]
        compact_cpu = g_pin_mem_manager.alloc_pin_tensor(
            key="xgrammar_compact_bitmask",
            size=num_active * width * words,
            dtype=req_to_bitmask.dtype,
        ).view(num_active, width, words)
        for slot, r_idx in enumerate(active_req_ids):
            compact_cpu[slot].copy_(req_to_bitmask[r_idx])
        compact_bitmask_gpu = compact_cpu.cuda(non_blocking=True)

    compact_req_idx = g_pin_mem_manager.gen_from_list(
        key="xgrammar_compact_req_idx",
        data=[slot_map.get(req.req_idx, num_active) if req is not None else num_active for req in reqs],
        dtype=torch.int32,
    ).cuda(non_blocking=True)
    compact_enabled = g_pin_mem_manager.gen_from_list(
        key="xgrammar_compact_enabled",
        data=[True] * num_active + [False],
        dtype=torch.bool,
    ).cuda(non_blocking=True)
    apply_constraint_mask(
        logits=logits,
        b_req_idx=compact_req_idx,
        req_to_bitmask=compact_bitmask_gpu,
        req_to_bitmask_enabled=compact_enabled,
        vocab_size=sampling_params_manager.vocab_size,
        b_mtp_index=b_mtp_index,
    )


def sample(
    logits: torch.Tensor,
    reqs: List[InferReq],
    eos_id: List[int] = [2],
    has_output=None,
    b_mtp_index: Optional[torch.Tensor] = None,
):
    sampling_params_manager = g_infer_context.req_manager.req_sampling_params_manager
    _TLS_FAST_FLAGS.result = None
    (
        b_req_idx,
        b_temperatures,
        b_top_ps,
        b_top_ks,
        b_length_penalty_param,
        b_mask_eos_reqs,
        invalid_token_ids,
        cu_invalid_token_num,
        is_all_greedy,
        has_invalid_token_ids,
        skip_top_k,
        skip_top_p,
        exist_req_use_random_seed,
        has_output_constraints,
    ) = _get_post_sample_tensors(reqs, sampling_params_manager, has_output)

    cached_flags = _TLS_FAST_FLAGS.result
    _TLS_FAST_FLAGS.result = None
    if cached_flags is not None:
        need_token_penalty, need_eos_penalty, all_temp_one = cached_flags
    else:
        need_token_penalty, need_eos_penalty, all_temp_one = _inspect_fast_sample_flags(reqs)

    if need_token_penalty or need_eos_penalty:
        if logits.dtype != torch.float32:
            logits = logits.float()
        eos_ids = g_pin_mem_manager.gen_from_list(key="eos_ids", data=eos_id, dtype=torch.int32).cuda(non_blocking=True)
        if sampling_params_manager.penalty_counter_mode == "cpu_counter":
            (
                p_token_ids,
                p_token_counts,
                p_cumsum_seq_len,
            ) = sampling_params_manager.gen_cpu_out_token_counter_sampling_params(req_objs=reqs)

            apply_penalty(
                Logits=logits,
                b_req_idx=b_req_idx,
                b_length_penalty_param=b_length_penalty_param,
                b_mask_eos_reqs=b_mask_eos_reqs,
                p_token_ids=p_token_ids,
                p_token_counts=p_token_counts,
                p_cumsum_seq_len=p_cumsum_seq_len,
                eos_ids=eos_ids,
                sampling_params_manager=sampling_params_manager,
            )
        elif need_token_penalty and need_eos_penalty:
            apply_penalty_gpu_cache(
                Logits=logits,
                b_req_idx=b_req_idx,
                b_length_penalty_param=b_length_penalty_param,
                b_mask_eos_reqs=b_mask_eos_reqs,
                eos_ids=eos_ids,
                sampling_params_manager=sampling_params_manager,
            )
        else:
            apply_penalty_gpu_cache(
                Logits=logits,
                b_req_idx=b_req_idx,
                b_length_penalty_param=b_length_penalty_param,
                b_mask_eos_reqs=b_mask_eos_reqs,
                eos_ids=eos_ids,
                sampling_params_manager=sampling_params_manager,
                skip_token_penalty=not need_token_penalty,
                skip_eos_penalty=not need_eos_penalty,
            )

    if has_invalid_token_ids:
        apply_invalid_token_ids(
            Logits=logits,
            invalid_token_ids=invalid_token_ids,
            cu_invalid_token_num=cu_invalid_token_num,
        )

    # Apply hard constraints after all penalties. Since temperature > 0, (-inf) / temp == -inf,
    # allowing downstream FlashInfer/Triton kernels to fuse temperature scaling without extra passes.
    if has_output_constraints:
        _apply_active_constraint_mask(
            logits=logits,
            reqs=reqs,
            b_req_idx=b_req_idx,
            sampling_params_manager=sampling_params_manager,
            b_mtp_index=b_mtp_index,
        )

    if is_all_greedy:
        if not all_temp_one:
            if logits.dtype != torch.float32:
                logits = logits.float()
            logits.div_(b_temperatures.view((-1, 1)))
        return local_vocab_greedy_logprob(logits)

    sampling_backend = getattr(get_env_start_args(), "sampling_backend", "triton")
    is_fast_cuda_logits = logits.is_cuda and logits.dtype in (torch.float32, torch.bfloat16) and logits.is_contiguous()

    if skip_top_k and skip_top_p:
        # topk 等于整个词表，topp 等于1.0，等价于不进行topk topp过滤，直接进行随机采样
        if sampling_backend == "flashinfer" and is_fast_cuda_logits and torch.version.cuda:
            return _fused_categorical_sample_from_logits(
                logits=logits,
                reqs=reqs,
                b_temperatures=None if all_temp_one else b_temperatures,
                exist_req_use_random_seed=exist_req_use_random_seed,
            )
        if logits.dtype != torch.float32:
            logits = logits.float()
        if not all_temp_one:
            logits.div_(b_temperatures.view((-1, 1)))
        probs = torch.softmax(logits, dim=-1)
        batch_next_token_ids = _random_sample(probs, reqs, exist_req_use_random_seed)
        batch_next_token_probs = torch.gather(probs, dim=1, index=batch_next_token_ids.view(-1, 1))
        return batch_next_token_ids.view(-1), torch.log(batch_next_token_probs).view(-1)

    else:
        if sampling_backend == "flashinfer" and is_fast_cuda_logits and torch.version.cuda:
            from flashinfer.sampling import softmax as fi_softmax

            probs = fi_softmax(logits, temperature=1.0 if all_temp_one else b_temperatures)
        else:
            if logits.dtype != torch.float32:
                logits = logits.float()
            if not all_temp_one:
                logits.div_(b_temperatures.view((-1, 1)))
            probs = torch.softmax(logits, dim=-1)
        batch_next_token_ids, batch_next_token_logprobs = _top_p_top_k_sample(
            reqs, probs, b_top_ps, b_top_ks, exist_req_use_random_seed
        )
        return batch_next_token_ids.view(-1), batch_next_token_logprobs.view(-1)


def _top_p_top_k(probs: torch.Tensor, top_ps: torch.Tensor, top_ks: torch.Tensor):
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)

    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort[(probs_sum - probs_sort) > top_ps.view(-1, 1)] = 0.0

    probs_sort[torch.arange(0, probs.shape[-1], device="cuda").view(1, -1) >= top_ks.view(-1, 1)] = 0.0

    return probs_sort, probs_idx


def _flashinfer_partitioned_seeded_sample(
    reqs: List[InferReq],
    probs: torch.Tensor,
    b_top_ps: torch.Tensor,
    b_top_ks: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Partition unseeded and per-generator seeded rows onto zero-copy FlashInfer indexed sampling."""
    from flashinfer.sampling import top_k_top_p_sampling_from_probs

    unseeded_rows: List[int] = []
    seeded_groups: List[Tuple[torch.Generator, List[int]]] = []
    gen_to_group_idx = {}

    for row_idx, req in enumerate(reqs):
        gen = req.generator if req is not None else None
        if gen is None:
            unseeded_rows.append(row_idx)
        else:
            gid = id(gen)
            g_idx = gen_to_group_idx.get(gid)
            if g_idx is None:
                gen_to_group_idx[gid] = len(seeded_groups)
                seeded_groups.append((gen, [row_idx]))
            else:
                seeded_groups[g_idx][1].append(row_idx)

    # Pack all partitioned row indices in one H2D copy to avoid per-group DMA and ring-buffer pressure.
    packed_indices: List[int] = []
    slices: List[Tuple[Optional[torch.Generator], int, int]] = []
    if unseeded_rows:
        start = len(packed_indices)
        packed_indices.extend(unseeded_rows)
        slices.append((None, start, len(packed_indices)))
    for gen, rows in seeded_groups:
        start = len(packed_indices)
        packed_indices.extend(rows)
        slices.append((gen, start, len(packed_indices)))

    indices_gpu = g_pin_mem_manager.gen_from_list(
        key="fi_seeded_partition_idx",
        data=packed_indices,
        dtype=torch.int32,
    ).cuda(non_blocking=True)

    sampled_parts = []
    for gen, start, end in slices:
        sub_idx = indices_gpu[start:end]
        sampled = top_k_top_p_sampling_from_probs(
            probs,
            b_top_ks,
            b_top_ps,
            indices=sub_idx,
            filter_apply_order="joint",
            check_nan=False,
            generator=gen,
        )
        sampled_parts.append(sampled)

    packed_sampled = sampled_parts[0] if len(sampled_parts) == 1 else torch.cat(sampled_parts, dim=0)
    out_ids = torch.empty(probs.size(0), dtype=torch.int64, device=probs.device)
    out_ids.scatter_(0, indices_gpu.long(), packed_sampled.to(torch.int64))
    out_probs = torch.gather(probs, dim=1, index=out_ids.view(-1, 1))
    return out_ids, torch.log(out_probs).view(-1)


def warmup_sampling_backend(sampling_backend: Optional[str] = None) -> bool:
    """Pre-build lazy JIT sampling kernels before the server reports ready."""
    backend = get_env_start_args().sampling_backend if sampling_backend is None else sampling_backend
    if backend != "flashinfer":
        return False
    if not (torch.cuda.is_available() and torch.version.cuda):
        return False

    from flashinfer.sampling import top_k_top_p_sampling_from_probs

    device = torch.device("cuda")
    rng_state = torch.cuda.get_rng_state(device) if torch.cuda.is_initialized() else None
    try:
        probs = torch.full((1, 128), 1.0 / 128.0, dtype=torch.float32, device=device)
        top_ks = torch.tensor([16], dtype=torch.int32, device=device)
        top_ps = torch.tensor([0.9], dtype=torch.float32, device=device)
        top_k_top_p_sampling_from_probs(
            probs,
            top_ks,
            top_ps,
            filter_apply_order="joint",
            check_nan=False,
        )
        try:
            from flashinfer.sampling import softmax as fi_softmax

            fi_softmax(probs, temperature=1.0)
        except Exception:
            pass
        torch.cuda.current_stream().synchronize()
    finally:
        if rng_state is not None:
            torch.cuda.set_rng_state(rng_state, device)
    return True


def _top_p_top_k_sample(
    reqs: List[InferReq],
    probs: torch.Tensor,
    b_top_ps: torch.Tensor,
    b_top_ks: torch.Tensor,
    exist_req_use_random_seed: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sampling_backend = getattr(get_env_start_args(), "sampling_backend", "triton")

    if sampling_backend == "flashinfer" and exist_req_use_random_seed and probs.is_cuda and torch.version.cuda:
        max_k = max(req.sampling_param.shm_param.top_k for req in reqs)
        if 1 < max_k <= 32 and probs.size(1) >= 32768 and probs.dtype == torch.float32 and probs.is_contiguous():
            values, ids = local_vocab_ranked_topk(probs, max_k)
            # CUDA's batched row scan uses the same reduction tree for its first 32 elements.
            # A single row selects a separate CUB scan and needs its original width.
            scan_input = values
            if probs.size(0) == 1:
                scan_input = torch.zeros_like(probs)
                scan_input[:, :max_k].copy_(values)
            mass = scan_input.cumsum(dim=-1)[:, :max_k] - values
            ranks = torch.arange(max_k, device=probs.device)
            values.masked_fill_((mass > b_top_ps[:, None]) | (ranks >= b_top_ks[:, None]), 0)
            # Preserve both global and per-request generator advancement, including
            # repeated DSpark verification rows for the same request.
            index = _random_sample(values, reqs, True, noise_like=probs).view(-1, 1)
            return ids.gather(1, index).view(-1), values.gather(1, index).log().view(-1)

        if (
            max_k > 32
            and probs.dtype == torch.float32
            and probs.is_contiguous()
            and os.getenv("LIGHTLLM_FLASHINFER_LEGACY_SEEDED_SORT", "0") != "1"
        ):
            return _flashinfer_partitioned_seeded_sample(reqs, probs, b_top_ps, b_top_ks)

    # Keep explicit request generators on the seed-aware sampler.
    if sampling_backend == "triton" or (sampling_backend == "flashinfer" and exist_req_use_random_seed):
        probs_sort, probs_idx = _top_p_top_k(probs, b_top_ps, b_top_ks)
        if not exist_req_use_random_seed:
            sampled_index = torch.multinomial(probs_sort, num_samples=1, replacement=True)
        else:
            sampled_index = _random_sample(probs_sort, reqs, exist_req_use_random_seed).view(-1, 1)
        next_token_ids = torch.gather(probs_idx, dim=1, index=sampled_index)
        next_token_logprobs = torch.log(torch.gather(probs_sort, dim=1, index=sampled_index))
        return next_token_ids.view(-1), next_token_logprobs.view(-1)

    elif sampling_backend == "flashinfer":
        from flashinfer.sampling import top_k_top_p_sampling_from_probs

        batch_next_token_ids = top_k_top_p_sampling_from_probs(
            probs,
            b_top_ks,
            b_top_ps,
            filter_apply_order="joint",
            check_nan=False,
        )
        int64_batch_next_token_ids = batch_next_token_ids.to(torch.int64)
        batch_next_token_probs = torch.gather(probs, dim=1, index=int64_batch_next_token_ids.view(-1, 1))
        return int64_batch_next_token_ids.view(-1), torch.log(batch_next_token_probs).view(-1)
    else:
        assert False, "Unsupported sampling backend for top_p_top_k_sample"


def _random_sample(probs: torch.Tensor, reqs: List[InferReq], exist_req_use_random_seed: bool, *, noise_like=None):
    q = torch.empty_like(probs if noise_like is None else noise_like)
    q.exponential_()
    if exist_req_use_random_seed:
        for i, req in enumerate(reqs):
            if req.generator is not None:
                q[i].exponential_(generator=req.generator)
    return probs.div(q[:, : probs.size(1)] if noise_like is not None else q).argmax(dim=-1).view(-1)


def _get_post_sample_tensors(reqs: List[InferReq], sampling_params_manager, has_output=None):
    """Collect per-logit sampling parameters and fill each request's masks once."""
    batch = len(reqs)
    # Five 32-bit fields followed by one dense bool field, packed directly into pinned memory.
    sampling_cpu = g_pin_mem_manager.alloc_pin_tensor("post_sample_fields", 21 * batch, torch.uint8)
    sampling_array = sampling_cpu.numpy()
    req_idx_np = sampling_array[0 : 4 * batch].view("int32")
    temp_np = sampling_array[4 * batch : 8 * batch].view("float32")
    top_p_np = sampling_array[8 * batch : 12 * batch].view("float32")
    top_k_np = sampling_array[12 * batch : 16 * batch].view("int32")
    len_pen_np = sampling_array[16 * batch : 20 * batch].view("int32")
    mask_eos_np = sampling_array[20 * batch :].view("bool")

    is_all_greedy = True
    skip_top_k = True
    skip_top_p = True
    exist_req_use_random_seed = False
    has_output_constraints = False
    need_token_penalty = False
    need_eos_penalty = False
    all_temp_one = True

    bitmask_enabled_tensor = sampling_params_manager.req_to_bitmask_enabled
    bitmask_enabled_np = bitmask_enabled_tensor.numpy() if bitmask_enabled_tensor is not None else None
    any_constraint_obj = False

    # invalid token ids
    invalid_token_ids: List[int] = []
    has_invalid_token_ids = False
    cu_invalid_token_num = [0]
    invalid_token_num_start = 0

    prev_req = None
    cur_req_idx = 0
    cur_temp = 1.0
    cur_top_p = 1.0
    cur_top_k = 1
    cur_len_pen = 0
    cur_mask_eos = False
    cur_invalid: List[int] = []
    cur_invalid_len = 0

    for i, req_obj in enumerate(reqs):
        if req_obj is not prev_req:
            prev_req = req_obj
            sample_param = req_obj.sampling_param
            shm_param = sample_param.shm_param
            decay_after, decay_factor = shm_param.exponential_decay_length_penalty.to_tuple()
            out_token_len = req_obj.get_cur_total_len() - req_obj.shm_req.input_len
            cur_len_pen = max(out_token_len - decay_after, 0)
            cur_mask_eos = out_token_len < shm_param.min_new_tokens - 1
            cur_temp = shm_param.temperature
            cur_top_p = shm_param.top_p
            cur_top_k = shm_param.top_k
            cur_req_idx = req_obj.req_idx
            cur_invalid = sample_param.invalid_token_ids
            cur_invalid_len = len(cur_invalid)

            if cur_top_k > 1:
                is_all_greedy = False
            if cur_top_k != req_obj.vocab_size:
                skip_top_k = False
            if cur_top_p != 1.0:
                skip_top_p = False
            if req_obj.generator is not None:
                exist_req_use_random_seed = True
            if all_temp_one and cur_temp != 1.0:
                all_temp_one = False
            if not need_token_penalty:
                flag = getattr(req_obj, "need_out_token_id_statistics", None)
                if flag is not None:
                    need_token_penalty = bool(flag)
                else:
                    need_token_penalty = not (
                        getattr(shm_param, "presence_penalty", 0.0) == 0.0
                        and getattr(shm_param, "frequency_penalty", 0.0) == 0.0
                        and getattr(shm_param, "repetition_penalty", 1.0) == 1.0
                    )
            if not need_eos_penalty and (cur_mask_eos or (decay_factor != 1.0 and cur_len_pen > 0)):
                need_eos_penalty = True
            if bitmask_enabled_np is not None:
                if req_obj.output_constraint is not None:
                    any_constraint_obj = True
                else:
                    # Fast zero-overhead clear of reused slots via NumPy view (avoids PyTorch __setitem__).
                    bitmask_enabled_np[cur_req_idx] = False

        req_idx_np[i] = cur_req_idx
        temp_np[i] = cur_temp
        top_p_np[i] = cur_top_p
        top_k_np[i] = cur_top_k
        len_pen_np[i] = cur_len_pen
        mask_eos_np[i] = cur_mask_eos

        invalid_token_num_start += cur_invalid_len
        cu_invalid_token_num.append(invalid_token_num_start)
        if cur_invalid_len > 0:
            has_invalid_token_ids = True
            invalid_token_ids.extend(cur_invalid)

    # 仅在确实存在携带 XGrammar 输出约束的请求时，才按请求分组并填充语法掩码。
    if any_constraint_obj:
        request_groups = _group_contiguous_requests(reqs, has_output)
        for request_group in request_groups:
            has_output_constraints |= _prepare_output_constraint_mask(
                request_group=request_group,
                sampling_params_manager=sampling_params_manager,
            )

    _TLS_FAST_FLAGS.result = (need_token_penalty, need_eos_penalty, all_temp_one)

    sampling_gpu = sampling_cpu.cuda(non_blocking=True)
    sampling_fields = sampling_gpu[: 20 * batch].view(torch.int32).view(5, batch)

    if has_invalid_token_ids:
        invalid_token_ids_cpu = g_pin_mem_manager.gen_from_list(
            key="invalid_token_ids", data=invalid_token_ids, dtype=torch.int32
        )
        cu_invalid_token_num_cpu = g_pin_mem_manager.gen_from_list(
            key="cu_invalid_token_num", data=cu_invalid_token_num, dtype=torch.int32
        )

    return (
        sampling_fields[0],
        sampling_fields[1].view(torch.float32),
        sampling_fields[2].view(torch.float32),
        sampling_fields[3],
        sampling_fields[4],
        sampling_gpu[20 * batch :].view(torch.bool),
        invalid_token_ids_cpu.cuda(non_blocking=True) if has_invalid_token_ids else None,
        cu_invalid_token_num_cpu.cuda(non_blocking=True) if has_invalid_token_ids else None,
        is_all_greedy,
        has_invalid_token_ids,
        skip_top_k,
        skip_top_p,
        exist_req_use_random_seed,
        has_output_constraints,
    )


def _group_contiguous_requests(reqs: List[InferReq], has_output=None) -> List[List[Tuple[InferReq, bool]]]:
    """Group contiguous rows as (request, has_output) pairs."""
    groups = []
    for index, req_obj in enumerate(reqs):
        row_has_output = True if has_output is None else bool(has_output[index])
        row = (req_obj, row_has_output)
        if groups and groups[-1][0][0] is req_obj:
            groups[-1].append(row)
        else:
            groups.append([row])
    return groups


def _prepare_output_constraint_mask(request_group, sampling_params_manager) -> bool:
    """Prepare one request group's verify masks and report whether masking is active."""
    if sampling_params_manager.req_to_bitmask_enabled is None:
        return False

    req_obj, has_output = request_group[0]
    group_size = len(request_group)
    enabled = False
    state = req_obj.output_constraint
    if state is not None and not req_obj.finish_status.is_finished() and has_output:
        # 上一轮 post_handle 的 CUDA event 已等待 GPU 主表到 CPU 快照的拷贝完成。
        # 第 0 列是已提交 token，后续列才是需要临时推进状态机的 draft。
        draft_tokens = (
            sampling_params_manager.req_to_next_token_ids_cpu[req_obj.req_idx, 1:group_size].tolist()
            if group_size > 1
            else []
        )
        enabled = state.fill_masks(sampling_params_manager.req_to_bitmask[req_obj.req_idx, :group_size], draft_tokens)

    # Clear slots reused by ordinary or partial requests as well.
    sampling_params_manager.req_to_bitmask_enabled.numpy()[req_obj.req_idx] = enabled
    return enabled
