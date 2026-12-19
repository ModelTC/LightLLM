import os
import random
import torch
from dataclasses import dataclass
from typing import List, Optional, Tuple
from lightllm.common.basemodel.triton_kernel.post_process.apply_penalty import apply_penalty
from lightllm.common.basemodel.triton_kernel.post_process.apply_penalty_gpu_cache import apply_penalty_gpu_cache
from lightllm.common.basemodel.triton_kernel.post_process.apply_invalid_token import apply_invalid_token_ids
from lightllm.common.basemodel.triton_kernel.logprobs_capture import capture_output_logprobs
from lightllm.common.basemodel.triton_kernel.post_process.apply_constraint_mask import apply_constraint_mask
from lightllm.common.basemodel.triton_kernel.local_vocab_topk import local_vocab_greedy_logprob, local_vocab_ranked_topk
from lightllm.server.router.model_infer.infer_batch import InferReq, g_infer_context
from lightllm.server.router.model_infer.pin_mem_manager import g_pin_mem_manager
from lightllm.utils.envs_utils import get_env_start_args


@dataclass
class TopkLogprobRow:
    """一行 top-k 候选。token_ids 与 logprobs 等长，按分数从高到低对齐。

    batch_index 是该行在本次采样 logits 中的下标。返回列表与 logits 行对齐，未请求 logprobs 的位置是 None。
    """

    batch_index: int
    token_ids: torch.Tensor
    logprobs: torch.Tensor


TopkLogprobRows = List[Optional[TopkLogprobRow]]


def _use_flashinfer_seeded_sampling() -> bool:
    return os.getenv("LIGHTLLM_FLASHINFER_SEEDED_SAMPLING", "1").strip().lower() not in ("0", "false", "no", "off")


def _build_flashinfer_seed_offset(
    reqs: List[InferReq], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    unseeded_seed = random.getrandbits(63)
    seeds = []
    offsets = []
    for i, req in enumerate(reqs):
        gen = req.generator
        if gen is not None:
            seeds.append(int(gen.initial_seed()) & 0x7FFFFFFFFFFFFFFF)
            off = getattr(req, "_fi_rng_offset", 0)
            offsets.append(off)
            req._fi_rng_offset = off + 32
        else:
            seeds.append(unseeded_seed)
            offsets.append(i * 32)
    if device.type == "cuda":
        seed_t = g_pin_mem_manager.gen_from_list(
            key="sample_fi_seeds", data=seeds, dtype=torch.int64
        ).to(device=device, non_blocking=True)
        offset_t = g_pin_mem_manager.gen_from_list(
            key="sample_fi_offsets", data=offsets, dtype=torch.int64
        ).to(device=device, non_blocking=True)
    else:
        seed_t = torch.tensor(seeds, dtype=torch.int64, device=device)
        offset_t = torch.tensor(offsets, dtype=torch.int64, device=device)
    return seed_t, offset_t


def _flashinfer_softmax_with_temp(
    logits: torch.Tensor,
    b_temperatures: torch.Tensor,
    all_temp_one: bool = False,
) -> torch.Tensor:
    from flashinfer.sampling import softmax as flashinfer_softmax

    return flashinfer_softmax(logits, 1.0 if all_temp_one else b_temperatures, enable_pdl=True)


def sample(
    logits: torch.Tensor,
    reqs: List[InferReq],
    eos_id: List[int] = [2],
    has_output=None,
    b_mtp_index: Optional[torch.Tensor] = None,
):
    sampling_params_manager = g_infer_context.req_manager.req_sampling_params_manager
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
        has_token_penalty,
        has_eos_penalty,
        all_temp_one,
        all_temp_positive,
    ) = _get_post_sample_tensors_with_flags(
        reqs,
        sampling_params_manager,
        has_output,
        has_mtp_index=b_mtp_index is not None,
        skip_unused_h2d=True,
    )

    # 这里需要区分历史token的频率惩罚类的系数的生效模式，目前支持两种在线统计方式:
    # 一种是基于 cpu 的，每个 req 对象利用其上绑定的dict对象out_token_id_count，每生成一个token就进行相应
    # 的计数更新，当进行使用的时候, 对一个需要处理的req list, 会生成对应的3个 triton kernel 需要使用的惩罚系数
    # 输入参数  p_token_ids, p_token_counts, p_cumsum_seq_len，这种方式的特点是占用的显存少，在请求输出不长的时候，
    # 速度快且没有代价，但是目前 RL 采样场景下，需要进行大量的长输出生成，这时候，cpu进行的处理操作会形成一些瓶颈，影响
    # 推理的速度。
    # 一种是基于 gpu buffer的，每个请求都会被分配一个 vocab_size 大小的 cuda tensor 用于出现过的token进行计数，
    # 然后在直接使用 triton kernel 在对应的logits上进行相应的惩罚操作，这种方法的特点是，处理速度快，但是需要预先
    # 分配较大的显存空间用于token的计数，如果以常见的词表大小 vocab_size = 500000, 预分配1000个请求的cuda tensor，
    # 使用int32类型进行计数大概需要600M的空间，这也不是一笔不菲的开销。
    # 所以需要根据具体的显卡，使用场景，来判断使用那种方式，默认情况下 为gpu模式，可以调整args.penalty_counter_mode
    # 参数来控制使用方式。
    if has_token_penalty or has_eos_penalty:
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
        else:
            apply_penalty_gpu_cache(
                Logits=logits,
                b_req_idx=b_req_idx,
                b_length_penalty_param=b_length_penalty_param,
                b_mask_eos_reqs=b_mask_eos_reqs,
                eos_ids=eos_ids,
                sampling_params_manager=sampling_params_manager,
            )

    if has_invalid_token_ids:
        apply_invalid_token_ids(
            Logits=logits,
            invalid_token_ids=invalid_token_ids,
            cu_invalid_token_num=cu_invalid_token_num,
        )

    output_topk_logprobs: TopkLogprobRows = [None] * len(reqs)
    topk_logprobs_rows, max_topk = _collect_topk_logprobs_rows(reqs=reqs, has_output=has_output)
    fi_seeded = _use_flashinfer_seeded_sampling()
    use_flashinfer_softmax = (
        not is_all_greedy
        and not topk_logprobs_rows
        and (fi_seeded or not exist_req_use_random_seed)
        and all_temp_positive
        and logits.is_cuda
        and logits.dtype == torch.float32
        and logits.is_contiguous()
        and get_env_start_args().sampling_backend == "flashinfer"
    )

    if not use_flashinfer_softmax and not all_temp_one:
        logits.div_(b_temperatures.view((-1, 1)))
    # Apply hard constraints after all penalties. In particular, the EOS length
    # penalty must not turn a masked -inf into NaN or re-enable a forbidden EOS.
    if has_output_constraints:
        # 在当前采样流上异步传输掩码，后续 kernel 按流顺序读取 GPU 数据。
        _apply_output_constraint_mask_compacted(
            logits=logits,
            reqs=reqs,
            b_req_idx=b_req_idx,
            sampling_params_manager=sampling_params_manager,
            b_mtp_index=b_mtp_index,
        )
    if is_all_greedy:
        next_token_ids, next_token_logprobs = local_vocab_greedy_logprob(logits)
    else:
        if use_flashinfer_softmax:
            probs = _flashinfer_softmax_with_temp(logits, b_temperatures, all_temp_one=all_temp_one)
        else:
            probs = torch.softmax(logits, dim=-1)
        if skip_top_k and skip_top_p:
            if (
                get_env_start_args().sampling_backend == "flashinfer"
                and probs.is_cuda
                and (not exist_req_use_random_seed or fi_seeded)
            ):
                from flashinfer.sampling import sampling_from_probs

                if exist_req_use_random_seed:
                    seed_t, offset_t = _build_flashinfer_seed_offset(reqs, probs.device)
                    sampled = sampling_from_probs(probs, seed=seed_t, offset=offset_t, check_nan=False)
                else:
                    sampled = sampling_from_probs(probs, check_nan=False)
                next_token_ids = sampled.to(dtype=torch.int64).view(-1)
            else:
                next_token_ids = _random_sample(probs, reqs, exist_req_use_random_seed)
            next_token_logprobs = probs.gather(1, next_token_ids.view(-1, 1)).log().view(-1)
        else:
            next_token_ids, next_token_logprobs = _top_p_top_k_sample(
                reqs, probs, b_top_ps, b_top_ks, exist_req_use_random_seed
            )

    if topk_logprobs_rows:
        next_token_logprobs, output_topk_logprobs = _capture_topk_logprobs(
            logits=logits,
            next_token_ids=next_token_ids,
            next_token_logprobs=next_token_logprobs,
            topk_logprobs_rows=topk_logprobs_rows,
            max_topk=max_topk,
        )
    return next_token_ids, next_token_logprobs, output_topk_logprobs


def _collect_topk_logprobs_rows(
    reqs: List[InferReq], has_output: Optional[List[bool]] = None
) -> Tuple[List[Tuple[int, int]], int]:
    """Rows that asked for candidate topk logprobs, as (batch_index, topk), plus the maximum topk.

    topk == 0 still runs the fixed top-20 cutoff on the sampled logprob and writes no candidates.
    batch_index is the position in the original reqs and logits. max_topk is 0 when the list is empty.
    """
    rows = []
    max_topk = 0
    for batch_index, req_obj in enumerate(reqs):
        topk = req_obj.sampling_param.shm_param.output_top_logprobs
        # topk == 0 也要进来：没有候选列表，但仍要把落在前 20 名之外的采样 logprob 写成 -9999。
        if topk >= 0 and (has_output is None or has_output[batch_index]):
            rows.append((batch_index, topk))
            max_topk = max(max_topk, topk)
    return rows, max_topk


def _capture_topk_logprobs(
    logits: torch.Tensor,
    next_token_ids: torch.Tensor,
    next_token_logprobs: torch.Tensor,
    topk_logprobs_rows: List[Tuple[int, int]],
    max_topk: int,
) -> Tuple[torch.Tensor, TopkLogprobRows]:
    capture_rows = []
    output_count = 0
    for batch_index, topk in topk_logprobs_rows:
        capture_rows.append((batch_index, topk, output_count))
        output_count += topk

    rows = g_pin_mem_manager.alloc_pin_tensor("output_logprob_rows", 3 * len(capture_rows), torch.int32).view(-1, 3)
    rows.numpy()[:] = capture_rows
    token_ids, logprobs = capture_output_logprobs(
        logits=logits,
        sampled_ids=next_token_ids,
        sampled_logprobs=next_token_logprobs,
        rows=rows.to(device=logits.device, non_blocking=True),
        max_topk=max_topk,
        output_count=output_count,
    )
    token_ids_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(key="output_topk_token_ids", gpu_tensor=token_ids)
    logprobs_cpu = g_pin_mem_manager.async_copy_from_gpu_tensor(key="output_topk_logprobs", gpu_tensor=logprobs)
    topk_rows: TopkLogprobRows = [None] * logits.shape[0]
    offset = 0
    for batch_index, topk in topk_logprobs_rows:
        # topk == 0 只参与上面的采样分数改写，不返回候选。
        if topk > 0:
            topk_rows[batch_index] = TopkLogprobRow(
                batch_index=batch_index,
                token_ids=token_ids_cpu[offset : offset + topk],
                logprobs=logprobs_cpu[offset : offset + topk],
            )
        offset += topk
    return next_token_logprobs, topk_rows


def _top_p_top_k(probs: torch.Tensor, top_ps: torch.Tensor, top_ks: torch.Tensor):
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)

    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort[(probs_sum - probs_sort) > top_ps.view(-1, 1)] = 0.0

    probs_sort[torch.arange(0, probs.shape[-1], device=probs.device).view(1, -1) >= top_ks.view(-1, 1)] = 0.0

    return probs_sort, probs_idx


def _flashinfer_top_p_top_k_sample(
    probs: torch.Tensor,
    b_top_ps: torch.Tensor,
    b_top_ks: torch.Tensor,
    seed: Optional[torch.Tensor] = None,
    offset: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from flashinfer.sampling import top_k_top_p_sampling_from_probs

    kwargs = {"filter_apply_order": "joint", "check_nan": False}
    if seed is not None:
        kwargs["seed"] = seed
    if offset is not None:
        kwargs["offset"] = offset
    batch_next_token_ids = top_k_top_p_sampling_from_probs(
        probs,
        b_top_ks,
        b_top_ps,
        **kwargs,
    )
    int64_batch_next_token_ids = torch.empty_like(batch_next_token_ids, dtype=torch.int64)
    int64_batch_next_token_ids[:] = batch_next_token_ids
    batch_next_token_probs = torch.gather(probs, dim=1, index=int64_batch_next_token_ids.view(-1, 1))
    return int64_batch_next_token_ids.view(-1), torch.log(batch_next_token_probs).view(-1)


def _seeded_top_p_top_k_sample(
    reqs: List[InferReq],
    probs: torch.Tensor,
    b_top_ps: torch.Tensor,
    b_top_ks: torch.Tensor,
    use_flashinfer_ranked_topk: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_flashinfer_ranked_topk and probs.is_cuda and torch.version.cuda:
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

    probs_sort, probs_idx = _top_p_top_k(probs, b_top_ps, b_top_ks)
    sampled_index = _random_sample(probs_sort, reqs, True).view(-1, 1)
    next_token_ids = torch.gather(probs_idx, dim=1, index=sampled_index)
    next_token_logprobs = torch.log(torch.gather(probs_sort, dim=1, index=sampled_index))
    return next_token_ids.view(-1), next_token_logprobs.view(-1)


def _top_p_top_k_sample(
    reqs: List[InferReq],
    probs: torch.Tensor,
    b_top_ps: torch.Tensor,
    b_top_ks: torch.Tensor,
    exist_req_use_random_seed: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sampling_backend = get_env_start_args().sampling_backend

    if sampling_backend == "flashinfer" and exist_req_use_random_seed:
        if probs.is_cuda and _use_flashinfer_seeded_sampling():
            seed_t, offset_t = _build_flashinfer_seed_offset(reqs, probs.device)
            return _flashinfer_top_p_top_k_sample(probs, b_top_ps, b_top_ks, seed=seed_t, offset=offset_t)
        # Split seeded vs unseeded rows so a single seeded request with large/default top_k
        # does not force the entire batch out of FlashInfer into full-vocab probs.sort().
        seeded_indices = [i for i, req in enumerate(reqs) if req.generator is not None]
        unseeded_indices = [i for i, req in enumerate(reqs) if req.generator is None]
        if seeded_indices and unseeded_indices:
            if probs.is_cuda:
                seeded_idx_t = g_pin_mem_manager.gen_from_list(
                    key="sample_seeded_idx", data=seeded_indices, dtype=torch.int64
                ).cuda(non_blocking=True)
                unseeded_idx_t = g_pin_mem_manager.gen_from_list(
                    key="sample_unseeded_idx", data=unseeded_indices, dtype=torch.int64
                ).cuda(non_blocking=True)
            else:
                seeded_idx_t = torch.tensor(seeded_indices, dtype=torch.int64, device=probs.device)
                unseeded_idx_t = torch.tensor(unseeded_indices, dtype=torch.int64, device=probs.device)

            unseeded_ids, unseeded_logprobs = _flashinfer_top_p_top_k_sample(
                probs.index_select(0, unseeded_idx_t),
                b_top_ps.index_select(0, unseeded_idx_t),
                b_top_ks.index_select(0, unseeded_idx_t),
            )
            seeded_reqs = [reqs[i] for i in seeded_indices]
            seeded_ids, seeded_logprobs = _seeded_top_p_top_k_sample(
                seeded_reqs,
                probs.index_select(0, seeded_idx_t),
                b_top_ps.index_select(0, seeded_idx_t),
                b_top_ks.index_select(0, seeded_idx_t),
                use_flashinfer_ranked_topk=True,
            )
            out_ids = torch.empty((probs.size(0),), dtype=torch.int64, device=probs.device)
            out_logprobs = torch.empty((probs.size(0),), dtype=unseeded_logprobs.dtype, device=probs.device)
            out_ids.index_copy_(0, unseeded_idx_t, unseeded_ids)
            out_ids.index_copy_(0, seeded_idx_t, seeded_ids)
            out_logprobs.index_copy_(0, unseeded_idx_t, unseeded_logprobs)
            out_logprobs.index_copy_(0, seeded_idx_t, seeded_logprobs.to(dtype=out_logprobs.dtype))
            return out_ids, out_logprobs

        return _seeded_top_p_top_k_sample(
            reqs,
            probs,
            b_top_ps,
            b_top_ks,
            use_flashinfer_ranked_topk=True,
        )

    if sampling_backend == "triton":
        probs_sort, probs_idx = _top_p_top_k(probs, b_top_ps, b_top_ks)
        if not exist_req_use_random_seed:
            sampled_index = torch.multinomial(probs_sort, num_samples=1, replacement=True)
        else:
            sampled_index = _random_sample(probs_sort, reqs, exist_req_use_random_seed).view(-1, 1)
        next_token_ids = torch.gather(probs_idx, dim=1, index=sampled_index)
        next_token_logprobs = torch.log(torch.gather(probs_sort, dim=1, index=sampled_index))
        return next_token_ids.view(-1), next_token_logprobs.view(-1)

    elif sampling_backend == "flashinfer":
        return _flashinfer_top_p_top_k_sample(probs, b_top_ps, b_top_ks)
    else:
        assert False, "Unsupported sampling backend for top_p_top_k_sample"


def _random_sample(probs: torch.Tensor, reqs: List[InferReq], exist_req_use_random_seed: bool, *, noise_like=None):
    q = torch.empty_like(probs if noise_like is None else noise_like)
    if exist_req_use_random_seed:
        if any(req.generator is None for req in reqs):
            q.exponential_()
        for i, req in enumerate(reqs):
            if req.generator is not None:
                q[i].exponential_(generator=req.generator)
    else:
        q.exponential_()
    return probs.div(q[:, : probs.size(1)] if noise_like is not None else q).argmax(dim=-1).view(-1)


def _get_post_sample_tensors(reqs: List[InferReq], sampling_params_manager, has_output=None, has_mtp_index: bool = False):
    """Collect per-logit sampling parameters and fill each request's masks once."""
    return _get_post_sample_tensors_with_flags(
        reqs,
        sampling_params_manager,
        has_output=has_output,
        has_mtp_index=has_mtp_index,
        skip_unused_h2d=False,
    )[:14]


def _get_post_sample_tensors_with_flags(
    reqs: List[InferReq],
    sampling_params_manager,
    has_output=None,
    has_mtp_index: bool = False,
    *,
    skip_unused_h2d: bool = False,
):
    """Collect per-logit sampling parameters plus fast-path skip flags."""
    req_idxes: List[int] = []
    temperatures: List[float] = []
    top_ps: List[float] = []
    top_ks: List[int] = []
    length_penalty_param: List[int] = []
    mask_eos_reqs: List[bool] = []
    is_all_greedy = True
    skip_top_k = True
    skip_top_p = True
    exist_req_use_random_seed = False
    has_output_constraints = False
    has_token_penalty = False
    has_eos_penalty = False
    all_temp_one = True
    all_temp_positive = True
    # 仅在服务启用 XGrammar 输出约束时，按请求分组并为 MTP 验证位置准备语法掩码。
    if sampling_params_manager.req_to_bitmask_enabled is not None:
        request_groups = _group_contiguous_requests(reqs, has_output)
        for request_group in request_groups:
            has_output_constraints |= _prepare_output_constraint_mask(
                request_group=request_group,
                sampling_params_manager=sampling_params_manager,
            )

    # invalid token ids
    invalid_token_ids: List[int] = []
    has_invalid_token_ids = False
    cu_invalid_token_num = [0]
    invalid_token_num_start = 0

    prev_req = None
    mtp_step = 0
    for i, req_obj in enumerate(reqs):
        if has_mtp_index:
            if req_obj is prev_req:
                mtp_step += 1
            else:
                prev_req = req_obj
                mtp_step = 0
        sample_param = req_obj.sampling_param
        shm_param = sample_param.shm_param
        exponential_decay_length_penalty = shm_param.exponential_decay_length_penalty.to_tuple()
        out_token_len = req_obj.get_cur_total_len() - req_obj.shm_req.input_len + mtp_step
        length_penalty_val = max(out_token_len - exponential_decay_length_penalty[0], 0)
        mask_eos_val = out_token_len < shm_param.min_new_tokens - 1
        length_penalty_param.append(length_penalty_val)
        mask_eos_reqs.append(mask_eos_val)
        if not has_eos_penalty and (
            mask_eos_val or (length_penalty_val > 0 and exponential_decay_length_penalty[1] != 1.0)
        ):
            has_eos_penalty = True
        if not has_token_penalty:
            presence_pen = getattr(shm_param, "presence_penalty", None)
            freq_pen = getattr(shm_param, "frequency_penalty", None)
            rep_pen = getattr(shm_param, "repetition_penalty", None)
            if presence_pen is None and freq_pen is None and rep_pen is None:
                has_token_penalty = bool(getattr(req_obj, "need_out_token_id_statistics", True))
            elif (
                (presence_pen is not None and presence_pen != 0.0)
                or (freq_pen is not None and freq_pen != 0.0)
                or (rep_pen is not None and rep_pen != 1.0)
            ):
                has_token_penalty = True

        temp_val = shm_param.temperature
        temperatures.append(temp_val)
        if temp_val != 1.0:
            all_temp_one = False
        if not (temp_val > 0.0):
            all_temp_positive = False
        top_ps.append(shm_param.top_p)
        top_k_val = shm_param.top_k
        top_ks.append(top_k_val)
        if top_k_val > 1:
            is_all_greedy = False
        if top_k_val != req_obj.vocab_size:
            skip_top_k = False
        if shm_param.top_p != 1.0:
            skip_top_p = False
        if req_obj.generator is not None:
            exist_req_use_random_seed = True
        req_idxes.append(req_obj.req_idx)
        invalid_token_num_start += len(req_obj.sampling_param.invalid_token_ids)
        cu_invalid_token_num.append(invalid_token_num_start)
        if len(req_obj.sampling_param.invalid_token_ids) > 0:
            has_invalid_token_ids = True
            invalid_token_ids.extend(req_obj.sampling_param.invalid_token_ids)

    need_penalty_tensors = (not skip_unused_h2d) or has_token_penalty or has_eos_penalty
    need_req_idx_tensor = need_penalty_tensors or has_output_constraints
    need_temp_tensor = (not skip_unused_h2d) or (not all_temp_one)
    need_top_pk_tensors = (not skip_unused_h2d) or (not is_all_greedy and not (skip_top_k and skip_top_p))

    b_req_idx = (
        g_pin_mem_manager.gen_from_list(key="req_idxes", data=req_idxes, dtype=torch.int32).cuda(non_blocking=True)
        if need_req_idx_tensor
        else None
    )
    b_temperatures = (
        g_pin_mem_manager.gen_from_list(key="temperatures", data=temperatures, dtype=torch.float32).cuda(
            non_blocking=True
        )
        if need_temp_tensor
        else None
    )
    b_top_ps = (
        g_pin_mem_manager.gen_from_list(key="top_ps", data=top_ps, dtype=torch.float32).cuda(non_blocking=True)
        if need_top_pk_tensors
        else None
    )
    b_top_ks = (
        g_pin_mem_manager.gen_from_list(key="top_ks", data=top_ks, dtype=torch.int32).cuda(non_blocking=True)
        if need_top_pk_tensors
        else None
    )
    b_length_penalty_param = (
        g_pin_mem_manager.gen_from_list(
            key="length_penalty_param", data=length_penalty_param, dtype=torch.int32
        ).cuda(non_blocking=True)
        if need_penalty_tensors
        else None
    )
    b_mask_eos_reqs = (
        g_pin_mem_manager.gen_from_list(key="mask_eos_reqs", data=mask_eos_reqs, dtype=torch.bool).cuda(
            non_blocking=True
        )
        if need_penalty_tensors
        else None
    )

    if has_invalid_token_ids:
        invalid_token_ids_cpu = g_pin_mem_manager.gen_from_list(
            key="invalid_token_ids", data=invalid_token_ids, dtype=torch.int32
        )
        cu_invalid_token_num_cpu = g_pin_mem_manager.gen_from_list(
            key="cu_invalid_token_num", data=cu_invalid_token_num, dtype=torch.int32
        )

    return (
        b_req_idx,
        b_temperatures,
        b_top_ps,
        b_top_ks,
        b_length_penalty_param,
        b_mask_eos_reqs,
        invalid_token_ids_cpu.cuda(non_blocking=True) if has_invalid_token_ids else None,
        cu_invalid_token_num_cpu.cuda(non_blocking=True) if has_invalid_token_ids else None,
        is_all_greedy,
        has_invalid_token_ids,
        skip_top_k,
        skip_top_p,
        exist_req_use_random_seed,
        has_output_constraints,
        has_token_penalty,
        has_eos_penalty,
        all_temp_one,
        all_temp_positive,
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


_MAX_COMPACT_BITMASK_STAGING_SLOTS = 8


class _CompactBitmaskStagingSlot:
    """Event-gated pinned staging slot protecting async H2D mask copies from CPU overwrite."""

    __slots__ = ("event", "bitmask", "req_idx", "enabled")

    def __init__(self, use_cuda_event: bool):
        self.event = torch.cuda.Event() if use_cuda_event else None
        # Flat 1D pinned storage so views of any (num_active, width, words) remain C-contiguous.
        self.bitmask: Optional[torch.Tensor] = None
        self.req_idx: Optional[torch.Tensor] = None
        self.enabled: Optional[torch.Tensor] = None

    def is_ready(self) -> bool:
        return self.event is None or self.event.query()

    def ensure_capacity(
        self,
        *,
        num_active: int,
        width: int,
        words: int,
        num_rows: int,
        bitmask_dtype: torch.dtype,
        pin_memory: bool,
    ) -> None:
        needed_elems = max(1, num_active * width * words)
        if self.bitmask is None or self.bitmask.numel() < needed_elems or self.bitmask.dtype != bitmask_dtype:
            self.bitmask = torch.empty(
                (needed_elems,),
                dtype=bitmask_dtype,
                device="cpu",
                pin_memory=pin_memory,
            )
        if self.req_idx is None or self.req_idx.shape[0] < num_rows:
            self.req_idx = torch.empty((max(1, num_rows),), dtype=torch.int32, device="cpu", pin_memory=pin_memory)
        if self.enabled is None or self.enabled.shape[0] < num_active + 1:
            self.enabled = torch.empty(
                (max(1, num_active + 1),), dtype=torch.bool, device="cpu", pin_memory=pin_memory
            )


def _acquire_compact_bitmask_slot(
    sampling_params_manager, *, use_cuda_event: bool
) -> Optional[_CompactBitmaskStagingSlot]:
    """Acquire a ready pinned staging slot up to the bounded pool cap, or None on burst overflow."""
    pool: Optional[List[_CompactBitmaskStagingSlot]] = getattr(
        sampling_params_manager, "_compact_bitmask_staging_pool", None
    )
    if pool is None:
        pool = []
        try:
            setattr(sampling_params_manager, "_compact_bitmask_staging_pool", pool)
        except (AttributeError, TypeError):
            return None
    for idx, slot in enumerate(pool):
        if slot.is_ready():
            # Move reused slot to tail so pool stays ordered oldest-to-newest.
            pool.append(pool.pop(idx))
            return slot
    if len(pool) >= _MAX_COMPACT_BITMASK_STAGING_SLOTS:
        return None
    slot = _CompactBitmaskStagingSlot(use_cuda_event=use_cuda_event)
    pool.append(slot)
    return slot


def _apply_output_constraint_mask_compacted(
    *,
    logits: torch.Tensor,
    reqs: List[InferReq],
    b_req_idx: torch.Tensor,
    sampling_params_manager,
    b_mtp_index: Optional[torch.Tensor],
) -> None:
    """Transfer only active constrained rows when sparser than half the full bitmask table."""
    full_bitmask = sampling_params_manager.req_to_bitmask
    full_enabled = sampling_params_manager.req_to_bitmask_enabled
    vocab_size = sampling_params_manager.vocab_size
    num_rows = len(reqs)
    if num_rows == 0 or logits.shape[0] == 0:
        return

    cap, full_width, words = full_bitmask.shape
    width = 1 if b_mtp_index is None else full_width
    enabled_list = full_enabled.tolist()

    active_req_indices: List[int] = []
    req_idx_to_compact = {}
    for req_obj in reqs:
        ridx = req_obj.req_idx
        if ridx not in req_idx_to_compact:
            if enabled_list[ridx]:
                req_idx_to_compact[ridx] = len(active_req_indices)
                active_req_indices.append(ridx)
            else:
                req_idx_to_compact[ridx] = -1

    num_active = len(active_req_indices)
    if num_active == 0:
        if logits.shape[1] > vocab_size:
            logits[:, vocab_size:] = float("-inf")
        return

    if num_active * width * 2 > cap * full_width:
        apply_constraint_mask(
            logits=logits,
            b_req_idx=b_req_idx,
            req_to_bitmask=full_bitmask.cuda(non_blocking=True),
            req_to_bitmask_enabled=full_enabled.cuda(non_blocking=True),
            vocab_size=vocab_size,
            b_mtp_index=b_mtp_index,
        )
        return

    use_cuda = logits.is_cuda
    src_bitmask = full_bitmask[:, :1, :] if width == 1 and full_width > 1 else full_bitmask
    active_idx_tensor = torch.tensor(active_req_indices, dtype=torch.long)
    compact_req_idx_vals = [
        req_idx_to_compact[req_obj.req_idx] if req_idx_to_compact[req_obj.req_idx] >= 0 else num_active
        for req_obj in reqs
    ]

    slot = _acquire_compact_bitmask_slot(sampling_params_manager, use_cuda_event=use_cuda)
    if slot is not None:
        slot.ensure_capacity(
            num_active=num_active,
            width=width,
            words=words,
            num_rows=num_rows,
            bitmask_dtype=full_bitmask.dtype,
            pin_memory=use_cuda,
        )
        compact_bitmask_cpu = slot.bitmask[: num_active * width * words].view(num_active, width, words)
        torch.index_select(src_bitmask, 0, active_idx_tensor, out=compact_bitmask_cpu)
        compact_req_idx_cpu = slot.req_idx[:num_rows]
        compact_req_idx_cpu.copy_(torch.tensor(compact_req_idx_vals, dtype=torch.int32))
        compact_enabled_cpu = slot.enabled[: num_active + 1]
        compact_enabled_cpu[:num_active].fill_(True)
        compact_enabled_cpu[num_active] = False

        compact_req_idx_gpu = compact_req_idx_cpu.cuda(non_blocking=True)
        compact_bitmask_gpu = compact_bitmask_cpu.cuda(non_blocking=True)
        compact_enabled_gpu = compact_enabled_cpu.cuda(non_blocking=True)
        if slot.event is not None:
            slot.event.record()
    else:
        # Pool cap reached during an extreme burst: use ephemeral non-pinned buffers so
        # H2D finishes host-side reads before return without retaining extra pinned memory.
        compact_bitmask_cpu = torch.index_select(src_bitmask, 0, active_idx_tensor).contiguous()
        compact_req_idx_cpu = torch.tensor(compact_req_idx_vals, dtype=torch.int32)
        compact_enabled_cpu = torch.tensor([True] * num_active + [False], dtype=torch.bool)
        compact_req_idx_gpu = compact_req_idx_cpu.cuda(non_blocking=True)
        compact_bitmask_gpu = compact_bitmask_cpu.cuda(non_blocking=True)
        compact_enabled_gpu = compact_enabled_cpu.cuda(non_blocking=True)

    apply_constraint_mask(
        logits=logits,
        b_req_idx=compact_req_idx_gpu,
        req_to_bitmask=compact_bitmask_gpu,
        req_to_bitmask_enabled=compact_enabled_gpu,
        vocab_size=vocab_size,
        b_mtp_index=b_mtp_index,
    )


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
    sampling_params_manager.req_to_bitmask_enabled[req_obj.req_idx] = enabled
    return enabled
