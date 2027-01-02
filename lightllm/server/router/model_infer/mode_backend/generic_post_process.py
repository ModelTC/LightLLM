import numpy as np
import torch
import triton
import triton.language as tl
from dataclasses import dataclass
from typing import List, Optional, Tuple
from lightllm.common.basemodel.triton_kernel.post_process.apply_penalty import apply_penalty
from lightllm.common.basemodel.triton_kernel.post_process.apply_penalty_gpu_cache import apply_penalty_gpu_cache
from lightllm.common.basemodel.triton_kernel.post_process.apply_invalid_token import apply_invalid_token_ids
from lightllm.common.basemodel.triton_kernel.logprobs_capture import capture_output_logprobs
from lightllm.common.basemodel.triton_kernel.post_process.apply_constraint_mask import apply_constraint_mask
from lightllm.common.basemodel.triton_kernel.local_vocab_topk import local_vocab_greedy_logprob
from lightllm.server.router.model_infer.infer_batch import InferReq, g_infer_context
from lightllm.server.router.model_infer.pin_mem_manager import g_pin_mem_manager
from lightllm.platform import HardwareBackendRuntime, get_runtime
from lightllm.utils.envs_utils import enable_env_vars, get_env_start_args


@dataclass
class TopkLogprobRow:
    """一行 top-k 候选。token_ids 与 logprobs 等长，按分数从高到低对齐。

    batch_index 是该行在本次采样 logits 中的下标。返回列表与 logits 行对齐，未请求 logprobs 的位置是 None。
    """

    batch_index: int
    token_ids: torch.Tensor
    logprobs: torch.Tensor


TopkLogprobRows = List[Optional[TopkLogprobRow]]


def sample(
    logits: torch.Tensor,
    reqs: List[InferReq],
    eos_id: List[int] = [2],
    has_output=None,
    b_mtp_index: Optional[torch.Tensor] = None,
):
    runtime: HardwareBackendRuntime = get_runtime()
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
    ) = _get_post_sample_tensors(reqs, sampling_params_manager, has_output)
    eos_ids_cpu = g_pin_mem_manager.gen_from_list(key="eos_ids", data=eos_id, dtype=torch.int32)
    eos_ids = runtime.to_device(tensor=eos_ids_cpu, non_blocking=True)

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

    topk_logprobs_rows, max_topk = _collect_topk_logprobs_rows(reqs=reqs, has_output=has_output)
    # 环境变量 LIGHTLLM_FUSED_FLASHINFER_SOFTMAX（默认 False，重启生效，遵循 enable_env_vars: ON/TRUE/1 大小写不敏感）：
    # 作用：在非 greedy 采样热路径中用 flashinfer.sampling.softmax 替代原地 logits.div_ + torch.softmax。
    # 价值：减少一次 [batch, vocab] FP32 logits 的 HBM 读写；H200 微基准（V=128K~152K, B=1~128）实测
    # 约 1.76x~2.55x 加速（单步节省约 22~71 us）。
    # 约束：仅作用于 CUDA FP32 连续、无输出约束、非全 greedy、未请求 top-k logprobs 且 temperature >= 0.1 的请求；
    # 其余场景自动回退旧路径。因 FlashInfer OnlineSoftmax Path A 存在极小 FMA 残差，强要求严格 logprob <= 0 时请保持关闭。
    use_fused_softmax = (
        enable_env_vars("LIGHTLLM_FUSED_FLASHINFER_SOFTMAX")
        and not has_output_constraints
        and not is_all_greedy
        and not topk_logprobs_rows
        and runtime.device_type == "cuda"
        and runtime.is_on_device(logits)
        and logits.dtype == torch.float32
        # FlashInfer softmax 要求 logits 内存连续，非连续视图回退旧路径。
        and logits.is_contiguous()
        # FlashInfer OnlineSoftmax Path A（batch<=128 且 vocab>=24576）在两阶段乘减间存在 FMA 舍入残差，
        # 低温（如 1e-5..0.05）会导致 probs 求和明显偏离 1 并产生正 logprob，低温请求回退旧路径。
        and not any(req.sampling_param.shm_param.temperature < 0.1 for req in reqs)
    )
    # 环境变量 LIGHTLLM_FUSED_GUMBEL_SAMPLE（默认 False，重启生效，遵循 enable_env_vars: ON/TRUE/1 大小写不敏感）：
    # 作用：在无 top-k/top-p 截断、非全 greedy、无需 top-k logprobs 的采样路径上，用两阶段 Triton 核单遍融合
    # 温度缩放、Philox rand4x Gumbel-Max 分类采样与在线 logsumexp 精确 logprob。
    # 价值：消除 [B, V] logits.div_ + softmax + multinomial 多次全词表 HBM 读写（H100 B=160, V=129280 实测约 3.8x 加速）。
    # 约束：要求连续 CUDA FP32/BF16 logits 且全部请求 temperature >= 0.1（低温请求避免 logit/temp 溢出 +inf 导致 NaN，回退旧路径）。
    use_fused_gumbel = (
        enable_env_vars("LIGHTLLM_FUSED_GUMBEL_SAMPLE")
        and not is_all_greedy
        and skip_top_k
        and skip_top_p
        and not topk_logprobs_rows
        and logits.is_cuda
        and logits.dtype in (torch.float32, torch.bfloat16)
        and logits.is_contiguous()
        and not any(req.sampling_param.shm_param.temperature < 0.1 for req in reqs)
    )
    if not use_fused_softmax and not use_fused_gumbel:
        logits.div_(b_temperatures.view((-1, 1)))
    # Apply hard constraints after all penalties. In particular, the EOS length
    # penalty must not turn a masked -inf into NaN or re-enable a forbidden EOS.
    if has_output_constraints:
        # 在当前采样流上异步传输掩码，后续 kernel 按流顺序读取 GPU 数据。
        req_to_bitmask = runtime.to_device(tensor=sampling_params_manager.req_to_bitmask, non_blocking=True)
        req_to_bitmask_enabled = runtime.to_device(
            tensor=sampling_params_manager.req_to_bitmask_enabled, non_blocking=True
        )
        apply_constraint_mask(
            logits=logits,
            b_req_idx=b_req_idx,
            req_to_bitmask=req_to_bitmask,
            req_to_bitmask_enabled=req_to_bitmask_enabled,
            vocab_size=sampling_params_manager.vocab_size,
            b_mtp_index=b_mtp_index,
        )
    if is_all_greedy:
        next_token_ids, next_token_logprobs = local_vocab_greedy_logprob(logits)
    elif use_fused_gumbel:
        all_temp_one = all(req.sampling_param.shm_param.temperature == 1.0 for req in reqs)
        next_token_ids, next_token_logprobs = _fused_categorical_sample_from_logits(
            logits=logits,
            reqs=reqs,
            b_temperatures=None if all_temp_one else b_temperatures,
            exist_req_use_random_seed=exist_req_use_random_seed,
        )
    else:
        if use_fused_softmax:
            from flashinfer.sampling import softmax as flashinfer_softmax

            probs = flashinfer_softmax(logits=logits, temperature=b_temperatures)
        else:
            probs = torch.softmax(logits, dim=-1)
        if skip_top_k and skip_top_p:
            next_token_ids = _random_sample(probs, reqs, exist_req_use_random_seed)
            next_token_logprobs = probs.gather(1, next_token_ids.view(-1, 1)).log().view(-1)
        else:
            next_token_ids, next_token_logprobs = _top_p_top_k_sample(
                reqs, probs, b_top_ps, b_top_ks, exist_req_use_random_seed
            )

    output_topk_logprobs: TopkLogprobRows = [None] * len(reqs)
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


def _top_p_top_k_sample(
    reqs: List[InferReq],
    probs: torch.Tensor,
    b_top_ps: torch.Tensor,
    b_top_ks: torch.Tensor,
    exist_req_use_random_seed: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sampling_backend = get_env_start_args().sampling_backend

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
        from flashinfer.sampling import top_k_top_p_sampling_from_probs

        batch_next_token_ids = top_k_top_p_sampling_from_probs(
            probs,
            b_top_ks,
            b_top_ps,
            filter_apply_order="joint",
            check_nan=False,
        )
        int64_batch_next_token_ids = torch.empty_like(batch_next_token_ids, dtype=torch.int64)
        int64_batch_next_token_ids[:] = batch_next_token_ids
        batch_next_token_probs = torch.gather(probs, dim=1, index=int64_batch_next_token_ids.view(-1, 1))
        return int64_batch_next_token_ids.view(-1), torch.log(batch_next_token_probs).view(-1)
    else:
        assert False, "Unsupported sampling backend for top_p_top_k_sample"


def _random_sample(probs: torch.Tensor, reqs: List[InferReq], exist_req_use_random_seed: bool):
    q = torch.empty_like(probs)
    q.exponential_()
    if exist_req_use_random_seed:
        for i, req in enumerate(reqs):
            if req.generator is not None:
                q[i].exponential_(generator=req.generator)
    return probs.div(q).argmax(dim=-1).view(-1)


def _get_post_sample_tensors(reqs: List[InferReq], sampling_params_manager, has_output=None):
    """Collect per-logit sampling parameters and fill each request's masks once."""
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

    for i, req_obj in enumerate(reqs):
        sample_param = req_obj.sampling_param
        shm_param = sample_param.shm_param
        exponential_decay_length_penalty = shm_param.exponential_decay_length_penalty.to_tuple()
        out_token_len = req_obj.get_cur_total_len() - req_obj.shm_req.input_len
        length_penalty_param.append(max(out_token_len - exponential_decay_length_penalty[0], 0))
        mask_eos_reqs.append(out_token_len < shm_param.min_new_tokens - 1)

        temperatures.append(shm_param.temperature)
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

    req_idxes_cpu = g_pin_mem_manager.gen_from_list(key="req_idxes", data=req_idxes, dtype=torch.int32)
    temperatures_cpu = g_pin_mem_manager.gen_from_list(key="temperatures", data=temperatures, dtype=torch.float32)
    top_ps_cpu = g_pin_mem_manager.gen_from_list(key="top_ps", data=top_ps, dtype=torch.float32)
    top_ks_cpu = g_pin_mem_manager.gen_from_list(key="top_ks", data=top_ks, dtype=torch.int32)
    length_penalty_param_cpu = g_pin_mem_manager.gen_from_list(
        key="length_penalty_param", data=length_penalty_param, dtype=torch.int32
    )
    mask_eos_reqs_cpu = g_pin_mem_manager.gen_from_list(key="mask_eos_reqs", data=mask_eos_reqs, dtype=torch.bool)

    if has_invalid_token_ids:
        invalid_token_ids_cpu = g_pin_mem_manager.gen_from_list(
            key="invalid_token_ids", data=invalid_token_ids, dtype=torch.int32
        )
        cu_invalid_token_num_cpu = g_pin_mem_manager.gen_from_list(
            key="cu_invalid_token_num", data=cu_invalid_token_num, dtype=torch.int32
        )

    runtime: HardwareBackendRuntime = get_runtime()
    return (
        runtime.to_device(tensor=req_idxes_cpu, non_blocking=True),
        runtime.to_device(tensor=temperatures_cpu, non_blocking=True),
        runtime.to_device(tensor=top_ps_cpu, non_blocking=True),
        runtime.to_device(tensor=top_ks_cpu, non_blocking=True),
        runtime.to_device(tensor=length_penalty_param_cpu, non_blocking=True),
        runtime.to_device(tensor=mask_eos_reqs_cpu, non_blocking=True),
        runtime.to_device(tensor=invalid_token_ids_cpu, non_blocking=True) if has_invalid_token_ids else None,
        runtime.to_device(tensor=cu_invalid_token_num_cpu, non_blocking=True) if has_invalid_token_ids else None,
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
    sampling_params_manager.req_to_bitmask_enabled[req_obj.req_idx] = enabled
    return enabled


def _advance_generator_seed_offset(generator: torch.Generator, increment: int) -> Tuple[int, int]:
    """读取 CUDA Philox generator 当前 (seed, offset) 并在 CPU 侧推进 offset（零 GPU 同步）。"""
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
    """两阶段 Triton 单遍温度缩放 Gumbel-Max 分类采样，同时计算精确归一化 logprob。"""
    batch, vocab = logits.shape
    device = logits.device
    if batch == 0:
        return (
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )
    quartets_per_row = (vocab + 3) // 4
    step_inc = ((quartets_per_row + 3) // 4) * 4

    rng_cpu = g_pin_mem_manager.alloc_pin_tensor(key="cat_sample_rng", size=2 * batch, dtype=torch.int64)
    rng_np = rng_cpu.numpy()
    seeds_np = rng_np[:batch]
    offsets_np = rng_np[batch:]

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    default_gen = torch.cuda.default_generators[dev_idx]
    if not exist_req_use_random_seed:
        g_seed, g_offset = _advance_generator_seed_offset(generator=default_gen, increment=batch * step_inc)
        seeds_np[:] = g_seed
        offsets_np[:] = g_offset + np.arange(batch, dtype=np.int64) * step_inc
    else:
        unseeded_positions: List[int] = []
        gen_groups: List[Tuple[torch.Generator, List[int]]] = []
        gen_map = {}
        for i, req in enumerate(reqs):
            gen = req.generator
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
            g_seed, g_offset = _advance_generator_seed_offset(
                generator=default_gen, increment=len(unseeded_positions) * step_inc
            )
            for k, pos in enumerate(unseeded_positions):
                seeds_np[pos] = g_seed
                offsets_np[pos] = g_offset + k * step_inc
        for gen, positions in gen_groups:
            s_g, o_g = _advance_generator_seed_offset(generator=gen, increment=len(positions) * step_inc)
            for k, pos in enumerate(positions):
                seeds_np[pos] = s_g
                offsets_np[pos] = o_g + k * step_inc

    rng_gpu = rng_cpu.to(device=device, non_blocking=True)
    row_seeds = rng_gpu[:batch]
    row_offsets = rng_gpu[batch:]

    block_q = 512
    chunks = triton.cdiv(vocab, block_q * 4)
    scratch_f32 = torch.empty((4, batch, chunks), dtype=torch.float32, device=device)
    winners = torch.empty((batch, chunks), dtype=torch.int32, device=device)
    out_token_ids = torch.empty((batch,), dtype=torch.int64, device=device)
    out_logprobs = torch.empty((batch,), dtype=torch.float32, device=device)

    has_temp = b_temperatures is not None
    temp_arg = b_temperatures if has_temp else scratch_f32
    _categorical_sample_partial[(batch, chunks)](
        logits=logits,
        logits_stride_b=logits.stride(0),
        temperatures=temp_arg,
        row_seeds=row_seeds,
        row_offsets=row_offsets,
        scratch_f32=scratch_f32,
        winners=winners,
        vocab=vocab,
        chunks=chunks,
        HAS_TEMP=has_temp,
        BLOCK_Q=block_q,
        num_warps=4,
    )
    _categorical_sample_finish[(batch,)](
        scratch_f32=scratch_f32,
        winners=winners,
        out_token_ids=out_token_ids,
        out_logprobs=out_logprobs,
        batch_size=batch,
        chunks=chunks,
        BLOCK_C=max(16, triton.next_power_of_2(chunks)),
        num_warps=4,
    )
    return out_token_ids, out_logprobs


@triton.jit(do_not_specialize=["logits_stride_b", "vocab", "chunks"])
def _categorical_sample_partial(
    logits: tl.tensor,
    logits_stride_b: tl.int64,
    temperatures: tl.tensor,
    row_seeds: tl.tensor,
    row_offsets: tl.tensor,
    scratch_f32: tl.tensor,
    winners: tl.tensor,
    vocab: int,
    chunks: int,
    HAS_TEMP: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    # 保持词表索引向量为 int32，仅把标量行步长与随机偏移基址保持为 int64（D-08）。
    q = chunk * BLOCK_Q + tl.arange(0, BLOCK_Q)
    base_v = q * 4

    seed = tl.load(row_seeds + b)
    base_offset = tl.load(row_offsets + b)
    u0, u1, u2, u3 = tl.rand4x(seed, base_offset + q)

    if HAS_TEMP:
        inv_temp = 1.0 / tl.load(temperatures + b)
    else:
        inv_temp = 1.0

    row_ptr = logits + b * logits_stride_b

    v0 = base_v
    m0 = v0 < vocab
    s0 = tl.where(m0, tl.load(row_ptr + v0, mask=m0, other=-float("inf")).to(tl.float32) * inv_temp, -float("inf"))
    f0 = s0 > -float("inf")
    g0 = -tl.log(tl.maximum(-tl.log(tl.maximum(u0, 1e-20)), 1e-20))
    p0 = tl.where(f0, s0 + g0, -float("inf"))

    v1 = base_v + 1
    m1 = v1 < vocab
    s1 = tl.where(m1, tl.load(row_ptr + v1, mask=m1, other=-float("inf")).to(tl.float32) * inv_temp, -float("inf"))
    f1 = s1 > -float("inf")
    g1 = -tl.log(tl.maximum(-tl.log(tl.maximum(u1, 1e-20)), 1e-20))
    p1 = tl.where(f1, s1 + g1, -float("inf"))

    v2 = base_v + 2
    m2 = v2 < vocab
    s2 = tl.where(m2, tl.load(row_ptr + v2, mask=m2, other=-float("inf")).to(tl.float32) * inv_temp, -float("inf"))
    f2 = s2 > -float("inf")
    g2 = -tl.log(tl.maximum(-tl.log(tl.maximum(u2, 1e-20)), 1e-20))
    p2 = tl.where(f2, s2 + g2, -float("inf"))

    v3 = base_v + 3
    m3 = v3 < vocab
    s3 = tl.where(m3, tl.load(row_ptr + v3, mask=m3, other=-float("inf")).to(tl.float32) * inv_temp, -float("inf"))
    f3 = s3 > -float("inf")
    g3 = -tl.log(tl.maximum(-tl.log(tl.maximum(u3, 1e-20)), 1e-20))
    p3 = tl.where(f3, s3 + g3, -float("inf"))

    q_max = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
    chunk_max = tl.max(q_max, axis=0)
    q_sum = (
        tl.where(f0, tl.exp(tl.where(f0, s0 - chunk_max, -float("inf"))), 0.0)
        + tl.where(f1, tl.exp(tl.where(f1, s1 - chunk_max, -float("inf"))), 0.0)
        + tl.where(f2, tl.exp(tl.where(f2, s2 - chunk_max, -float("inf"))), 0.0)
        + tl.where(f3, tl.exp(tl.where(f3, s3 - chunk_max, -float("inf"))), 0.0)
    )
    chunk_sum = tl.sum(q_sum, axis=0)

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

    chunks_i64 = tl.cast(chunks, tl.int64)
    plane = tl.num_programs(0).to(tl.int64) * chunks_i64
    out_off = b * chunks_i64 + tl.cast(chunk, tl.int64)
    tl.store(scratch_f32 + out_off, chunk_max)
    tl.store(scratch_f32 + plane + out_off, chunk_sum)
    tl.store(scratch_f32 + 2 * plane + out_off, chunk_best)
    tl.store(scratch_f32 + 3 * plane + out_off, chunk_win_logit)
    tl.store(winners + out_off, chunk_win)


@triton.jit(do_not_specialize=["batch_size", "chunks"])
def _categorical_sample_finish(
    scratch_f32: tl.tensor,
    winners: tl.tensor,
    out_token_ids: tl.tensor,
    out_logprobs: tl.tensor,
    batch_size: int,
    chunks: int,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK_C)
    valid = c < chunks
    chunks_i64 = tl.cast(chunks, tl.int64)
    plane = tl.cast(batch_size, tl.int64) * chunks_i64
    # 保持分块索引向量 c 为 int32，仅把标量行偏移提升为 int64（D-08）。
    row_off = b * chunks_i64

    m = tl.load(scratch_f32 + row_off + c, mask=valid, other=-float("inf"))
    s = tl.load(scratch_f32 + plane + row_off + c, mask=valid, other=0.0)
    bs = tl.load(scratch_f32 + 2 * plane + row_off + c, mask=valid, other=-float("inf"))
    wl = tl.load(scratch_f32 + 3 * plane + row_off + c, mask=valid, other=-float("inf"))
    w = tl.load(winners + row_off + c, mask=valid, other=2147483647)

    row_max = tl.max(m, axis=0)
    valid_m = (m > -float("inf")) & valid
    row_sum = tl.sum(tl.where(valid_m, s * tl.exp(tl.where(valid_m, m - row_max, -float("inf"))), 0.0), axis=0)

    best_score = tl.max(bs, axis=0)
    win_id = tl.min(tl.where((bs == best_score) & valid, w, 2147483647), axis=0)
    win_logit = tl.max(tl.where((w == win_id) & valid, wl, -float("inf")), axis=0)

    logprob = tl.where(row_sum > 0.0, win_logit - (row_max + tl.log(row_sum)), -float("inf"))
    tl.store(out_token_ids + b, win_id.to(tl.int64))
    tl.store(out_logprobs + b, logprob)
