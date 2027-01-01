import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel_flash_decode_stage2(
    B_Seqlen,
    Mid_O,  # [batch, head, seq_block_num, head_dim]
    Mid_O_LogExpSum,  # [batch, head, seq_block_num]
    O,  # [batch, head, head_dim]
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    stride_mid_od,
    stride_mid_o_eb,
    stride_mid_o_eh,
    stride_mid_o_es,
    stride_obs,
    stride_oh,
    stride_od,
    block_num,
    BLOCK_SEQ: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    USE_SLIDING_WINDOW: tl.constexpr,
    LEFT_SLIDING_WINDOW_SIZE: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)
    if USE_SLIDING_WINDOW:
        kv_start_index = tl.maximum(cur_batch_seq_len - 1 - LEFT_SLIDING_WINDOW_SIZE, 0)
        cur_batch_seq_len = cur_batch_seq_len - kv_start_index

    block_num = tl.minimum(tl.cdiv(cur_batch_seq_len, BLOCK_SEQ), block_num)

    sum_exp = 0.0
    max_logic = -float("inf")
    acc = tl.zeros([BLOCK_DMODEL], dtype=tl.float32)

    offs_v = cur_batch * stride_mid_ob + cur_head * stride_mid_oh + offs_d * stride_mid_od
    offs_logic = cur_batch * stride_mid_o_eb + cur_head * stride_mid_o_eh
    for block_index in range(0, block_num, 1):
        tv = tl.load(Mid_O + offs_v + block_index * stride_mid_os)
        tlogic = tl.load(Mid_O_LogExpSum + offs_logic + block_index * stride_mid_o_es)
        new_max_logic = tl.maximum(tlogic, max_logic)

        # An empty prefix has two -inf scores. Use a finite shift so both weights are zero.
        shift = tl.where(new_max_logic == -float("inf"), 0.0, new_max_logic)
        old_scale = tl.exp(max_logic - shift)
        acc *= old_scale
        exp_logic = tl.exp(tlogic - shift)
        acc += exp_logic * tl.where(tlogic == -float("inf"), 0.0, tv)
        sum_exp = sum_exp * old_scale + exp_logic
        max_logic = new_max_logic

    sum_exp = tl.where(sum_exp == 0.0, 1.0, sum_exp)
    tl.store(O + cur_batch * stride_obs + cur_head * stride_oh + offs_d * stride_od, acc / sum_exp)
    return


@torch.no_grad()
def flash_decode_stage2(mid_out, mid_out_logexpsum, B_Seqlen, out, block_seq, sliding_window=(-1, -1)):
    Lk = mid_out.shape[-1]
    assert Lk in {16, 32, 64, 128, 256, 512}
    batch, head_num = mid_out.shape[0], mid_out.shape[1]
    grid = (batch, head_num)
    block_num = mid_out.shape[2]
    sliding_window_left = int(sliding_window[0])
    use_sliding_window = sliding_window_left >= 0
    # 当前 不支持 right sliding window
    if use_sliding_window:
        assert sliding_window[1] == 0

    _fwd_kernel_flash_decode_stage2[grid](
        B_Seqlen,
        mid_out,
        mid_out_logexpsum,
        out,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_out.stride(3),
        mid_out_logexpsum.stride(0),
        mid_out_logexpsum.stride(1),
        mid_out_logexpsum.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        block_num,
        BLOCK_SEQ=block_seq,
        BLOCK_DMODEL=Lk,
        USE_SLIDING_WINDOW=use_sliding_window,
        LEFT_SLIDING_WINDOW_SIZE=sliding_window_left,
        num_warps=4,
        num_stages=2,
    )
    return
