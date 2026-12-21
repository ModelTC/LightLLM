import torch
import triton
import triton.language as tl


@torch.no_grad()
def gen_decode_params(b_kv_seq_len: torch.Tensor):
    """在单次 Triton kernel 中生成 decode 阶段所需的序列元数据。

    参数:
        b_kv_seq_len: 一维 CUDA 张量，shape 为 [batch_size]，dtype 为 int32 或 int64，
            表示当前 batch 中每条请求的 KV 序列总长度（允许非连续 strided 视图）。

    返回:
        (b_q_seq_len, b1_cu_q_seq_len, b_kv_seq_len, b1_cu_kv_seq_len, position_ids)
        - b_q_seq_len: shape [batch_size], int32，每条请求固定为 1。
        - b1_cu_q_seq_len: shape [batch_size + 1], int32，前补 0 的 query 累计长度。
        - b_kv_seq_len: shape [batch_size]，直接透传输入张量，不做拷贝。
        - b1_cu_kv_seq_len: shape [batch_size + 1], int32，前补 0 的 KV 累计长度（超出 int32 范围按模 2^32 回绕）。
        - position_ids: shape [batch_size]，与输入 dtype 一致的连续张量，值为 b_kv_seq_len - 1。

    示例:
        >>> b_kv_seq_len = torch.tensor([3, 5, 2], dtype=torch.int32, device="cuda")
        >>> gen_decode_params(b_kv_seq_len)
        # b_q_seq_len      = tensor([1, 1, 1], dtype=torch.int32)
        # b1_cu_q_seq_len  = tensor([0, 1, 2, 3], dtype=torch.int32)
        # b_kv_seq_len     = tensor([3, 5, 2], dtype=torch.int32)     # 与输入同一对象
        # b1_cu_kv_seq_len = tensor([0, 3, 8, 10], dtype=torch.int32)
        # position_ids     = tensor([2, 4, 1], dtype=torch.int32)
    """
    assert b_kv_seq_len.ndim == 1, f"b_kv_seq_len must be 1D, got shape {tuple(b_kv_seq_len.shape)}"
    assert b_kv_seq_len.is_cuda, f"b_kv_seq_len must be a CUDA tensor, got device {b_kv_seq_len.device}"
    assert b_kv_seq_len.dtype in (
        torch.int32,
        torch.int64,
    ), f"b_kv_seq_len must be int32 or int64, got {b_kv_seq_len.dtype}"
    rows = b_kv_seq_len.shape[0]
    b_q_seq_len = torch.empty(size=(rows,), dtype=torch.int32, device=b_kv_seq_len.device)
    b1_cu_q_seq_len = torch.empty(size=(rows + 1,), dtype=torch.int32, device=b_kv_seq_len.device)
    b1_cu_kv_seq_len = torch.empty_like(input=b1_cu_q_seq_len)
    position_ids = torch.empty_like(input=b_kv_seq_len)
    _gen_decode_params_kernel[(1,)](
        seq_len=b_kv_seq_len,
        q_len=b_q_seq_len,
        cu_q_len=b1_cu_q_seq_len,
        cu_kv_len=b1_cu_kv_seq_len,
        position=position_ids,
        rows=rows,
        seq_stride=b_kv_seq_len.stride(0),
        BLOCK=1024,
        num_warps=4,
    )
    return b_q_seq_len, b1_cu_q_seq_len, b_kv_seq_len, b1_cu_kv_seq_len, position_ids


@triton.jit
def _gen_decode_params_kernel(
    seq_len,
    q_len,
    cu_q_len,
    cu_kv_len,
    position,
    rows,
    seq_stride,
    BLOCK: tl.constexpr,
):
    """单 CTA 按 BLOCK 分块扫描 seq_len，同时写出 q/cu_q/cu_kv/position 四个输出张量。"""
    lane = tl.arange(start=0, end=BLOCK)
    tl.store(pointer=cu_q_len, value=0)
    tl.store(pointer=cu_kv_len, value=0)
    # b1_cu_kv_seq_len 为 int32，模 2^32 进位与 int64 累加后截断的结果完全等价。
    carry = 0
    for start in range(0, rows, BLOCK):
        row = start + lane
        valid = row < rows
        length = tl.load(pointer=seq_len + row.to(tl.int64) * seq_stride, mask=valid, other=0)
        length_i32 = length.to(tl.int32)
        scanned = tl.cumsum(input=length_i32, axis=0) + carry
        tl.store(pointer=q_len + row, value=1, mask=valid)
        tl.store(pointer=cu_q_len + row + 1, value=row + 1, mask=valid)
        tl.store(pointer=cu_kv_len + row + 1, value=scanned, mask=valid)
        tl.store(pointer=position + row, value=length - 1, mask=valid)
        carry += tl.sum(input=length_i32, axis=0)
