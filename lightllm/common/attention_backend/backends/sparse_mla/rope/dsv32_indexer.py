"""DeepSeek V3.2 的 indexer 坐标。一步里的各层共用。

ks 到 ke 覆盖每行 query 在按请求 ragged 布局里的可见 key，lengths 是 ke 减 ks。
ragged 张量把这些位置映射到 cache 槽。用这份 metadata 的稀疏步都带这些坐标。
decode 把 slot map 写进这个实例的复用切段，大小按最大 decode 行数和序列长度计算。
manager 在每步建 metadata 之前把游标归零。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from lightllm.utils.dist_utils import get_current_device_id

if TYPE_CHECKING:
    from lightllm.common.attention_backend.backend import AttentionBackend
    from lightllm.common.basemodel.infer_struct import InferStateInfo


def dsv32_ragged_reused_bytes(backend: AttentionBackend) -> int:
    # 一个 decode 实例的 int32 slot map：最大 decode 行数乘序列容量。
    # manager 把同一阶段各实例相加，含两个 microbatch。建 metadata 前游标归零，每步切到同一段。
    seq_capacity = max(backend.max_seq_len, backend.graph_max_kv_seq_len or 0)
    return backend.max_decode_rows * seq_capacity * torch.int32.itemsize


def build_dsv32_indexer_tensors(
    backend: AttentionBackend,
    infer_state: InferStateInfo,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回这一步的 (ks, ke, lengths, ragged_mem_index)。"""
    from lightllm.common.basemodel.triton_kernel.gen_nsa_ks_ke import gen_nsa_ks_ke

    if infer_state.is_prefill:
        q_token_num = infer_state.input_ids.shape[0]
        ragged_mem_index = torch.empty(infer_state.total_token_num, dtype=torch.int32, device=get_current_device_id())
    else:
        q_token_num = infer_state.b_seq_len.shape[0]
        # 这一刀在建 metadata 前已经归零的 reused 游标上。eager 和 CUDA graph 都写这里。
        flat = infer_state.attention_backend_manager.alloc_reused_bytes(nbytes=backend.get_reused_buffer_bytes())
        slot = flat.view(dtype=torch.int32)
        # 图捕获发生在 metadata 之后，捕获时会把 total_token_num 改成 graph 容量。
        # 图里记下的是这块 view 的长度，所以 capture/replay 按 batch * graph KV 上限切，eager 才用当步 token 数。
        from lightllm.common.basemodel.infer_struct import GraphMode

        if infer_state.graph_mode is GraphMode.EAGER:
            visible = infer_state.total_token_num
        else:
            visible = infer_state.batch_size * backend.graph_max_kv_seq_len
        assert visible <= slot.numel(), f"ragged slot map needs {visible} entries but the reused cut has {slot.numel()}"
        ragged_mem_index = slot[:visible]
    key_starts, key_ends, lengths = gen_nsa_ks_ke(
        b_seq_len=infer_state.b_seq_len,
        b_q_seq_len=infer_state.b_q_seq_len,
        b_req_idx=infer_state.b_req_idx,
        req_to_token_index=infer_state.req_manager.req_to_token_indexs,
        q_token_num=q_token_num,
        ragged_mem_index=ragged_mem_index,
        hold_req_idx=infer_state.req_manager.HOLD_REQUEST_ID,
    )
    return key_starts, key_ends, lengths, ragged_mem_index
