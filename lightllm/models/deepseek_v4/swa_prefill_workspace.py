"""DeepSeek V4 prefill 的滑动窗口临时区。

运行时的 SWA 是一个定长环，只保留每个请求最近一个窗口，位置 p 落在槽 p % 环长。
长 prefill 分成多个 chunk。后一个 chunk 里靠前的 query 还要读上一段留在环里的 key，
同时这一整段又要写进同一条环。段内是一起算 attention 的，不是写一个 token 再读下一个，
所以本段后部会先把前部还要读的槽盖掉。

例如窗口长度为 4，环有 4 个槽。第一段写入位置 0..3 之后，环是：

    槽:  0  1  2  3
    key: 0  1  2  3

第二段是位置 4..7。位置 4 的 query 要看 key 1、2、3、4。整段按取模写进环会变成：

    槽:  0  1  2  3
    key: 4  5  6  7

key 1、2、3 已经没了。临时区先把还要用的前缀从环里拷出来，再接上本段，这段里线性排列、互不覆盖：

    临时区: 1  2  3  4  5  6  7

位置 4 读 1..4，位置 7 读 4..7。attention 读的是这块临时区，不是环。

临时区分两份：

* SwaPrefillBuffer 是常驻的 KV 张量，形状是 [层数, token 数, 每 token 打包字节]。模型在 _init_custom 里创建，
  这一刻还没估算 KV 容量，先占上显存，后面按剩余显存分 KV 时会把这块扣掉。token 轴先按 microbatch 各放一段
  capacity，最后一页（page_token_size 个 token）留给 HOLD 请求。draft 共用 main 的这一块，只看前面几层。
* SwaPrefillWorkspace 是某一次 prefill 的下标，只说明这个 batch 写在临时区的哪一段，不另存 KV。
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton

from lightllm.utils.dist_utils import get_current_device_id

if TYPE_CHECKING:
    from lightllm.models.deepseek_v4.infer_struct import DeepseekV4InferStateInfo


@dataclass
class SwaPrefillWorkspace:
    """一次 prefill 的下标，指向常驻临时区，本身不存 KV。"""

    # 本模型用到的层前缀，形状 [层数, token 数, 每 token 打包字节]。这一步的 attention 从这里读 KV。
    swa_buffer: torch.Tensor
    # 临时区 token 轴上最后一页的起点。补齐用的 HOLD 请求写到这一页，位置对 page_token_size 取模。
    HOLD_SWA_SLOT: int
    # [请求容量, 2]。每个请求写进临时区的区间 [ready, end)：ready 是已在 cache 里的长度，end 是本步结束位置。
    prefill_token_ranges: torch.Tensor
    # [请求容量]。该请求在临时区 token 轴上的起点。这一步没出现的请求保持 -1。
    swa_prefill_workspace_offsets: torch.Tensor


class SwaPrefillBuffer:
    """模型持有的 prefill KV 临时区。kv_buffer 形状是 [层数, token 数, 每 token 打包字节]。

    capacity 要放下本次新 token，以及每个请求窗口里已经进过 cache、但环可能已经转走的那段。
    decode 节点没有长 prefill，capacity 为 0，张量里只留 HOLD 页。
    """

    def __init__(self, model):
        from lightllm.common.attention.state.bounded_att.sliding_window.fp8_e8m0_swa_state import (
            FP8E8M0SlidingWindowConfig,
        )

        swa_config = FP8E8M0SlidingWindowConfig(
            logical_layer_ids=(0,),
            window_size=int(model.config["sliding_window"]),
            kv_dim=int(model.config["head_dim"]),
            rope_dim=int(model.config["qk_rope_head_dim"]),
            tp_world_size=model.tp_world_size_,
        )
        page_token_num = swa_config.page_token_size
        batch_max_tokens = int(model.batch_max_tokens)
        max_req_num = int(model.max_req_num)
        if model.args.run_mode == "decode":
            self.capacity = 0
        else:
            max_forward_tokens = max(batch_max_tokens, max_req_num) + 2 * model.tp_world_size_
            tokens = max_forward_tokens + max_req_num * (swa_config.window_size + 2 * page_token_num)
            self.capacity = triton.cdiv(tokens, page_token_num) * page_token_num
        token_num = (1 + int(model.args.enable_prefill_microbatch_overlap)) * self.capacity + page_token_num
        slot_bytes = swa_config.get_packed_kv_bytes(page_token_num) // page_token_num
        self.kv_buffer = torch.empty(
            (len(model.layers_infer), token_num, slot_bytes),
            dtype=torch.uint8,
            device=get_current_device_id(),
        )

    def prepare(self, infer_state: "DeepseekV4InferStateInfo") -> SwaPrefillWorkspace:
        """把这一步的请求放进已经分配好的临时区，只生成下标。"""
        from lightllm.models.deepseek_v4.triton_kernel.swa_cache import prepare_swa_prefill_workspace as stage

        swa_state = infer_state.swa_state
        layer_count = len(swa_state.config.logical_layer_ids)
        if not 0 < layer_count <= self.kv_buffer.shape[0]:
            raise ValueError(f"SWA prefill buffer has {self.kv_buffer.shape[0]} layers and cannot serve {layer_count}")
        swa_buffer = self.kv_buffer[:layer_count]
        workspace = SwaPrefillWorkspace(
            swa_buffer=swa_buffer,
            HOLD_SWA_SLOT=swa_buffer.shape[1] - swa_state.config.page_token_size,
            prefill_token_ranges=torch.zeros(
                (swa_state.request_capacity, 2), dtype=torch.int32, device=swa_buffer.device
            ),
            swa_prefill_workspace_offsets=torch.full(
                (swa_state.request_capacity,), -1, dtype=torch.int32, device=swa_buffer.device
            ),
        )
        stage(
            swa_state=swa_state,
            prefill_state=workspace,
            b_req_idx=infer_state.b_req_idx,
            b_ready_cache_len=infer_state.b_ready_cache_len,
            b_seq_len=infer_state.b_seq_len,
            workspace_base=infer_state.microbatch_index * self.capacity,
        )
        return workspace
