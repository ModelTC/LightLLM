"""Select the local TP group and submit its State-owned PD operations."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
import torch

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from lightllm.common.attention_state.manager import AttentionStateManager
    from lightllm.common.attention_state.types import StateTransferLayout
    from typing import Literal


def _is_rank0_replicated_write_layout(
    tp_transfer_layouts: Sequence[Mapping[str, StateTransferLayout]],
) -> bool:
    """Return True when rank 0 owns every write region and ranks 1..tp-1 are exact replicas."""
    if len(tp_transfer_layouts) <= 1:
        return False
    rank0_layouts = tp_transfer_layouts[0]
    if not rank0_layouts:
        return False
    for layout in rank0_layouts.values():
        if not layout.regions or not all(region.write_enabled for region in layout.regions):
            return False
    for peer_layouts in tp_transfer_layouts[1:]:
        if set(peer_layouts.keys()) != set(rank0_layouts.keys()):
            return False
        for state_name, peer_layout in peer_layouts.items():
            if any(region.write_enabled for region in peer_layout.regions):
                return False
        if _enable_all_regions_write(peer_layouts) != dict(rank0_layouts):
            return False
    return True


def _enable_all_regions_write(
    state_layouts: Mapping[str, StateTransferLayout],
) -> dict[str, StateTransferLayout]:
    return {
        state_name: replace(
            layout,
            regions=tuple(replace(region, write_enabled=True) for region in layout.regions),
        )
        for state_name, layout in state_layouts.items()
    }


def allocate_transfer_buffer(resources: AttentionStateManager, page_count: int, device: str | torch.device | int):
    if page_count <= 0:
        raise ValueError("PD buffer must contain pages")
    return torch.empty((page_count, resources.get_pd_operator().get_page_bytes()), dtype=torch.uint8, device=device)


def copy_page(
    node_att_managers: Sequence[AttentionStateManager],
    pd_page_buffers: torch.Tensor,
    pd_page_index: int,
    dp_rank_in_node: int,
    tp_world_size: int,
    token_indices: torch.Tensor | None,
    write_to_pd_page: bool,
    task_kind: Literal["kv", "att_state"] = "kv",
    req_idx: int | None = None,
    state_token_len: int | None = None,
    prefer_local_replica_rank: int | None = None,
) -> None:
    """选择节点内指定 DP 的 TP 组，检查整组布局后提交 PD 页面读写。

    node_att_managers 按节点内 DP 编号、组内 TP rank 顺序平铺。
    pd_page_buffers 是 PD 页集合，pd_page_index 选择本次传输的页。
    token_indices 在 kv 任务中为 CUDA 索引；att_state 任务传 None，不进行索引上传。
    write_to_pd_page=True 将 State 写入发送页；False 从接收页恢复 State。
    """
    tp_att_managers = node_att_managers[dp_rank_in_node * tp_world_size : (dp_rank_in_node + 1) * tp_world_size]
    assert (
        dp_rank_in_node >= 0
        and tp_world_size > 0
        and len(tp_att_managers) == tp_world_size
        and 0 <= pd_page_index < len(pd_page_buffers)
    ), "invalid PD group or page index"
    tp_transfer_layouts = []
    for att_manager in tp_att_managers:
        pd_operator = att_manager.get_pd_operator()
        match task_kind:
            case "kv":
                state_layouts = pd_operator.get_pd_full_att_page_layouts()
            case "att_state":
                state_layouts = pd_operator.get_pd_bounded_att_page_layouts()
            case _:
                assert False, f"unknown PD task kind {task_kind}"
        assert (
            state_layouts and pd_operator.get_page_bytes() == pd_page_buffers.shape[1]
        ), "PD page layout does not match this group"
        tp_transfer_layouts.append(state_layouts)

    if (
        write_to_pd_page
        and prefer_local_replica_rank is not None
        and 0 <= prefer_local_replica_rank < tp_world_size
        and _is_rank0_replicated_write_layout(tp_transfer_layouts)
    ):
        selected_pairs = [
            (
                tp_att_managers[prefer_local_replica_rank],
                _enable_all_regions_write(tp_transfer_layouts[prefer_local_replica_rank]),
            )
        ]
    else:
        selected_pairs = list(zip(tp_att_managers, tp_transfer_layouts))

    for att_manager, state_layouts in selected_pairs:
        pd_operator = att_manager.get_pd_operator()
        match task_kind:
            case "kv":
                if write_to_pd_page:
                    pd_operator.write_page(
                        pd_page_buffers=pd_page_buffers,
                        pd_page_index=pd_page_index,
                        kind=task_kind,
                        layouts=state_layouts,
                        token_indices=token_indices,
                    )
                else:
                    pd_operator.read_page(
                        pd_page_buffers=pd_page_buffers,
                        pd_page_index=pd_page_index,
                        kind=task_kind,
                        layouts=state_layouts,
                        token_indices=token_indices,
                    )
            case "att_state":
                if write_to_pd_page:
                    pd_operator.write_page(
                        pd_page_buffers=pd_page_buffers,
                        pd_page_index=pd_page_index,
                        kind=task_kind,
                        layouts=state_layouts,
                        req_idx=req_idx,
                        state_token_len=state_token_len,
                    )
                else:
                    pd_operator.read_page(
                        pd_page_buffers=pd_page_buffers,
                        pd_page_index=pd_page_index,
                        kind=task_kind,
                        layouts=state_layouts,
                        req_idx=req_idx,
                        state_token_len=state_token_len,
                    )
