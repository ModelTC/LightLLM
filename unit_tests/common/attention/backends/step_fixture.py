from types import SimpleNamespace

import torch

from lightllm.common.attention.manager import AttentionBackendManager
from lightllm.common.basemodel.infer_struct import GraphMode, InferStateInfo


def make_infer_state(
    *, req_to_token_indexs=None, pad_req_idx=None, cuda_graph_max_kv_seq_len=None, max_q_seq_len=1, **fields
) -> InferStateInfo:
    state = InferStateInfo()
    state.page_size = 1
    state.model_max_seq_len = 512
    state.max_cuda_graph_batch_size = 8
    state.max_decode_rows = 8
    state.attention_backend_manager = AttentionBackendManager()
    state.graph_mode = GraphMode.CAPTURE if cuda_graph_max_kv_seq_len is not None else GraphMode.EAGER
    state.cuda_graph_max_kv_seq_len = cuda_graph_max_kv_seq_len
    state.max_q_seq_len = max_q_seq_len
    state.req_manager = SimpleNamespace(req_to_token_indexs=req_to_token_indexs, HOLD_REQUEST_ID=pad_req_idx)
    return configure_infer_state(state, **fields)


def configure_infer_state(state: InferStateInfo, **fields) -> InferStateInfo:
    for name, value in fields.items():
        assert hasattr(state, name), name
        setattr(state, name, value)
    manager = getattr(state, "attention_backend_manager", None)
    if manager is None:
        return state
    _ensure_reused(manager)
    manager._reused_cursor = 0
    return state


def _ensure_reused(manager: AttentionBackendManager) -> None:
    """Give a test manager a reused tensor so decode can cut page tables and page indices."""
    if manager is None or manager._workspace_initialized:
        return
    if not manager._backend_registration_finished:
        manager.finish_backend_registration()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manager._reused = torch.zeros(64 << 20, dtype=torch.int8, device=device)
    manager._workspace_initialized = True
