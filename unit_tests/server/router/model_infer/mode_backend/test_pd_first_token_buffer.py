import pickle
import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from lightllm.server.core.objs import FinishStatus
from lightllm.server.pd_io_struct import PDChunckedTransTask, PDChunckedTransTaskGroup, PDChunckedTransTaskRet
from lightllm.server.router.model_infer.infer_batch import g_infer_context
from lightllm.server.router.model_infer.mode_backend.base_backend import InferReqUpdatePack, ModeBackend
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl import decode_trans_process


class _StopLoop(Exception):
    pass


class _SequenceQueue:
    def __init__(self, *values):
        self.values = list(values)

    def get(self):
        if self.values:
            return self.values.pop(0)
        raise _StopLoop()

    def put(self, value):
        self.values.append(value)


def _make_task(start, end, *, token=None, logprob=None, error=None, page_kind="kv"):
    is_empty = page_kind != "kv" or start == end
    return PDChunckedTransTask(
        request_id=7,
        start_kv_index=start,
        end_kv_index=end,
        time_out_secs=10,
        pd_master_node_id=1,
        prefill_dp_index=0,
        decode_dp_index=0,
        src_device_id=0,
        dst_device_id=0,
        mem_indexes=np.array([] if is_empty else list(range(start, end)), dtype=np.int32),
        prefill_agent_name="prefill",
        prefill_agent_metadata=b"prefill metadata",
        prefill_num_pages=1,
        prefill_page_reg_desc=b"prefill page",
        decode_agent_name=None,
        decode_agent_metadata=None,
        decode_num_pages=None,
        decode_page_reg_desc=None,
        first_gen_token_id=token,
        first_gen_token_logprob=logprob,
        error_info=error,
        page_kind=page_kind,
    )


def _make_module():
    module = decode_trans_process._DecodeTransModule.__new__(decode_trans_process._DecodeTransModule)
    module.device_id = 0
    module.args = SimpleNamespace(pd_node_id=2, pd_detail_log=False)
    module.waiting_dict_lock = threading.Lock()
    module.waiting_dict = {}
    module.transporter = SimpleNamespace(
        agent_name="decode",
        agent_metadata=b"decode metadata",
        num_pages=1,
        local_page_mem_desc=b"decode page",
        send_error_info_to_prefill_node=Mock(),
        release_xfer_handle=Mock(),
    )
    module.pd_report_push = SimpleNamespace(send=lambda message: None)
    for name in (
        "request_page_task_queue",
        "ready_page_task_queue",
        "success_queue",
        "failed_queue",
        "delayed_free_queue",
        "page_index_queue",
        "task_out_queue",
    ):
        setattr(module, name, queue.Queue())
    return module


def _dispatch(module, tasks):
    module.recv_task_group_queue = _SequenceQueue(PDChunckedTransTaskGroup(tasks))
    with pytest.raises(_StopLoop):
        module.dispatch_task_loop()


def _run_success(module, *tasks):
    for task in tasks:
        module.waiting_dict.pop(task.get_key(), None)
    module.success_queue = _SequenceQueue(*((None, None, t) for t in tasks))
    with pytest.raises(_StopLoop):
        module.success_loop()


def _run_fail(module, *tasks):
    for task in tasks:
        module.waiting_dict.pop(task.get_key(), None)
    module.failed_queue = _SequenceQueue(*tasks)
    with pytest.raises(_StopLoop):
        module.fail_loop()


def test_first_token_moves_to_last_successful_task(monkeypatch):
    monkeypatch.setattr(decode_trans_process.torch.cuda, "set_device", lambda _device: None)
    module = _make_module()
    t0 = _make_task(0, 64)
    t1 = _make_task(64, 64, token=1234, logprob=-0.5, page_kind="att_state")
    _dispatch(module, [t0, t1])

    # att_state (with first token) finishes before kv task t0.
    _run_success(module, t1, t0)
    rets = [module.task_out_queue.get_nowait(), module.task_out_queue.get_nowait()]
    assert (rets[0].start_kv_index, rets[0].end_kv_index) == (64, 64)
    assert (rets[0].first_gen_token_id, rets[0].first_gen_token_logprob) == (None, None)
    assert (rets[1].start_kv_index, rets[1].end_kv_index) == (0, 64)
    assert (rets[1].first_gen_token_id, rets[1].first_gen_token_logprob) == (1234, -0.5)


def test_single_task_group_keeps_first_token(monkeypatch):
    monkeypatch.setattr(decode_trans_process.torch.cuda, "set_device", lambda _device: None)
    module = _make_module()
    t0 = _make_task(0, 1, token=99, logprob=-0.1)
    _dispatch(module, [t0])

    _run_success(module, t0)
    ret = module.task_out_queue.get_nowait()
    assert (ret.first_gen_token_id, ret.first_gen_token_logprob) == (99, -0.1)


def test_token_task_success_then_other_task_fail_drops_first_token(monkeypatch):
    monkeypatch.setattr(decode_trans_process.torch.cuda, "set_device", lambda _device: None)
    module = _make_module()
    t0 = _make_task(0, 64)
    t1 = _make_task(64, 64, token=1234, logprob=-0.5, page_kind="att_state")
    _dispatch(module, [t0, t1])

    _run_success(module, t1)
    t0.error_info = "xfer failed"
    _run_fail(module, t0)

    rets = [module.task_out_queue.get_nowait(), module.task_out_queue.get_nowait()]
    assert not rets[0].has_error and rets[0].first_gen_token_id is None
    assert rets[1].has_error and rets[1].first_gen_token_id is None


def test_other_task_fail_then_token_task_success_drops_first_token(monkeypatch):
    monkeypatch.setattr(decode_trans_process.torch.cuda, "set_device", lambda _device: None)
    module = _make_module()
    t0 = _make_task(0, 64)
    t1 = _make_task(64, 64, token=1234, logprob=-0.5, page_kind="att_state")
    _dispatch(module, [t0, t1])

    # t1 is already in flight (popped from waiting_dict) when t0 fails.
    module.waiting_dict.pop(t1.get_key(), None)
    t0.error_info = "xfer failed"
    _run_fail(module, t0)
    _run_success(module, t1)

    rets = [module.task_out_queue.get_nowait(), module.task_out_queue.get_nowait()]
    assert rets[0].has_error and rets[0].first_gen_token_id is None
    assert not rets[1].has_error and rets[1].first_gen_token_id is None


def test_copy_for_notify_drops_first_token_state_and_group_pickles(monkeypatch):
    monkeypatch.setattr(decode_trans_process.torch.cuda, "set_device", lambda _device: None)
    module = _make_module()
    t0 = _make_task(0, 64)
    t1 = _make_task(64, 64, token=1234, logprob=-0.5, page_kind="att_state")
    _dispatch(module, [t0, t1])

    assert t0.first_token_state is t1.first_token_state
    notify = t0.copy_for_notify()
    assert not hasattr(notify, "first_token_state")
    assert hasattr(t0, "first_token_state")

    restored = pickle.loads(pickle.dumps(PDChunckedTransTaskGroup([t0, t1]))).task_list
    assert restored[0].first_token_state is restored[1].first_token_state


@pytest.mark.parametrize("case", ["aborted", "filter_mark", "finished", "failed_task"])
def test_backend_drops_first_token_for_terminal_or_failed_request(monkeypatch, case):
    req = SimpleNamespace(
        req_id=7,
        req_idx=0,
        cur_output_len=0,
        pd_task_num=1,
        pd_task_success_num=0,
        pd_task_failed_num=1 if case == "failed_task" else 0,
        infer_aborted=(case == "aborted"),
        filter_mark=(case == "filter_mark"),
        finish_status=FinishStatus(),
    )
    if case == "finished":
        req.finish_status.set_status(FinishStatus.FINISHED_STOP)
    ret = PDChunckedTransTaskRet(
        request_id=7,
        start_kv_index=0,
        end_kv_index=64,
        has_error=False,
        first_gen_token_id=1234,
        first_gen_token_logprob=-0.5,
    )
    backend = SimpleNamespace(
        shm_pd_trans_io_buffer=SimpleNamespace(read_obj=lambda: [ret], sub_state=lambda: None),
        is_pd_decode_mode=True,
        is_master_in_dp=True,
        eos_id=[1],
        model=SimpleNamespace(
            req_manager=SimpleNamespace(
                req_sampling_params_manager=SimpleNamespace(req_to_next_token_ids=torch.zeros((1, 1), dtype=torch.long))
            )
        ),
    )
    monkeypatch.setattr(g_infer_context, "requests_mapping", {req.req_id: req})
    with patch.object(InferReqUpdatePack, "handle") as handle:
        ModeBackend._read_pd_trans_io_buffer_and_update_req_status(backend)

    assert req.pd_task_success_num == 1
    assert req.cur_output_len == 0
    handle.assert_not_called()
