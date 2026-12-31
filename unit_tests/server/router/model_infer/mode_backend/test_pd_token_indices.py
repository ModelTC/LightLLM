"""PD 索引由普通 CPU Tensor 上传，使用实际拷贝流并跳过运行态任务。"""

from types import SimpleNamespace
from unittest.mock import Mock
from queue import Queue

import numpy as np
import pytest
import torch

from lightllm.platform import DeviceLike, get_runtime
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl import decode_trans_process
from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl import prefill_trans_process


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("prefill", [True, False])
def test_pd_uploads_cpu_indices_on_copy_stream_and_skips_runtime_pages(
    monkeypatch: pytest.MonkeyPatch,
    prefill: bool,
) -> None:
    implementation = prefill_trans_process if prefill else decode_trans_process
    module_class = implementation._PrefillTransModule if prefill else implementation._DecodeTransModule
    device_id = torch.cuda.current_device()
    args = SimpleNamespace(tp=2, dp=2, nnodes=1, pd_kv_page_num=2, pd_kv_page_size=4, pd_node_id=1)
    resource = SimpleNamespace(
        get_pd_operator=lambda: SimpleNamespace(
            get_page_bytes=lambda: 64,
            get_pd_page_kind_payload_bytes=lambda kind: 64,
        )
    )
    uploads = []
    copies = []
    runtime = get_runtime()
    original_to_device = runtime.to_device

    def track_upload(
        tensor: torch.Tensor, device: DeviceLike | None = None, non_blocking: bool = False
    ) -> torch.Tensor:
        uploads.append((tensor.device.type, device, tensor.is_pinned(), non_blocking, torch.cuda.current_stream()))
        return original_to_device(tensor=tensor, device=device, non_blocking=non_blocking)

    def capture_copy(**kwargs: object) -> None:
        indices = kwargs["token_indices"]
        copies.append((kwargs, None if indices is None else indices.clone()))

    monkeypatch.setattr(runtime, "to_device", track_upload)
    monkeypatch.setattr(implementation, "copy_page", capture_copy)
    monkeypatch.setattr(implementation, "create_kv_transporter", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(implementation.threading.Thread, "start", lambda self: None)
    # 本用例只验证 GPU 索引拷贝，不启动 KV 握手上报通道。
    monkeypatch.setattr(decode_trans_process.ReportIpc, "Push", Mock())
    module = module_class(
        args=args,
        device_id=device_id,
        task_in_queue=None,
        task_out_queue=None,
        resource_managers=[resource, resource],
    )

    # 构造时两个 DP 的预热均上传单个零索引。
    assert module.kv_move_buffer.device == torch.device("cuda", device_id)
    assert [indices.cpu().tolist() for _, indices in copies] == [[0], [0]]
    assert [kwargs["dp_rank_in_node"] for kwargs, _ in copies] == [0, 1]

    tasks = [
        SimpleNamespace(
            mem_indexes=indices,
            page_kind=kind,
            src_page_index=page,
            dst_page_index=page,
            prefill_dp_index=0,
            decode_dp_index=0,
            req_idx=1,
            end_kv_index=7,
            xfer_handle=None,
        )
        for page, kind, indices in [
            (0, "kv", np.array([5, 1, 7], dtype=np.int32)),
            (1, "kv", np.array([2], dtype=np.int32)),
            (0, "att_state", np.empty(shape=0, dtype=np.int32)),
        ]
    ]
    task_queue = module.local_copy_kv_queue if prefill else module.ready_page_task_queue
    copy_loop = module.local_copy_kv_loop if prefill else module.read_page_to_mems_loop
    monkeypatch.setattr(task_queue, "get", Mock(side_effect=[*tasks, _StopLoop()]))
    with pytest.raises(_StopLoop):
        copy_loop()
    module.copy_cuda_stream.synchronize()

    copied_indices = [None if indices is None else indices.cpu().tolist() for _, indices in copies[2:]]
    assert copied_indices == [[5, 1, 7], [2], None]
    assert len(uploads) == 4  # 两次预热、两次 KV 上传；运行态任务不访问 mem_indexes。

    # 下一批使用较短的索引，验证上传的数据与本次任务一致。
    tasks[0].mem_indexes = np.array([9, 8], dtype=np.int32)
    monkeypatch.setattr(task_queue, "get", Mock(side_effect=[tasks[0], _StopLoop()]))
    with pytest.raises(_StopLoop):
        copy_loop()
    module.copy_cuda_stream.synchronize()
    assert copies[-1][1].cpu().tolist() == [9, 8]
    # 即使当前卡恰好正确，也要检查预热和实际上传均显式传入了缓冲区设备。
    assert len(uploads) == 5
    for source, device, pinned, non_blocking, stream in uploads:
        assert source == "cpu" and not pinned and non_blocking
        assert device == module.kv_move_buffer.device
        assert stream == module.copy_cuda_stream
    assert all(kwargs["write_to_pd_page"] is prefill for kwargs, _ in copies)
    assert all(
        indices is None or (indices.device == module.kv_move_buffer.device and indices.dtype == torch.long)
        for _, indices in copies
    )


class _StopLoop(Exception):
    pass


def test_failed_receive_is_not_read_or_copied(monkeypatch: pytest.MonkeyPatch) -> None:
    module = decode_trans_process._DecodeTransModule.__new__(decode_trans_process._DecodeTransModule)
    module.device_id = 0
    module.failed_queue = Queue()
    handle = SimpleNamespace(check_status=Mock(return_value="ERR"), error_info="recv failed")
    task = SimpleNamespace(xfer_handle=handle)
    module.transporter = SimpleNamespace(check_task_status=Mock(return_value="ERR"))
    module.ready_page_task_queue = SimpleNamespace(get=Mock(side_effect=[task, _StopLoop()]))
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    copy = Mock()
    monkeypatch.setattr(decode_trans_process, "copy_page", copy)

    with pytest.raises(_StopLoop):
        module.read_page_to_mems_loop()

    assert module.failed_queue.get_nowait() is task
    assert task.error_info == "recv failed"
    copy.assert_not_called()
