import mmap
from unittest.mock import Mock

import pytest
import torch

from lightllm.utils import cuda_host_memory


def test_registers_whole_storage_once(monkeypatch):
    tensor = torch.frombuffer(mmap.mmap(-1, 2 * mmap.PAGESIZE), dtype=torch.uint8)
    monkeypatch.setattr(cuda_host_memory, "HOST_REGISTER_CHUNK_BYTES", mmap.PAGESIZE)
    register = Mock()
    monkeypatch.setattr(cuda_host_memory, "register_host_memory", register)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(cuda_host_memory, "_unregister_cpu_storage", Mock())
    cuda_host_memory.register_cpu_tensor_storage(tensor[mmap.PAGESIZE :])
    register.assert_called_once_with(tensor.data_ptr(), tensor.nbytes)


def test_registration_failure_logs_compaction_hint_and_reraises(monkeypatch):
    monkeypatch.setattr(cuda_host_memory, "HOST_REGISTER_CHUNK_BYTES", mmap.PAGESIZE)
    tensor = torch.empty(2 * mmap.PAGESIZE, dtype=torch.uint8)
    error = RuntimeError("invalid argument")
    register = Mock(side_effect=error)
    unregister = Mock()
    log_error = Mock()
    monkeypatch.setattr(cuda_host_memory, "register_host_memory", register)
    monkeypatch.setattr(cuda_host_memory, "unregister_host_memory", unregister)
    monkeypatch.setattr(cuda_host_memory.logger, "error", log_error)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    with pytest.raises(RuntimeError) as exc:
        cuda_host_memory.register_cpu_tensor_storage(tensor)

    assert exc.value is error
    register.assert_called_once_with(tensor.data_ptr(), tensor.nbytes)
    unregister.assert_not_called()
    log_error.assert_called_once()
    message = log_error.call_args.args[0]
    assert "cudaHostRegister" in message
    assert "invalid argument" in message
    assert "echo 1 | sudo tee /proc/sys/vm/compact_memory" in message
    assert "restart the service" in message


def test_segmented_registration_rolls_back_only_completed_ranges(monkeypatch):
    page = mmap.PAGESIZE
    mapping = mmap.mmap(-1, 2 * page + 17)
    tensor = torch.frombuffer(mapping, dtype=torch.uint8, offset=3)
    base = tensor.data_ptr()
    calls, removed = [], []

    def register(address, size):
        calls.append((address, size))
        if len(calls) == 3:
            raise RuntimeError("registration failed")

    monkeypatch.setattr(cuda_host_memory, "HOST_REGISTER_CHUNK_BYTES", page)
    monkeypatch.setattr(cuda_host_memory, "register_host_memory", register)
    monkeypatch.setattr(cuda_host_memory, "unregister_host_memory", removed.append)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(RuntimeError, match="registration failed"):
        cuda_host_memory.register_cpu_tensor_storage(tensor[page:], chunked=True)
    assert calls == [(base, page - 3), (base + page - 3, page), (base + 2 * page - 3, 17)]
    assert removed == [base + page - 3, base]
