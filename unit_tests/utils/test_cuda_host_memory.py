import mmap

import pytest
import torch

from lightllm.utils import cuda_host_memory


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
