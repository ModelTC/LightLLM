from types import SimpleNamespace

import torch

from lightllm.server.router.model_infer.mode_backend import base_backend


def test_prefill_and_decode_counts_use_one_collective_in_rank_order(monkeypatch):
    backend = SimpleNamespace(
        dp_gather_item_tensor=torch.empty(2, dtype=torch.int32),
        dp_all_gather_tensor=torch.empty(8, dtype=torch.int32),
    )
    calls = []

    def gather(output, local, group, async_op):
        assert group is None and not async_op
        calls.append(local.tolist())
        output.copy_(torch.tensor([0, 0, *local.tolist(), 7, 0, 0, 2]))

    monkeypatch.setattr(base_backend, "all_gather_into_tensor", gather)
    prefill, decode = base_backend.ModeBackend._dp_all_gather_prefill_and_decode_req_num(backend, [1], [2, 3, 4])
    assert calls == [[1, 3]]
    assert prefill.tolist() == [0, 1, 7, 0]
    assert decode.tolist() == [0, 3, 0, 2]
