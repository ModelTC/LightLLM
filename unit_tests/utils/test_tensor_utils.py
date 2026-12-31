import gc

import pytest
import torch

from lightllm.utils.tensor_utils import ptr_to_tensor, tensor_to_no_ref_tensor


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_empty_graph_output_has_no_storage_reference(device):
    original = torch.empty((17, 32), dtype=torch.bfloat16, device=device)
    empty = original[:0]

    result = tensor_to_no_ref_tensor(empty)

    assert result.shape == empty.shape
    assert result.dtype == empty.dtype
    assert result.device == empty.device
    assert result.untyped_storage().nbytes() == 0


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_ptr_to_tensor_and_no_ref_views_across_layouts(device):
    base = torch.arange(60, dtype=torch.bfloat16, device=device).view(6, 10)
    raw = ptr_to_tensor(
        device_ptr=base.data_ptr(),
        nbytes=base.numel() * base.element_size(),
        device=base.device,
    )
    assert raw.dtype == torch.uint8
    assert raw.device == base.device
    assert raw.data_ptr() == base.data_ptr()
    assert torch.equal(raw.view(base.dtype).view(base.shape), base)

    cases = [
        base,
        base[1::2, 2:9:2],
        base.t(),
        base[:1, :4].expand(3, 4),
        torch.tensor(3.5, dtype=torch.float32, device=device),
    ]
    for origin in cases:
        view = tensor_to_no_ref_tensor(origin)
        assert view.shape == origin.shape
        assert view.stride() == origin.stride()
        assert view.dtype == origin.dtype
        assert view.device == origin.device
        assert view.data_ptr() == origin.data_ptr()
        assert torch.equal(view, origin)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tensor_to_no_ref_tensor_releases_origin_storage_and_works_in_cuda_graph():
    # 先回收前序用例遗留的循环引用，避免影响显存基线。
    gc.collect()
    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    big = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    detached = tensor_to_no_ref_tensor(big)
    del big
    gc.collect()
    assert torch.cuda.memory_allocated() == base_mem
    del detached

    graph = torch.cuda.CUDAGraph()
    inp = torch.randn((4, 8), dtype=torch.bfloat16, device="cuda")
    with torch.cuda.graph(graph):
        out = inp * 2
        out_view = tensor_to_no_ref_tensor(out)
        del out
    graph.replay()
    assert torch.allclose(out_view, inp * 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("unindexed_device", ["cuda", torch.device("cuda")])
def test_ptr_to_tensor_accepts_unindexed_accelerator_device(unindexed_device: str | torch.device) -> None:
    base = torch.arange(16, dtype=torch.uint8, device="cuda:0")
    raw = ptr_to_tensor(device_ptr=base.data_ptr(), nbytes=base.numel(), device=unindexed_device)
    assert raw.device == base.device
    assert raw.data_ptr() == base.data_ptr()
    assert torch.equal(raw, base)
