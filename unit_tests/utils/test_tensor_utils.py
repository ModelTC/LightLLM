import pytest
import torch

from lightllm.utils.tensor_utils import tensor_to_no_ref_tensor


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
