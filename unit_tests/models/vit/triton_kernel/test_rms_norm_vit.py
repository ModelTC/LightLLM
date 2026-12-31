from unittest.mock import Mock

import pytest
import torch

from lightllm.models.vit.triton_kernel import rms_norm_vit


def test_rms_norm_contiguity(monkeypatch):
    """Reject strided weights and hidden states before launching the RMSNorm kernel."""
    launch = Mock()
    monkeypatch.setattr(rms_norm_vit, "rms_norm_kernel", {(4,): launch})
    hidden = torch.ones(4, 512, device="cpu")[:, ::2]
    weight = torch.arange(512, dtype=torch.float32, device="cpu")[::2]

    with pytest.raises(AssertionError, match="weight must be contiguous"):
        rms_norm_vit.rms_norm(hidden.contiguous(), weight)
    with pytest.raises(AssertionError, match="hidden_states must be contiguous"):
        rms_norm_vit.rms_norm(hidden, weight.contiguous())
    launch.assert_not_called()

    rms_norm_vit.rms_norm(hidden.contiguous(), weight.contiguous())
    launch.assert_called_once()
