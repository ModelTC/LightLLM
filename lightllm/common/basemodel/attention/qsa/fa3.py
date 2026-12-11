"""Compatibility imports. QSA now lives with the attention backends."""

from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_head.utils import qsa_fp8_per_head_fa3_attention
from lightllm.common.attention.backend.backends.qsa.qsa_fp8_per_tensor.utils import qsa_fp8_per_tensor_fa3_attention
from lightllm.common.attention.backend.backends.qsa.qsa_noquant.utils import qsa_fa3_attention

__all__ = ["qsa_fa3_attention", "qsa_fp8_per_head_fa3_attention", "qsa_fp8_per_tensor_fa3_attention"]
