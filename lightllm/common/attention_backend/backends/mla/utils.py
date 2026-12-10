"""MLA backends 共用的辅助函数。"""

from __future__ import annotations

import torch

from . import MLAPrefillAttInputs


def expand_mla_keys(att_inputs: MLAPrefillAttInputs, alloc_func) -> torch.Tensor:
    """把 prefill 的 key 拼成 [kv_tokens, num_heads, qk_nope_head_dim + qk_rope_head_dim]。

    每个头先放自己的 k_nope，再接上各头共用的旋转部分。结果写在 alloc_func 的临时存储里。
    """
    q, k_nope = att_inputs.q, att_inputs.k_nope
    tokens, heads, nope_dim = k_nope.shape
    k = alloc_func((tokens, heads, q.shape[-1]), dtype=q.dtype, device=q.device)
    k[:, :, :nope_dim].copy_(k_nope)
    k[:, :, nope_dim:].copy_(att_inputs.k_rope.expand(-1, heads, -1))
    return k
