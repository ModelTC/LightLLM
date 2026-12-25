import pytest
import torch

from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.kda import fused_kda_gate_chunk_cumsum
from lightllm.common.attention.backend.kernels.kda.kda_state_io import gather_kda_state, scatter_kda_state
from lightllm.common.basemodel.triton_kernel.gen_mtp_prefill_params import gen_mtp_new_input_ids
from lightllm.common.basemodel.triton_kernel.gen_nsa_ks_ke import gen_nsa_ks_ke, gen_same_req_mark
from lightllm.common.basemodel.triton_kernel.redundancy_topk_ids_repair import (
    expert_id_counter,
    redundancy_topk_ids_repair,
)
from lightllm.models.deepseek3_2.triton_kernel.fp8_mqa_logits import fp8_paged_mqa_logits
from lightllm.models.deepseek_v4.triton_kernel.rotary_emb import inverse_rotary_emb
from lightllm.models.vit.triton_kernel.gelu_vit import gelu_fwd
from lightllm.server.embed_cache.copy_to_cache import offload_embed_tensor_to_cache

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _empty_first_dim(tensor: torch.Tensor) -> torch.Tensor:
    shape = (0,) + tuple(tensor.shape[1:])
    return torch.empty(shape, dtype=tensor.dtype, device=tensor.device)


def _run_per_tensor_empty_variants(fn, args):
    fn(*[a.clone() if isinstance(a, torch.Tensor) else a for a in args])
    torch.cuda.synchronize()
    for idx, arg in enumerate(args):
        if not isinstance(arg, torch.Tensor):
            continue
        variant = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
        variant[idx] = _empty_first_dim(arg)
        fn(*variant)
        torch.cuda.synchronize()


def test_fp8_paged_mqa_logits_empty_tensors():
    seq_len, num_heads, head_dim, seq_len_kv = 4, 8, 128, 16
    q = torch.randn((seq_len, num_heads, head_dim), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    kv = torch.randn((32, head_dim), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    kv_scale = torch.ones((32,), dtype=torch.float32, device="cuda")
    weights = torch.ones((seq_len, num_heads), dtype=torch.float32, device="cuda")
    mem_index = torch.arange(seq_len_kv, dtype=torch.int32, device="cuda")
    ks = torch.zeros((seq_len,), dtype=torch.int32, device="cuda")
    ke = torch.full((seq_len,), seq_len_kv, dtype=torch.int32, device="cuda")
    out = torch.empty((seq_len, seq_len_kv), dtype=torch.float32, device="cuda")
    _run_per_tensor_empty_variants(
        fp8_paged_mqa_logits,
        [q, kv, kv_scale, weights, mem_index, ks, ke, out],
    )


def test_fused_kda_gate_chunk_cumsum_empty_tensors():
    raw_g = torch.randn((8, 4, 32), dtype=torch.bfloat16, device="cuda")
    a_log = torch.zeros((4,), dtype=torch.float32, device="cuda")
    cu_seqlens = torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")
    g_bias = torch.zeros((4, 32), dtype=torch.float32, device="cuda")
    _run_per_tensor_empty_variants(
        lambda g, a, cu, b: fused_kda_gate_chunk_cumsum(g, a, cu, g_bias=b),
        [raw_g, a_log, cu_seqlens, g_bias],
    )


def test_gen_mtp_new_input_ids_and_gen_nsa_ks_ke_empty_tensors():
    input_ids = torch.arange(6, dtype=torch.int64, device="cuda")
    b_next = torch.tensor([10, 20], dtype=torch.int64, device="cuda")
    b_seq_len = torch.tensor([3, 3], dtype=torch.int32, device="cuda")
    b_ready = torch.zeros((2,), dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(
        gen_mtp_new_input_ids,
        [input_ids, b_next, b_seq_len, b_ready],
    )

    b_q_seq_len = torch.tensor([2, 2], dtype=torch.int32, device="cuda")
    b_req_idx = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    req_to_token = torch.zeros((4, 16), dtype=torch.int32, device="cuda")
    ragged_mem = torch.zeros((16,), dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(gen_same_req_mark, [b_req_idx])
    _run_per_tensor_empty_variants(
        gen_nsa_ks_ke,
        [b_seq_len, b_q_seq_len, b_req_idx, req_to_token, 4, ragged_mem],
    )


def test_offload_embed_tensor_to_cache_and_vit_gelu_empty_tensors():
    embed = torch.randn((4, 2, 64), dtype=torch.float16, device="cuda")
    cache = torch.zeros((8, 4, 64), dtype=torch.float16, device="cuda")
    _run_per_tensor_empty_variants(offload_embed_tensor_to_cache, [embed, cache, 0])

    x_empty = torch.empty((0, 64), dtype=torch.float16, device="cuda")
    out_empty = gelu_fwd(x_empty)
    assert out_empty.shape == (0, 64)


def test_kda_state_io_inverse_rotary_and_expert_counter_empty_tensors():
    states = torch.randn((4, 2, 128, 128), dtype=torch.bfloat16, device="cuda")
    indices = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(gather_kda_state, [states, indices])

    packed = torch.randn((2, 2, 128, 128), dtype=torch.bfloat16, device="cuda")
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(scatter_kda_state, [packed, states, indices, cu_seqlens])

    x = torch.randn((4, 8, 64), dtype=torch.bfloat16, device="cuda")
    cos = torch.ones((16, 32), dtype=torch.float32, device="cuda")
    sin = torch.zeros((16, 32), dtype=torch.float32, device="cuda")
    pos = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda")
    _run_per_tensor_empty_variants(inverse_rotary_emb, [x, cos, sin, pos])

    topk_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device="cuda")
    counter = torch.zeros((8,), dtype=torch.int32, device="cuda")
    redundancy_ids = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    _run_per_tensor_empty_variants(expert_id_counter, [topk_ids, counter])
    _run_per_tensor_empty_variants(
        lambda t, r, c: redundancy_topk_ids_repair(t, r, 4, 0, expert_counter=c, enable_counter=True),
        [topk_ids, redundancy_ids, counter],
    )
