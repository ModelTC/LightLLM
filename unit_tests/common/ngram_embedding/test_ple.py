import pytest
import torch
import torch.nn.functional as F

from lightllm.models.qwen4_moe.engram_hasher import Qwen4EngramHasher
from unit_tests.models.qwen4_moe.helpers import (
    checkpoint,
    load_checkpoint,
    make_model,
    qwen4_config,
    qwen4_weight_environment,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_hash_lookup_gating_and_dilated_convolution(config, weight_environment):
    torch.manual_seed(137)
    model = make_model(config, weight_environment)
    weight, infer = model.trans_layers_weight[0], model.layers_infer[0]
    load_checkpoint(weight, checkpoint(config, 0))
    eos = config["eos_token_id"]
    image_token_id = 61
    tokens = [11, eos, 130, 17, 19, 23, 29]
    prefixes = ([5, 131], [31, eos])
    request_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1], dtype=torch.int32, device="cuda")
    visible_lengths = torch.tensor([3, 4, 5, 6, 3, 4, 5], dtype=torch.int32, device="cuda")
    request_to_kv_slots = torch.randperm(16, device="cuda", dtype=torch.int32).view(2, 8)
    kv_slots = request_to_kv_slots[request_ids, visible_lengths - 1]
    b1_cu_q_seq_len = torch.tensor([0, 4, 7], dtype=torch.int32, device="cuda")
    residual = torch.randn(7, 64, dtype=torch.bfloat16, device="cuda")
    conv_input_history = torch.randn(2, 9, 64, dtype=residual.dtype, device="cuda")
    token_mask = torch.ones(7, dtype=torch.bool, device="cuda")

    weight.ngram_multipliers.weight[0] = (1 << 62) + 1
    multipliers = weight.ngram_multipliers.weight.cpu()
    sizes, offsets = weight.ngram_vocab_sizes.weight.cpu(), weight.ngram_offsets.weight.cpu()
    expected_rows = []
    for request, (start, end) in enumerate(((0, 4), (4, 7))):
        sequence = prefixes[request] + tokens[start:end]
        sequence = [image_token_id if token >= config["vocab_size"] else token for token in sequence]
        for i in range(2, len(sequence)):
            current, recent, older = sequence[i], sequence[i - 1], sequence[i - 2]
            if recent == eos:
                older = eos
            parts = torch.tensor([current, recent, older], dtype=torch.int64) * multipliers
            bigram = parts[0] ^ parts[1]
            trigram = bigram ^ parts[2]
            expected_rows.append(torch.stack((bigram, bigram, trigram, trigram)) % sizes + offsets)
    expected_rows = torch.stack(expected_rows).cuda()
    hasher = Qwen4EngramHasher(dict(config, image_token_id=image_token_id), [weight], request_to_kv_slots.numel())
    history_rows = [(req, pos, token) for req, prefix in enumerate(prefixes) for pos, token in enumerate(prefix)]
    hasher.restore_token_history(history_rows, request_to_kv_slots)
    rows = hasher.compute_embedding_row_ids(
        torch.tensor(tokens, device="cuda"), kv_slots, visible_lengths, request_ids, request_to_kv_slots
    )[0]
    torch.testing.assert_close(rows, expected_rows, atol=0, rtol=0)
    embeddings = weight.ngram_embedding.lookup(rows, tp_group=None)
    expected_embeddings = weight.ngram_embedding.weight[expected_rows].flatten(1)
    torch.testing.assert_close(embeddings, expected_embeddings, atol=0, rtol=0)

    def normalize(tensor, norm):
        streams = tensor.float().view(-1, 2, 32)
        streams = streams * torch.rsqrt(streams.square().mean(-1, keepdim=True) + config["rms_norm_eps"])
        return (streams.flatten(1) * (1 + norm.weight.float())).to(tensor.dtype)

    key = normalize(F.linear(embeddings, weight.ple_key_proj.mm_param.weight), weight.ple_key_norm)
    query = normalize(residual, weight.ple_query_norm)
    value = F.linear(embeddings, weight.ple_value_proj.mm_param.weight)
    similarity = (key * query).view(-1, 2, 32).sum(-1) / 32 ** 0.5
    gates = (similarity.sign() * similarity.abs().clamp_min(1e-6).sqrt()).sigmoid()
    gated = (gates[:, :, None] * value[:, None]).flatten(1)
    expected_inputs = normalize(gated, weight.ple_conv_norm)
    convolved = []
    for prefix, segment in zip(conv_input_history, expected_inputs.split((4, 3))):
        values = torch.cat((prefix, segment), dim=0).T[None]
        conv = F.conv1d(values, weight.ple_conv.weight, dilation=3, groups=64)
        convolved.append(F.silu(conv[0].T))
    result, conv_inputs = infer._ple_forward(
        residual=residual,
        embeddings=embeddings,
        request_conv_history=conv_input_history,
        mtp_state_index=None,
        b1_cu_q_seq_len=b1_cu_q_seq_len,
        active_req_idx=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        active_kv_seq_len=torch.tensor([9, 9], dtype=torch.int32, device="cuda"),
        token_mask=token_mask,
        reset_empty_prefix=False,
        layer_weight=weight,
    )
    torch.testing.assert_close(conv_inputs, expected_inputs, atol=0.016, rtol=0.016)
    torch.testing.assert_close(result, gated + torch.cat(convolved), atol=0.016, rtol=0.016)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_ple_gate_masks_padding_and_preserves_signed_near_zero_similarity(dtype):
    from lightllm.models.qwen4_moe.triton_kernel.ple import ple_gate

    key = torch.zeros(4, 64, dtype=dtype, device="cuda")
    key[:, 0] = torch.tensor([0, -1e-3, 1e-3, 30], dtype=dtype, device="cuda")
    query = torch.ones_like(key)
    value = torch.randn(4, 32, dtype=dtype, device="cuda")
    mask = torch.tensor([True, True, True, False], device="cuda")
    result = ple_gate(key, query, value, 2, mask)
    score = (key * query).view(4, 2, 32).sum(-1).to(torch.float32) / 32 ** 0.5
    gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid().to(dtype)
    expected = (gate[:, :, None] * value[:, None]).flatten(1)
    expected[~mask] = 0
    torch.testing.assert_close(result, expected, atol=torch.finfo(dtype).eps, rtol=torch.finfo(dtype).eps)
