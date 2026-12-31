import pytest
import torch

from lightllm.models.deepseek_v4.triton_kernel import topk_softplus_sqrt as mod


def _router_reference(logits, factor, bias, tokens, table, image_bias, image_start, k):
    scores = torch.sqrt(logits.clamp_min(0) + torch.log(1 + torch.exp(-logits.abs())))
    scores = torch.nan_to_num(scores, nan=0)
    selection = scores + (bias if bias is not None else 0)
    if image_bias is not None:
        image = tokens >= image_start
        selection = torch.where(image[:, None], scores + image_bias, selection)
    indices = selection.argsort(dim=-1, descending=True, stable=True)[:, :k]
    if table is not None:
        hash_ids = table[tokens.clamp_max(table.shape[0] - 1)]
        indices = hash_ids if image_bias is None else torch.where(image[:, None], indices, hash_ids)
    weights = scores.gather(1, indices)
    total = weights.sum(-1, keepdim=True)
    return weights * factor / torch.where(total > 0, total, 1), indices


@pytest.mark.parametrize("k", [1, 3, 6, 8])
def test_topk_softplus_sqrt_passes_dynamic_k(monkeypatch, k):
    captured = {}

    class _FakeKernel:
        def __getitem__(self, grid):
            captured["grid"] = grid

            def _launch(*args, **kwargs):
                captured["args"] = args
                captured["kwargs"] = kwargs

            return _launch

    monkeypatch.setattr(mod, "_topk_softplus_sqrt_kernel", _FakeKernel())
    monkeypatch.setattr(mod, "get_pdl_launch_kwargs", lambda _dev: {"USE_PDL": False})

    logits = torch.zeros((16, 128), dtype=torch.float32)
    topk_weights = torch.empty((16, k), dtype=torch.float32)
    topk_indices = torch.empty((16, k), dtype=torch.int64)
    tid2eid = torch.zeros((32, k), dtype=torch.int64)
    input_ids = torch.zeros((16,), dtype=torch.int64)

    mod.topk_softplus_sqrt(
        topk_weights=topk_weights,
        topk_indices=topk_indices,
        logits=logits,
        routed_scaling_factor=1.5,
        input_ids=input_ids,
        tid2eid=tid2eid,
    )

    assert captured["kwargs"]["K"] == k
    assert captured["kwargs"]["NUM_EXPERTS"] == 128
    assert captured["kwargs"]["HAS_HASH_ROUTING"] is True
    assert captured["kwargs"]["HAS_VISION_BIAS"] is False


def test_topk_softplus_sqrt_rows_zero_skips_kernel_launch(monkeypatch):
    monkeypatch.setattr(mod, "_topk_softplus_sqrt_kernel", pytest.fail)

    logits = torch.empty((0, 128), dtype=torch.float32)
    topk_weights = torch.empty((0, 6), dtype=torch.float32)
    topk_indices = torch.empty((0, 6), dtype=torch.int64)

    mod.topk_softplus_sqrt(topk_weights, topk_indices, logits, routed_scaling_factor=1.0)


@pytest.mark.parametrize(
    "experts,k,weights_slice,indices_slice,table_fn,match",
    [
        (128, 0, None, None, None, r"1 <= K <= min\(8, experts\)"),
        (128, 9, None, None, None, r"1 <= K <= min\(8, experts\)"),
        (4, 6, None, None, None, r"1 <= K <= min\(8, experts\)"),
        (128, 3, (slice(None), slice(None, None, 2)), None, None, "must be contiguous"),
        (128, 3, None, (slice(None), slice(None, None, 2)), None, "must be contiguous"),
        (128, 3, None, None, lambda k: torch.zeros((8, k * 2), dtype=torch.int64)[:, ::2], "hash routing table"),
    ],
)
def test_topk_softplus_sqrt_rejects_invalid_k_and_non_contiguous_inputs(
    experts, k, weights_slice, indices_slice, table_fn, match
):
    logits = torch.empty((2, experts), dtype=torch.float32)
    weights = torch.empty((2, k * 2 if weights_slice else k), dtype=torch.float32)
    indices = torch.empty((2, k * 2 if indices_slice else k), dtype=torch.int64)
    if weights_slice:
        weights = weights[weights_slice]
    if indices_slice:
        indices = indices[indices_slice]
    tid2eid = table_fn(k) if table_fn is not None else None

    with pytest.raises(ValueError, match=match):
        mod.topk_softplus_sqrt(weights, indices, logits, routed_scaling_factor=2.5, tid2eid=tid2eid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("k", [1, 8])
@pytest.mark.parametrize(
    "mode,rows",
    [
        ("bias", 17),
        ("hash", 17),
        ("hash", 257),
        ("vision", 17),
        ("hash_vision", 17),
    ],
)
def test_topk_softplus_sqrt_boundary_widths_cuda(k, mode, rows):
    torch.manual_seed(29)
    experts = 128
    logits = torch.randn((rows, experts), device="cuda", dtype=torch.float32)
    bias = torch.randn((experts,), device="cuda", dtype=torch.float32) * 0.1
    image_bias = torch.randn_like(bias) * 0.1 if "vision" in mode else None
    tokens = torch.randint(0, 32, (rows,), device="cuda")
    table = torch.stack([torch.randperm(experts, device="cuda")[:k] for _ in range(32)]) if "hash" in mode else None
    if image_bias is not None:
        tokens[::2] = 100_000 + torch.arange(0, rows, 2, device="cuda")
    correction = None if table is not None else bias

    weight_buf = torch.full((2, rows, k), -1.0, device="cuda", dtype=torch.float32)
    index_buf = torch.full((2, rows, k), -1, device="cuda", dtype=torch.int64)
    weights, indices = weight_buf[0], index_buf[0]

    mod.topk_softplus_sqrt(weights, indices, logits, 2.5, correction, tokens, table, image_bias, 32)

    assert (weight_buf[1] == -1).all() and (index_buf[1] == -1).all()
    ref_weights, ref_indices = _router_reference(logits, 2.5, correction, tokens, table, image_bias, 32, k)
    torch.testing.assert_close(indices, ref_indices, rtol=0, atol=0)
    torch.testing.assert_close(weights, ref_weights, rtol=5e-6, atol=1e-6)
