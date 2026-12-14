from types import SimpleNamespace

import pytest
import torch

mla = pytest.importorskip("flash_mla")
from lightllm.common.basemodel.attention.nsa.compact_prefill import unpack_pages
from lightllm.common.basemodel.attention.nsa.dsv4_fp8_flashmla_sparse import _PrefillAttState

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="SM90"
)


def pool(page, pages):
    raw = torch.zeros((pages, ((584 * page + 575) // 576) * 576 + 576), dtype=torch.uint8, device="cuda")
    data = raw[:, : page * 576].view(pages, page, 576)
    fp8 = torch.randn(pages, page, 448, device="cuda").to(torch.float8_e4m3fn)
    tail = torch.randn(pages, page, 64, device="cuda", dtype=torch.bfloat16)
    data[..., :448] = fp8.view(torch.uint8)
    data[..., 448:] = tail.view(torch.uint8)
    scales = torch.randint(123, 129, (pages, page, 7), device="cuda", dtype=torch.uint8)
    raw[:, page * 576 : page * 584].view(pages, page, 8)[..., :7] = scales
    values = fp8.float() * torch.exp2(scales.float() - 127).repeat_interleave(64, -1)
    return raw[:, : page * 584].view(pages, page, 1, 584), torch.cat([values.bfloat16(), tail], -1).reshape(-1, 1, 512)


@pytest.mark.parametrize("page", [64, 128])
def test_unpack(page):
    cache, expected = pool(page, 6)
    pages = torch.tensor([5, 1, 3], device="cuda")
    out = torch.empty_like(expected[: page * 3])
    unpack_pages(cache, pages, out)
    assert torch.equal(out, expected.view(6, page, 1, 512)[pages].flatten(0, 1))


def test_shared_compressed_kv_and_fresh_swa():
    torch.manual_seed(927)
    config = SimpleNamespace(logical_layer_groups=((2, 3, 4),), get_attention_view=lambda x: x)
    backend = SimpleNamespace(swa_config=config, compressed_configs={2: config}, tp_q_head_num=64)
    state = _PrefillAttState(backend=backend)
    q = torch.randn(32, 64, 512, device="cuda", dtype=torch.bfloat16)
    extra, decoded = pool(64, 24)
    ix = torch.randint(0, 512, (32, 1, 512), device="cuda", dtype=torch.int32) + 512
    ix[::3, :, 0] = -1
    si = torch.randint(0, 256, (32, 1, 128), device="cuda", dtype=torch.int32)
    lengths = torch.arange(32, device="cuda", dtype=torch.int32)
    meta = dict(
        extra_indices=ix,
        swa_indices=si,
        swa_lengths=lengths * 4 + 1,
        extra_lengths=lengths * 16,
        attn_sink=torch.randn(64, device="cuda"),
        softmax_scale=512**-0.5,
    )
    for layer in (2, 3, 4):
        swa, local = pool(128, 2)
        meta["cp_sparse_layer"] = layer
        out = torch.empty_like(q)
        result = state.prefill_att(q, (swa, extra), None, SimpleNamespace(nsa_prefill_dict=meta), out=out)
        assert result.data_ptr() == out.data_ptr()
        if layer == 2:
            plan = state._compact
            assert plan is not None
        elif layer == 3:
            assert plan is state._compact
        else:
            assert state._compact is None
        slots = torch.where(
            (torch.arange(512, device="cuda") < meta["extra_lengths"][:, None, None]) & (ix >= 0), ix + 256, -1
        )
        windows = torch.where(torch.arange(128, device="cuda") < meta["swa_lengths"][:, None, None], si, -1)
        expected = mla.flash_mla_sparse_fwd(
            q, torch.cat((local, decoded)), torch.cat((windows, slots), -1), 512**-0.5, attn_sink=meta["attn_sink"]
        )[0]
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        packed = mla.flash_mla_with_kvcache(
            q=q.unsqueeze(1),
            k_cache=swa,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=mla.get_mla_metadata()[0],
            num_splits=None,
            softmax_scale=512**-0.5,
            causal=False,
            is_fp8_kvcache=True,
            indices=si,
            attn_sink=meta["attn_sink"],
            topk_length=meta["swa_lengths"],
            extra_k_cache=extra,
            extra_indices_in_kvcache=ix,
            extra_topk_length=meta["extra_lengths"],
        )[0][:, 0]
        assert (packed.float() - result.float()).norm() / packed.float().norm() < 0.005


@pytest.mark.parametrize(
    "enabled,rows,cp,prefill,active",
    [
        (False, 4096, True, True, False),
        (True, 4095, True, True, False),
        (True, 4096, False, True, False),
        (True, 4096, True, False, False),
        (True, 4096, True, True, True),
    ],
)
def test_cp_gate(monkeypatch, enabled, rows, cp, prefill, active):
    from lightllm.models.deepseek_v41.layer_infer.indexer import DeepseekV41IndexInfer

    monkeypatch.setenv("LIGHTLLM_CP_SPARSE_PREFILL", "1" if enabled else "0")
    layer = SimpleNamespace(is_index_source=False, compress_ratio=2, layer_idx_=3)
    state = SimpleNamespace(
        v41_sparse_selection=(None, None),
        dsv4_swa_indices=torch.empty(1, 128),
        dsv4_swa_lengths=None,
        cp_plan=object() if cp else None,
        is_prefill=prefill,
    )
    meta = DeepseekV41IndexInfer.build_metadata(layer, torch.empty(rows, 1), None, state, None)
    assert ("cp_sparse_layer" in meta) == active
