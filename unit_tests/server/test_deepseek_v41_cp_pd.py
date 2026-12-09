from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightllm.common.attention_state.types import StateTransferLayout, TransferRegion
from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl.prefill_impl import (
    PDChunkedPrefillForPrefillNode,
)
from lightllm.server.router.model_infer.mode_backend.pd.resource_io import (
    _is_rank0_replicated_write_layout,
    copy_page,
)


class _DummyTokenIndex:
    def get_cpu_token_indexes(self, start, end):
        return torch.arange(start, end, dtype=torch.int32)


def _make_req(req_id: int):
    return SimpleNamespace(
        req_id=req_id,
        req_idx=req_id,
        pd_trans_device_id=-1,
        pd_task_num=0,
        token_index=_DummyTokenIndex(),
        sampling_param=SimpleNamespace(
            pd_master_node_id=0,
            pd_decode_node=SimpleNamespace(
                agent_name="decode_agent",
                agent_metadata=b"meta",
                num_pages=4,
                page_reg_desc=b"desc",
            ),
        ),
    )


@pytest.mark.parametrize(
    "dp_world_size,dp_rank_in_node,expected_devices",
    [
        # CP8 (dp=1, tp=8): round-robin across all 8 GPUs 0..7
        (8, 0, [0, 1, 2, 3, 4, 5, 6, 7, 0, 1]),
        # DP2xCP4 (dp=2, tp=8): group 0 strictly 0..3, group 1 strictly 4..7
        (4, 0, [0, 1, 2, 3, 0, 1]),
        (4, 1, [4, 5, 6, 7, 4, 5]),
        # DP4xCP2 (dp=4, tp=8): group 2 strictly 4..5, group 3 strictly 6..7
        (2, 2, [4, 5, 4, 5]),
        (2, 3, [6, 7, 6, 7]),
    ],
)
def test_pd_group_local_device_assignment(dp_world_size, dp_rank_in_node, expected_devices):
    backend = SimpleNamespace(
        args=SimpleNamespace(enable_prefill_cp=True, tp=8, dp=8 // dp_world_size),
        dp_world_size=dp_world_size,
        dp_rank_in_node=dp_rank_in_node,
        node_world_size=8,
    )
    assigned = []
    for i in range(len(expected_devices)):
        req = _make_req(i)
        task = PDChunkedPrefillForPrefillNode._create_pd_trans_task(backend, req, 0, 64, page_kind="kv")
        assigned.append(task.src_device_id)
        assert req.pd_trans_device_id == task.src_device_id
        # Second task for same request stays pinned to the exact same worker device.
        task2 = PDChunkedPrefillForPrefillNode._create_pd_trans_task(backend, req, 64, 128, page_kind="kv")
        assert task2.src_device_id == task.src_device_id
    assert assigned == expected_devices


class _FakePDOperator:
    def __init__(self, rank_id: int, page_bytes: int, kv_payload: torch.Tensor, write_enabled: bool):
        self.rank_id = rank_id
        self.page_bytes = page_bytes
        self.kv_payload = kv_payload
        self.write_enabled = write_enabled
        self.write_calls = []

    def get_page_bytes(self):
        return self.page_bytes

    def get_pd_full_att_page_layouts(self):
        return {
            "compressed_c2": StateTransferLayout(
                state_name="compressed_c2",
                tokens_per_page=8,
                byte_start=0,
                byte_end=self.page_bytes,
                regions=(
                    TransferRegion(
                        field="kv",
                        byte_start=0,
                        byte_end=self.page_bytes,
                        dtype=torch.uint8,
                        axes=("byte",),
                        shape=(self.page_bytes,),
                        axis_mappings=(),
                        write_enabled=self.write_enabled,
                    ),
                ),
            )
        }

    def get_pd_bounded_att_page_layouts(self):
        return {
            "swa": StateTransferLayout(
                state_name="swa",
                tokens_per_page=None,
                byte_start=0,
                byte_end=self.page_bytes,
                regions=(
                    TransferRegion(
                        field="ring",
                        byte_start=0,
                        byte_end=self.page_bytes,
                        dtype=torch.uint8,
                        axes=("byte",),
                        shape=(self.page_bytes,),
                        axis_mappings=(),
                        write_enabled=self.write_enabled,
                    ),
                ),
            )
        }

    def write_page(self, pd_page_buffers, pd_page_index, kind, layouts, **kwargs):
        self.write_calls.append((kind, layouts))
        for layout in layouts.values():
            for region in layout.regions:
                if region.write_enabled:
                    pd_page_buffers[pd_page_index, region.byte_start : region.byte_end].copy_(self.kv_payload)


class _FakeAttManager:
    def __init__(self, pd_op):
        self._pd_op = pd_op

    def get_pd_operator(self):
        return self._pd_op


@pytest.mark.parametrize("tp_world_size", [2, 4, 8])
@pytest.mark.parametrize("task_kind", ["kv", "att_state"])
def test_resource_io_local_replica_pack_byte_exact_and_local_only(tp_world_size, task_kind):
    page_bytes = 64
    payload = torch.arange(page_bytes, dtype=torch.uint8)
    managers = [
        _FakeAttManager(_FakePDOperator(r, page_bytes, payload.clone(), write_enabled=(r == 0)))
        for r in range(tp_world_size)
    ]

    # Reference pack from rank 0 (default behavior, prefer_local_replica_rank=None)
    ref_buf = torch.zeros((1, page_bytes), dtype=torch.uint8)
    copy_page(
        node_att_managers=managers,
        pd_page_buffers=ref_buf,
        pd_page_index=0,
        dp_rank_in_node=0,
        tp_world_size=tp_world_size,
        token_indices=torch.tensor([0, 1], dtype=torch.long) if task_kind == "kv" else None,
        write_to_pd_page=True,
        task_kind=task_kind,
        req_idx=0 if task_kind == "att_state" else None,
        state_token_len=16 if task_kind == "att_state" else None,
    )
    assert torch.equal(ref_buf[0], payload)

    # Every CP replica rank r packs ONLY from its own local manager with byte-exact parity!
    for r in range(tp_world_size):
        for m in managers:
            m.get_pd_operator().write_calls.clear()
        got_buf = torch.zeros((1, page_bytes), dtype=torch.uint8)
        copy_page(
            node_att_managers=managers,
            pd_page_buffers=got_buf,
            pd_page_index=0,
            dp_rank_in_node=0,
            tp_world_size=tp_world_size,
            token_indices=torch.tensor([0, 1], dtype=torch.long) if task_kind == "kv" else None,
            write_to_pd_page=True,
            task_kind=task_kind,
            req_idx=0 if task_kind == "att_state" else None,
            state_token_len=16 if task_kind == "att_state" else None,
            prefer_local_replica_rank=r,
        )
        assert torch.equal(got_buf, ref_buf)
        for peer_idx, m in enumerate(managers):
            expected_calls = 1 if peer_idx == r else 0
            assert len(m.get_pd_operator().write_calls) == expected_calls


def test_resource_io_sharded_tp_layout_falls_back_safely():
    page_bytes = 64
    p0 = torch.full((32,), 11, dtype=torch.uint8)
    p1 = torch.full((32,), 22, dtype=torch.uint8)

    class _ShardedOp(_FakePDOperator):
        def __init__(self, r, start, end, data):
            super().__init__(r, page_bytes, data, write_enabled=True)
            self._start, self._end = start, end

        def get_pd_full_att_page_layouts(self):
            return {
                "gqa": StateTransferLayout(
                    state_name="gqa",
                    tokens_per_page=8,
                    byte_start=0,
                    byte_end=page_bytes,
                    regions=(
                        TransferRegion(
                            field=f"shard_{self.rank_id}",
                            byte_start=self._start,
                            byte_end=self._end,
                            dtype=torch.uint8,
                            axes=("byte",),
                            shape=(self._end - self._start,),
                            axis_mappings=(),
                            write_enabled=True,
                        ),
                    ),
                )
            }

    m0 = _FakeAttManager(_ShardedOp(0, 0, 32, p0))
    m1 = _FakeAttManager(_ShardedOp(1, 32, 64, p1))
    assert not _is_rank0_replicated_write_layout(
        [m0.get_pd_operator().get_pd_full_att_page_layouts(), m1.get_pd_operator().get_pd_full_att_page_layouts()]
    )

    buf = torch.zeros((1, page_bytes), dtype=torch.uint8)
    copy_page(
        node_att_managers=[m0, m1],
        pd_page_buffers=buf,
        pd_page_index=0,
        dp_rank_in_node=0,
        tp_world_size=2,
        token_indices=torch.tensor([0], dtype=torch.long),
        write_to_pd_page=True,
        task_kind="kv",
        prefer_local_replica_rank=1,
    )
    # Both sharded ranks must still write their halves!
    assert len(m0.get_pd_operator().write_calls) == 1
    assert len(m1.get_pd_operator().write_calls) == 1
    assert torch.equal(buf[0, :32], p0)
    assert torch.equal(buf[0, 32:], p1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real V4.1 AttentionState PD round-trip")
def test_real_cuda_v41_attention_state_cp4_to_dp8_pd_roundtrip(monkeypatch):
    """Real CUDA CompressedAtt (C2+C1) + SWA + WindowCompressor CP4 replica pack -> DP8 Decode read."""
    from lightllm.common.attention_state.bounded_att import (
        FP8E8M0SlidingWindowConfig,
        FP8E8M0SlidingWindowState,
        WindowCompressorState,
        WindowCompressorStateConfig,
    )
    from lightllm.common.attention_state.full_att.compressed_att.compressed_att_state import (
        CompressedAttentionConfig,
        CompressedAttentionState,
    )
    from lightllm.common.attention_state.manager import AttentionStateManager
    from lightllm.common.attention_state import pd_operator as pd_op_mod

    import json
    page_size = 64
    pd_page_tokens = 128
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps({"pd_kv_page_size": pd_page_tokens}))
    monkeypatch.setattr(pd_op_mod, "get_env_start_args", lambda: SimpleNamespace(pd_kv_page_size=pd_page_tokens))

    def _build_manager(tp_rank: int, tp_world_size: int) -> AttentionStateManager:
        c2 = CompressedAttentionState(
            CompressedAttentionConfig(
                logical_layer_groups=((2, 8, 14),),
                compress_ratio=2,
                kv_dim=512,
                rope_dim=64,
                block_token_size=page_size,
                indexer_dim=128,
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
            ),
            page_size=page_size,
            device="cuda",
        )
        c1 = CompressedAttentionState(
            CompressedAttentionConfig(
                logical_layer_groups=((20,),),
                compress_ratio=1,
                kv_dim=512,
                rope_dim=64,
                block_token_size=page_size,
                indexer_dim=128,
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
            ),
            page_size=page_size,
            device="cuda",
        )
        swa = FP8E8M0SlidingWindowState(
            FP8E8M0SlidingWindowConfig(
                logical_layer_ids=(0, 1, 2),
                window_size=128,
                kv_dim=512,
                rope_dim=64,
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
            ),
            request_capacity=4,
            mtp_step=0,
            device="cuda",
        )
        comp = WindowCompressorState(
            WindowCompressorStateConfig(
                logical_layer_ids=(2, 8, 14),
                window_size=2,
                compress_stride=2,
                candidate_dim=1024,
                target="kv",
                tp_rank=tp_rank,
                tp_world_size=tp_world_size,
            ),
            request_capacity=4,
            mtp_step=0,
            device="cuda",
        )
        c2.allocate_storage(token_capacity=256)
        c1.allocate_storage(token_capacity=256)
        mgr = AttentionStateManager(request_capacity=4)
        mgr.register_state("main", c2)
        mgr.register_state("main", c1)
        mgr.register_state("main", swa)
        mgr.register_state("main", comp)
        mgr.finish_state_registration()
        return mgr

    torch.manual_seed(1234)
    cp_size = 4
    prefill_mgrs = [_build_manager(r, cp_size) for r in range(cp_size)]
    decode_mgr = _build_manager(0, 1)

    # Populate replica 0 with deterministic non-zero bytes and mirror identically across all 4 CP replicas
    for s0, *peers in zip(
        prefill_mgrs[0].get_full_attention_states(),
        *[m.get_full_attention_states() for m in prefill_mgrs[1:]],
    ):
        s0.storage.copy_(torch.randint(0, 255, s0.storage.shape, dtype=torch.uint8, device="cuda"))
        for sp in peers:
            sp.storage.copy_(s0.storage)
    for b0, *peers in zip(
        prefill_mgrs[0].get_bounded_attention_states(),
        *[m.get_bounded_attention_states() for m in prefill_mgrs[1:]],
    ):
        for attr in ("swa_buffer", "buffer"):
            t = getattr(b0, attr, None)
            if t is not None:
                if t.dtype == torch.uint8:
                    t.copy_(torch.randint(0, 255, t.shape, dtype=torch.uint8, device="cuda"))
                else:
                    t.copy_(torch.randn(t.shape, dtype=t.dtype, device="cuda"))
                for bp in peers:
                    getattr(bp, attr).copy_(t)

    page_bytes = prefill_mgrs[0].get_pd_operator().get_page_bytes()
    assert page_bytes == decode_mgr.get_pd_operator().get_page_bytes()

    token_indices = torch.arange(0, pd_page_tokens, dtype=torch.long, device="cuda")
    ref_kv_buf = torch.zeros((1, page_bytes), dtype=torch.uint8, device="cuda")
    copy_page(
        node_att_managers=prefill_mgrs,
        pd_page_buffers=ref_kv_buf,
        pd_page_index=0,
        dp_rank_in_node=0,
        tp_world_size=cp_size,
        token_indices=token_indices,
        write_to_pd_page=True,
        task_kind="kv",
    )
    ref_att_buf = torch.zeros((1, page_bytes), dtype=torch.uint8, device="cuda")
    copy_page(
        node_att_managers=prefill_mgrs,
        pd_page_buffers=ref_att_buf,
        pd_page_index=0,
        dp_rank_in_node=0,
        tp_world_size=cp_size,
        token_indices=None,
        write_to_pd_page=True,
        task_kind="att_state",
        req_idx=1,
        state_token_len=77,
    )

    # Every CP replica r=0..3 produces byte-identical pages AND DP8 Decode restores bit-exact state!
    for r in range(cp_size):
        got_kv_buf = torch.zeros((1, page_bytes), dtype=torch.uint8, device="cuda")
        copy_page(
            node_att_managers=prefill_mgrs,
            pd_page_buffers=got_kv_buf,
            pd_page_index=0,
            dp_rank_in_node=0,
            tp_world_size=cp_size,
            token_indices=token_indices,
            write_to_pd_page=True,
            task_kind="kv",
            prefer_local_replica_rank=r,
        )
        assert torch.equal(got_kv_buf, ref_kv_buf), f"KV PD page mismatch on CP replica {r}"

        got_att_buf = torch.zeros((1, page_bytes), dtype=torch.uint8, device="cuda")
        copy_page(
            node_att_managers=prefill_mgrs,
            pd_page_buffers=got_att_buf,
            pd_page_index=0,
            dp_rank_in_node=0,
            tp_world_size=cp_size,
            token_indices=None,
            write_to_pd_page=True,
            task_kind="att_state",
            req_idx=1,
            state_token_len=77,
            prefer_local_replica_rank=r,
        )
        assert torch.equal(got_att_buf, ref_att_buf), f"att_state PD page mismatch on CP replica {r}"

        # Poison decode_mgr destination buffers before each replica restore so test cannot pass on a no-op!
        for d_full in decode_mgr.get_full_attention_states():
            d_full.storage.fill_(0x5A)
        for d_b in decode_mgr.get_bounded_attention_states():
            if getattr(d_b, "swa_buffer", None) is not None:
                d_b.swa_buffer.fill_(0xA5)
            if getattr(d_b, "buffer", None) is not None:
                d_b.buffer.fill_(-123.5)

        # Unpack into DP8 Decode (tp_world_size=1) at dst req_idx=2
        copy_page(
            node_att_managers=[decode_mgr],
            pd_page_buffers=got_kv_buf,
            pd_page_index=0,
            dp_rank_in_node=0,
            tp_world_size=1,
            token_indices=token_indices,
            write_to_pd_page=False,
            task_kind="kv",
        )
        copy_page(
            node_att_managers=[decode_mgr],
            pd_page_buffers=got_att_buf,
            pd_page_index=0,
            dp_rank_in_node=0,
            tp_world_size=1,
            token_indices=None,
            write_to_pd_page=False,
            task_kind="att_state",
            req_idx=2,
            state_token_len=77,
        )
        # Verify restored full KV pages AND bounded SWA + WindowCompressor state match prefill replica 0!
        for p_full, d_full in zip(
            prefill_mgrs[0].get_full_attention_states(), decode_mgr.get_full_attention_states()
        ):
            assert torch.equal(d_full.storage[:, :pd_page_tokens], p_full.storage[:, :pd_page_tokens])

        from unit_tests.common.att_resources.test_dsv4_state import gather_swa_reference

        p_bounded = prefill_mgrs[0].get_bounded_attention_states()
        d_bounded = decode_mgr.get_bounded_attention_states()
        p_swa = next(s for s in p_bounded if isinstance(s, FP8E8M0SlidingWindowState))
        d_swa = next(s for s in d_bounded if isinstance(s, FP8E8M0SlidingWindowState))
        p_comp = next(s for s in p_bounded if isinstance(s, WindowCompressorState))
        d_comp = next(s for s in d_bounded if isinstance(s, WindowCompressorState))
        assert torch.equal(gather_swa_reference(d_swa, req_idx=2, length=77), gather_swa_reference(p_swa, req_idx=1, length=77))
        # Length 77 is odd (77 % 2 == 1): full circular window (both slots) transferred into compressor buffer[:, req_idx]
        assert torch.equal(d_comp.buffer[:, 2], p_comp.buffer[:, 1])


def test_resource_io_rejects_mismatched_peer_wire_offsets():
    r0 = {
        "state": StateTransferLayout(
            state_name="state",
            tokens_per_page=8,
            byte_start=0,
            byte_end=64,
            regions=(
                TransferRegion("a", 0, 32, torch.uint8, ("b",), (32,), (), write_enabled=True),
                TransferRegion("b", 32, 64, torch.uint8, ("b",), (32,), (), write_enabled=True),
            ),
        )
    }
    swapped_peer = {
        "state": StateTransferLayout(
            state_name="state",
            tokens_per_page=8,
            byte_start=0,
            byte_end=64,
            regions=(
                TransferRegion("a", 32, 64, torch.uint8, ("b",), (32,), (), write_enabled=False),
                TransferRegion("b", 0, 32, torch.uint8, ("b",), (32,), (), write_enabled=False),
            ),
        )
    }
    assert not _is_rank0_replicated_write_layout([r0, swapped_peer])


def test_prefill_trans_local_replica_rank_gated_on_cp_enabled():
    """P1 regression: CP-OFF TP8 must return None (preserve legacy rank-0 transfer; no stale peer KV)."""
    from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl.prefill_trans_process import (
        _PrefillTransModule,
    )

    proc = _PrefillTransModule.__new__(_PrefillTransModule)
    proc.dp_world_size = 8
    proc.device_id = 5

    # CP OFF (legacy TP8): must always return None
    proc.args = SimpleNamespace(enable_prefill_cp=False, run_mode="prefill")
    assert proc._get_local_replica_rank(0) is None

    # CP ON (CP8): returns local replica rank within owning group
    proc.args = SimpleNamespace(enable_prefill_cp=True, run_mode="prefill")
    assert proc._get_local_replica_rank(0) == 5

    # DP2xCP4: group 0 -> devices 0..3, group 1 -> devices 4..7
    proc.dp_world_size = 4
    proc.device_id = 6
    assert proc._get_local_replica_rank(1) == 2
    assert proc._get_local_replica_rank(0) is None

    # CP ON but non-prefill run_mode: disabled
    proc.args = SimpleNamespace(enable_prefill_cp=True, run_mode="decode")
    assert proc._get_local_replica_rank(1) is None
