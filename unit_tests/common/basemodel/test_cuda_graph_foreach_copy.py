from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel.infer_struct import InferStateInfo


class _SlottedMetadata:
    __slots__ = ("slot_tensor",)

    def __init__(self, slot_tensor: torch.Tensor) -> None:
        self.slot_tensor = slot_tensor


def _reference_copy_for_cuda_graph(dst: InferStateInfo, src: InferStateInfo) -> None:
    for attr_name, attr_value in vars(src).items():
        if isinstance(attr_value, torch.Tensor):
            attr_ = getattr(dst, attr_name, None)
            if isinstance(attr_, torch.Tensor) and attr_.data_ptr() != attr_value.data_ptr():
                attr_.copy_(attr_value, non_blocking=True)
        elif attr_name == "att_metadata":
            old_metadata = getattr(dst, "att_metadata", None)
            if not isinstance(old_metadata, dict) or not isinstance(attr_value, dict):
                continue
            for key, new_state in attr_value.items():
                old_state = old_metadata.get(key)
                if old_state is None or new_state is None or old_state is new_state:
                    continue
                new_fields = getattr(new_state, "__dict__", None)
                if not isinstance(new_fields, dict):
                    continue
                for name, value in new_fields.items():
                    if not isinstance(value, torch.Tensor):
                        continue
                    kept = getattr(old_state, name, None)
                    if isinstance(kept, torch.Tensor) and kept.data_ptr() != value.data_ptr():
                        kept.copy_(value, non_blocking=True)


def _assert_states_bit_exact(actual: InferStateInfo, expected: InferStateInfo) -> None:
    def assert_tensor_bytes_equal(act: torch.Tensor, exp: torch.Tensor, label: str) -> None:
        assert act.shape == exp.shape and act.dtype == exp.dtype, f"shape/dtype mismatch on {label}"
        assert torch.equal(
            act.contiguous().reshape(-1).view(torch.uint8),
            exp.contiguous().reshape(-1).view(torch.uint8),
        ), f"byte mismatch on {label}"

    for name, exp_val in vars(expected).items():
        act_val = vars(actual)[name]
        if isinstance(exp_val, torch.Tensor):
            assert isinstance(act_val, torch.Tensor)
            assert_tensor_bytes_equal(act=act_val, exp=exp_val, label=f"state field {name}")
        elif name == "att_metadata":
            for key, exp_meta in exp_val.items():
                if exp_meta is None or not hasattr(exp_meta, "__dict__"):
                    continue
                act_meta = act_val[key]
                for field_name, exp_tensor in vars(exp_meta).items():
                    if isinstance(exp_tensor, torch.Tensor):
                        assert_tensor_bytes_equal(
                            act=getattr(act_meta, field_name),
                            exp=exp_tensor,
                            label=f"att_metadata[{key!r}].{field_name}",
                        )


def test_batch_copy_tensors_empty_and_single_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    foreach_calls = []
    orig_foreach = torch._foreach_copy_

    def spy_foreach(dsts, srcs, non_blocking=False):
        foreach_calls.append((list(dsts), list(srcs), non_blocking))
        return orig_foreach(dsts, srcs, non_blocking=non_blocking)

    monkeypatch.setattr(torch, "_foreach_copy_", spy_foreach)

    InferStateInfo._batch_copy_tensors(pairs=[])
    assert foreach_calls == []

    dst = torch.zeros((4,), dtype=torch.int32)
    src = torch.arange(4, dtype=torch.int32)
    InferStateInfo._batch_copy_tensors(pairs=[(dst, src)])
    assert torch.equal(dst, src)
    assert foreach_calls == []


def test_copy_for_cuda_graph_cpu_bit_exact_and_null_boundaries() -> None:
    shared_tensor = torch.tensor([11, 12, 13, 14], dtype=torch.int32)
    shared_meta = SimpleNamespace(page_table=torch.tensor([9, 8], dtype=torch.int32))
    slotted_dst = _SlottedMetadata(torch.zeros((2,), dtype=torch.int32))
    slotted_src = _SlottedMetadata(torch.ones((2,), dtype=torch.int32))

    def make_pair() -> tuple[InferStateInfo, InferStateInfo]:
        dst = InferStateInfo()
        src = InferStateInfo()
        dst.input_ids = torch.zeros((6,), dtype=torch.int64)
        src.input_ids = torch.arange(10, 16, dtype=torch.int64)
        dst.b_req_idx = torch.zeros((6,), dtype=torch.int32)
        src.b_req_idx = torch.arange(6, dtype=torch.int32)
        dst.b_seq_len = shared_tensor
        src.b_seq_len = shared_tensor
        dst.b_mtp_index = None
        src.b_mtp_index = torch.ones((6,), dtype=torch.int32)
        dst.mem_index = torch.full((6,), 7, dtype=torch.int32)
        src.mem_index = None
        dst.non_contig = torch.zeros((4, 3), dtype=torch.float32).t()
        src.non_contig = torch.arange(12, dtype=torch.float32).view(3, 4)
        dst.cast_dst = torch.zeros((4,), dtype=torch.int64)
        src.cast_dst = torch.tensor([3, 4, 5, 6], dtype=torch.int32)
        dst.bcast_dst = torch.zeros((2, 4), dtype=torch.bfloat16)
        src.bcast_dst = torch.tensor([1.5, -2.0, 0.25, 4.0], dtype=torch.bfloat16)
        dst.att_metadata = {
            "active": SimpleNamespace(
                ks=torch.zeros((4,), dtype=torch.int32),
                flags=torch.zeros((4,), dtype=torch.bool),
                only_in_dst=torch.full((2,), 5, dtype=torch.int32),
            ),
            "shared": shared_meta,
            "none_src": SimpleNamespace(x=torch.full((2,), 3, dtype=torch.int32)),
            "slotted": slotted_dst,
        }
        src.att_metadata = {
            "active": SimpleNamespace(
                ks=torch.tensor([1, 3, 5, 7], dtype=torch.int32),
                flags=torch.tensor([True, False, True, True], dtype=torch.bool),
                only_in_src=torch.ones((2,), dtype=torch.int32),
            ),
            "shared": shared_meta,
            "none_src": None,
            "missing_in_dst": SimpleNamespace(x=torch.ones((2,), dtype=torch.int32)),
            "slotted": slotted_src,
        }
        return dst, src

    dst_actual, src_actual = make_pair()
    dst_ref, src_ref = make_pair()
    dst_actual.copy_for_cuda_graph(src_actual)
    _reference_copy_for_cuda_graph(dst=dst_ref, src=src_ref)

    _assert_states_bit_exact(actual=dst_actual, expected=dst_ref)
    assert dst_actual.b_mtp_index is None
    assert torch.equal(dst_actual.mem_index, torch.full((6,), 7, dtype=torch.int32))
    assert torch.equal(slotted_dst.slot_tensor, torch.zeros((2,), dtype=torch.int32))

    # Empty state and uninitialized holder (__new__) must be no-ops.
    empty_dst = InferStateInfo()
    empty_src = InferStateInfo()
    empty_dst.copy_for_cuda_graph(empty_src)
    bare_holder = InferStateInfo.__new__(InferStateInfo)
    bare_holder._copy_att_metadata({"k": SimpleNamespace(x=torch.ones(2))})


def test_copy_for_prefill_cuda_graph_cpu_shape_filter_and_skips_att_metadata() -> None:
    dst = InferStateInfo()
    src = InferStateInfo()
    dst.input_ids = torch.zeros((8,), dtype=torch.int64)
    src.input_ids = torch.arange(8, dtype=torch.int64)
    dst.b_seq_len = torch.full((2,), 9, dtype=torch.int32)
    src.b_seq_len = torch.tensor([1, 2, 3], dtype=torch.int32)
    dst.att_metadata = {"g": SimpleNamespace(x=torch.zeros((4,), dtype=torch.int32))}
    src.att_metadata = {"g": SimpleNamespace(x=torch.ones((4,), dtype=torch.int32))}

    dst.copy_for_prefill_cuda_graph(src)

    assert torch.equal(dst.input_ids, src.input_ids)
    assert torch.equal(dst.b_seq_len, torch.full((2,), 9, dtype=torch.int32))
    assert torch.equal(dst.att_metadata["g"].x, torch.zeros((4,), dtype=torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_copy_for_cuda_graph_gpu_batches_state_and_att_metadata_by_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda:0")
    foreach_calls: list[tuple[list[torch.Tensor], list[torch.Tensor], bool]] = []
    orig_foreach = torch._foreach_copy_

    def spy_foreach(dsts, srcs, non_blocking=False):
        foreach_calls.append((list(dsts), list(srcs), non_blocking))
        return orig_foreach(dsts, srcs, non_blocking=non_blocking)

    def build_pair() -> tuple[InferStateInfo, InferStateInfo]:
        dst = InferStateInfo()
        src = InferStateInfo()
        dst.input_ids = torch.zeros((16,), dtype=torch.int64, device=device)
        src.input_ids = torch.arange(100, 116, dtype=torch.int64, device=device)
        dst.b_shared_radix_node_id = torch.zeros((16,), dtype=torch.int64, device=device)
        src.b_shared_radix_node_id = torch.arange(200, 216, dtype=torch.int64, device=device)

        dst.b_req_idx = torch.zeros((16,), dtype=torch.int32, device=device)
        src.b_req_idx = torch.arange(16, dtype=torch.int32, device=device)
        dst.b_seq_len = torch.zeros((16,), dtype=torch.int32, device=device)
        src.b_seq_len = torch.arange(32, 48, dtype=torch.int32, device=device)
        dst.b1_cu_kv_seq_len = torch.zeros((17,), dtype=torch.int32, device=device)
        src.b1_cu_kv_seq_len = torch.arange(17, dtype=torch.int32, device=device)
        # Prefix alias (same data_ptr as b1_cu_kv_seq_len) mirrors InferStateInfo.init_some_extra_state.
        dst.b_kv_start_loc = dst.b1_cu_kv_seq_len[0:-1]
        src.b_kv_start_loc = src.b1_cu_kv_seq_len[0:-1]
        # 0-dim scalar (batched) and 0-element slice (data_ptr == 0 -> no-op skip).
        dst.scalar_meta = torch.tensor(0, dtype=torch.int32, device=device)
        src.scalar_meta = torch.tensor(77, dtype=torch.int32, device=device)
        dst.empty_slice = torch.zeros((4,), dtype=torch.int32, device=device)[:0]
        src.empty_slice = torch.ones((4,), dtype=torch.int32, device=device)[:0]

        # float32 shares 4-byte width with int32 and merges into the int32 foreach launch.
        dst.single_fp32 = torch.zeros((8,), dtype=torch.float32, device=device)
        src.single_fp32 = torch.linspace(-1.0, 1.0, 8, dtype=torch.float32, device=device)
        # Singleton 1-byte uint8 tensor should use single copy_, not _foreach_copy_.
        dst.single_u8 = torch.zeros((8,), dtype=torch.uint8, device=device)
        src.single_u8 = torch.arange(8, dtype=torch.uint8, device=device)

        # Pair of bfloat16 tensors across state and att_metadata should batch into one launch.
        dst.mtp_draft_input_hiddens = torch.zeros((16, 32), dtype=torch.bfloat16, device=device)
        src.mtp_draft_input_hiddens = torch.arange(16 * 32, dtype=torch.float32, device=device).view(16, 32).bfloat16()

        dst.att_metadata = {
            "g0": SimpleNamespace(
                # Shared reference to state tensor should be deduplicated.
                b_req_idx=dst.b_req_idx,
                page_table=torch.zeros((16, 4), dtype=torch.int32, device=device),
                scale_buf=torch.zeros((16,), dtype=torch.bfloat16, device=device),
            ),
            "g1": SimpleNamespace(
                ks=torch.zeros((16,), dtype=torch.int32, device=device),
                node_ids=torch.zeros((16,), dtype=torch.int64, device=device),
            ),
        }
        src.att_metadata = {
            "g0": SimpleNamespace(
                b_req_idx=src.b_req_idx,
                page_table=torch.arange(64, dtype=torch.int32, device=device).view(16, 4),
                scale_buf=torch.arange(16, dtype=torch.float32, device=device).bfloat16(),
            ),
            "g1": SimpleNamespace(
                ks=torch.arange(50, 66, dtype=torch.int32, device=device),
                node_ids=torch.arange(300, 316, dtype=torch.int64, device=device),
            ),
        }
        return dst, src

    dst_actual, src_actual = build_pair()
    dst_ref, src_ref = build_pair()

    monkeypatch.setattr(torch, "_foreach_copy_", spy_foreach)
    dst_actual.copy_for_cuda_graph(src_actual)
    torch.cuda.synchronize(device)
    _reference_copy_for_cuda_graph(dst=dst_ref, src=src_ref)
    torch.cuda.synchronize(device)

    _assert_states_bit_exact(actual=dst_actual, expected=dst_ref)

    # Expect exactly 3 foreach groups by element width: int64 (3), int32 (7: 6 int32 + 1 fp32), int16 (2: bf16).
    grouped_counts = {}
    for dsts, srcs, non_blocking in foreach_calls:
        assert non_blocking is True
        assert len(dsts) == len(srcs) >= 2
        dtypes = {t.dtype for t in dsts}
        devices = {t.device for t in dsts}
        assert len(dtypes) == 1 and len(devices) == 1
        # No duplicate destination data_ptr inside a single _foreach_copy_ call.
        assert len({t.data_ptr() for t in dsts}) == len(dsts)
        grouped_counts[next(iter(dtypes))] = len(dsts)

    assert grouped_counts == {
        torch.int64: 3,
        torch.int32: 7,
        torch.int16: 2,
    }

    # Direct 0-element tensor pair mixed with non-empty pair must also execute cleanly.
    zero_dst = torch.empty((0,), dtype=torch.int32, device=device)
    zero_src = torch.empty((0,), dtype=torch.int32, device=device)
    val_dst = torch.zeros((4,), dtype=torch.int32, device=device)
    val_src = torch.arange(4, dtype=torch.int32, device=device)
    InferStateInfo._batch_copy_tensors(pairs=[(zero_dst, zero_src), (val_dst, val_src)])
    torch.cuda.synchronize(device)
    assert torch.equal(val_dst, val_src)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_copy_for_cuda_graph_gpu_mixed_fallback_and_alias_ordering() -> None:
    device = torch.device("cuda:0")

    def build_pair() -> tuple[InferStateInfo, InferStateInfo]:
        dst = InferStateInfo()
        src = InferStateInfo()
        dst.t1 = torch.zeros((8,), dtype=torch.int32, device=device)
        src.t1 = torch.arange(8, dtype=torch.int32, device=device)
        # CPU tensor in the middle should copy cleanly without corrupting CUDA tensors.
        dst.cpu_meta = torch.zeros((4,), dtype=torch.int32)
        src.cpu_meta = torch.tensor([9, 8, 7, 6], dtype=torch.int32)
        # Conflicting writes to the exact same destination buffer must preserve sequential last-writer-wins.
        shared_dst = torch.zeros((8,), dtype=torch.int32, device=device)
        dst.alias_first = shared_dst
        src.alias_first = torch.full((8,), 11, dtype=torch.int32, device=device)
        dst.alias_second = shared_dst
        src.alias_second = torch.full((8,), 22, dtype=torch.int32, device=device)
        # Smaller prefix before larger full tensor at the same data_ptr must still copy the tail.
        full_dst = torch.zeros((8,), dtype=torch.int32, device=device)
        full_src = torch.arange(10, 18, dtype=torch.int32, device=device)
        dst.prefix_first = full_dst[:4]
        src.prefix_first = full_src[:4]
        dst.full_second = full_dst
        src.full_second = full_src
        # Read-after-write chain: dst.chain_a <- src.chain_a, then dst.chain_b <- dst.chain_a.
        chain_a = torch.zeros((4,), dtype=torch.int32, device=device)
        dst.chain_a = chain_a
        src.chain_a = torch.tensor([5, 6, 7, 8], dtype=torch.int32, device=device)
        dst.chain_b = torch.zeros((4,), dtype=torch.int32, device=device)
        src.chain_b = chain_a
        # Non-contiguous, cross-dtype, and broadcast CUDA fallbacks.
        dst.non_contig = torch.zeros((4, 2), dtype=torch.int32, device=device).t()
        src.non_contig = torch.arange(8, dtype=torch.int32, device=device).view(2, 4)
        dst.dtype_cast = torch.zeros((4,), dtype=torch.int64, device=device)
        src.dtype_cast = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
        dst.broadcast_dst = torch.zeros((2, 4), dtype=torch.int32, device=device)
        src.broadcast_dst = torch.tensor([7, 8, 9, 10], dtype=torch.int32, device=device)
        return dst, src

    dst_actual, src_actual = build_pair()
    dst_ref, src_ref = build_pair()

    dst_actual.copy_for_cuda_graph(src_actual)
    _reference_copy_for_cuda_graph(dst=dst_ref, src=src_ref)
    torch.cuda.synchronize(device)

    _assert_states_bit_exact(actual=dst_actual, expected=dst_ref)
    assert torch.equal(dst_actual.alias_first, torch.full((8,), 22, dtype=torch.int32, device=device))
    assert torch.equal(dst_actual.full_second, torch.arange(10, 18, dtype=torch.int32, device=device))
    assert torch.equal(dst_actual.chain_b, torch.tensor([5, 6, 7, 8], dtype=torch.int32, device=device))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires at least 2 CUDA devices")
def test_copy_for_cuda_graph_gpu_multi_device_grouping(monkeypatch: pytest.MonkeyPatch) -> None:
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    foreach_devices: list[tuple[torch.device, torch.dtype, int]] = []
    orig_foreach = torch._foreach_copy_

    def spy_foreach(dsts, srcs, non_blocking=False):
        devices = {t.device for t in dsts} | {t.device for t in srcs}
        dtypes = {t.dtype for t in dsts} | {t.dtype for t in srcs}
        assert len(devices) == 1
        assert len(dtypes) == 1
        foreach_devices.append((next(iter(devices)), next(iter(dtypes)), len(dsts)))
        return orig_foreach(dsts, srcs, non_blocking=non_blocking)

    dst = InferStateInfo()
    src = InferStateInfo()
    dst.d0_a = torch.zeros((8,), dtype=torch.int32, device=dev0)
    src.d0_a = torch.arange(8, dtype=torch.int32, device=dev0)
    dst.d0_b = torch.zeros((8,), dtype=torch.int32, device=dev0)
    src.d0_b = torch.arange(10, 18, dtype=torch.int32, device=dev0)
    dst.d1_a = torch.zeros((8,), dtype=torch.int32, device=dev1)
    src.d1_a = torch.arange(20, 28, dtype=torch.int32, device=dev1)
    dst.d1_b = torch.zeros((8,), dtype=torch.int32, device=dev1)
    src.d1_b = torch.arange(30, 38, dtype=torch.int32, device=dev1)
    dst.cross_dev = torch.zeros((8,), dtype=torch.int32, device=dev0)
    src.cross_dev = torch.arange(40, 48, dtype=torch.int32, device=dev1)

    monkeypatch.setattr(torch, "_foreach_copy_", spy_foreach)
    dst.copy_for_cuda_graph(src)
    torch.cuda.synchronize(dev0)
    torch.cuda.synchronize(dev1)

    assert set(foreach_devices) == {
        (dev0, torch.int32, 2),
        (dev1, torch.int32, 2),
    }
    assert torch.equal(dst.d0_a, src.d0_a)
    assert torch.equal(dst.d0_b, src.d0_b)
    assert torch.equal(dst.d1_a, src.d1_a)
    assert torch.equal(dst.d1_b, src.d1_b)
    assert torch.equal(dst.cross_dev, src.cross_dev.to(dev0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_copy_for_prefill_and_att_metadata_gpu_batching(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda:0")
    foreach_calls: list[int] = []
    orig_foreach = torch._foreach_copy_

    def spy_foreach(dsts, srcs, non_blocking=False):
        foreach_calls.append(len(dsts))
        return orig_foreach(dsts, srcs, non_blocking=non_blocking)

    monkeypatch.setattr(torch, "_foreach_copy_", spy_foreach)

    dst = InferStateInfo()
    src = InferStateInfo()
    dst.b_req_idx = torch.zeros((8,), dtype=torch.int32, device=device)
    src.b_req_idx = torch.arange(8, dtype=torch.int32, device=device)
    dst.b_seq_len = torch.zeros((8,), dtype=torch.int32, device=device)
    src.b_seq_len = torch.arange(16, 24, dtype=torch.int32, device=device)
    dst.b_ready_cache_len = torch.full((4,), 9, dtype=torch.int32, device=device)
    src.b_ready_cache_len = torch.arange(8, dtype=torch.int32, device=device)
    dst.att_metadata = {"k": SimpleNamespace(a=torch.zeros((8,), dtype=torch.int32, device=device))}
    src.att_metadata = {"k": SimpleNamespace(a=torch.ones((8,), dtype=torch.int32, device=device))}

    dst.copy_for_prefill_cuda_graph(src)
    torch.cuda.synchronize(device)
    assert foreach_calls == [2]
    assert torch.equal(dst.b_req_idx, src.b_req_idx)
    assert torch.equal(dst.b_seq_len, src.b_seq_len)
    assert torch.equal(dst.b_ready_cache_len, torch.full((4,), 9, dtype=torch.int32, device=device))
    assert torch.equal(dst.att_metadata["k"].a, torch.zeros((8,), dtype=torch.int32, device=device))

    foreach_calls.clear()
    holder = InferStateInfo.__new__(InferStateInfo)
    holder.att_metadata = {
        "k": SimpleNamespace(
            a=torch.zeros((8,), dtype=torch.int32, device=device),
            b=torch.zeros((8,), dtype=torch.int32, device=device),
        )
    }
    replay_meta = {
        "k": SimpleNamespace(
            a=torch.arange(1, 9, dtype=torch.int32, device=device),
            b=torch.arange(10, 18, dtype=torch.int32, device=device),
        )
    }
    holder._copy_att_metadata(replay_meta)
    torch.cuda.synchronize(device)
    assert foreach_calls == [2]
    assert torch.equal(holder.att_metadata["k"].a, replay_meta["k"].a)
    assert torch.equal(holder.att_metadata["k"].b, replay_meta["k"].b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph_capture_and_replay_with_foreach_copy() -> None:
    device = torch.device("cuda:0")
    batch_size = 16

    def make_state(step: int) -> InferStateInfo:
        state = InferStateInfo()
        state.input_ids = torch.arange(step, step + batch_size, dtype=torch.int64, device=device)
        state.b_req_idx = torch.arange(batch_size, dtype=torch.int32, device=device) + step
        state.b_seq_len = torch.full((batch_size,), 10 + step, dtype=torch.int32, device=device)
        state.b1_cu_kv_seq_len = torch.arange(batch_size + 1, dtype=torch.int32, device=device) * (step + 1)
        state.b_kv_start_loc = state.b1_cu_kv_seq_len[0:-1]
        state.mtp_draft_input_hiddens = torch.full(
            (batch_size, 8), float(step + 1), dtype=torch.bfloat16, device=device
        )
        state.att_metadata = {
            "decode": SimpleNamespace(
                page_table=torch.arange(batch_size, dtype=torch.int32, device=device) + 3 * step,
                scale=torch.full((batch_size, 8), 0.5 * (step + 1), dtype=torch.bfloat16, device=device),
            )
        }
        return state

    def run_step(state: InferStateInfo) -> torch.Tensor:
        meta = state.att_metadata["decode"]
        idx_sum = (
            state.input_ids.to(torch.int32) + state.b_req_idx + state.b_seq_len + state.b_kv_start_loc + meta.page_table
        )
        return state.mtp_draft_input_hiddens + meta.scale + idx_sum.unsqueeze(1).to(torch.bfloat16)

    captured = make_state(step=0)
    # Warmup before capture.
    _ = run_step(captured)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = run_step(captured)

    for step in range(1, 6):
        replay_state = make_state(step=step)
        expected = run_step(replay_state)
        captured.copy_for_cuda_graph(replay_state)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(graph_out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batch_copy_gpu_war_hazard_flushes_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda:0")
    foreach_calls: list[list[int]] = []
    orig_foreach = torch._foreach_copy_

    def spy_foreach(dsts, srcs, non_blocking=False):
        foreach_calls.append([t.data_ptr() for t in dsts])
        return orig_foreach(dsts, srcs, non_blocking=non_blocking)

    monkeypatch.setattr(torch, "_foreach_copy_", spy_foreach)

    extra_d = torch.zeros((1024,), dtype=torch.int32, device=device)
    extra_s = torch.full((1024,), 3, dtype=torch.int32, device=device)
    dst_a = torch.zeros((1024,), dtype=torch.int32, device=device)
    buf = torch.arange(1024, dtype=torch.int32, device=device)
    src_b = torch.arange(2000, 3024, dtype=torch.int32, device=device)
    expected_dst_a = buf.clone()

    # (dst_a, buf) reads buf; (buf, src_b) overwrites buf -> WAR must flush before overwriting buf.
    InferStateInfo._batch_copy_tensors(pairs=[(extra_d, extra_s), (dst_a, buf), (buf, src_b)])
    torch.cuda.synchronize(device)

    assert foreach_calls == [[extra_d.data_ptr(), dst_a.data_ptr()]]
    assert torch.equal(extra_d, extra_s)
    assert torch.equal(dst_a, expected_dst_a)
    assert torch.equal(buf, src_b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batch_copy_gpu_nonzero_offset_overlap_waw_raw_war(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda:0")
    foreach_calls: list[list[int]] = []
    orig_foreach = torch._foreach_copy_

    def spy_foreach(dsts, srcs, non_blocking=False):
        foreach_calls.append([t.data_ptr() for t in dsts])
        return orig_foreach(dsts, srcs, non_blocking=non_blocking)

    monkeypatch.setattr(torch, "_foreach_copy_", spy_foreach)

    pad_d = torch.zeros((8,), dtype=torch.int32, device=device)
    pad_s = torch.ones((8,), dtype=torch.int32, device=device)

    # 1. Non-zero-offset WAW: buf <- src1, then buf[1:] <- src2 (must flush before buf[1:]).
    buf_waw = torch.zeros((8,), dtype=torch.int32, device=device)
    ref_waw = buf_waw.clone()
    src1 = torch.arange(10, 18, dtype=torch.int32, device=device)
    src2 = torch.arange(20, 27, dtype=torch.int32, device=device)
    InferStateInfo._batch_copy_tensors(pairs=[(pad_d, pad_s), (buf_waw, src1), (buf_waw[1:], src2)])
    ref_waw.copy_(src1, non_blocking=True)
    ref_waw[1:].copy_(src2, non_blocking=True)
    torch.cuda.synchronize(device)
    assert foreach_calls == [[pad_d.data_ptr(), buf_waw.data_ptr()]]
    assert torch.equal(buf_waw, ref_waw)

    # 2. Non-zero-offset RAW: buf[1:] <- src2, then dst_raw <- buf (must flush before reading buf).
    foreach_calls.clear()
    buf_raw = torch.arange(8, dtype=torch.int32, device=device)
    ref_buf_raw = buf_raw.clone()
    dst_raw = torch.zeros((8,), dtype=torch.int32, device=device)
    ref_dst_raw = dst_raw.clone()
    InferStateInfo._batch_copy_tensors(pairs=[(pad_d, pad_s), (buf_raw[1:], src2), (dst_raw, buf_raw)])
    ref_buf_raw[1:].copy_(src2, non_blocking=True)
    ref_dst_raw.copy_(ref_buf_raw, non_blocking=True)
    torch.cuda.synchronize(device)
    assert foreach_calls == [[pad_d.data_ptr(), buf_raw[1:].data_ptr()]]
    assert torch.equal(buf_raw, ref_buf_raw)
    assert torch.equal(dst_raw, ref_dst_raw)

    # 3. Non-zero-offset WAR: dst_war <- buf[1:], then buf[:-1] <- src2 (must flush before writing buf[:-1]).
    foreach_calls.clear()
    buf_war = torch.arange(100, 108, dtype=torch.int32, device=device)
    ref_buf_war = buf_war.clone()
    dst_war = torch.zeros((7,), dtype=torch.int32, device=device)
    ref_dst_war = dst_war.clone()
    InferStateInfo._batch_copy_tensors(pairs=[(pad_d, pad_s), (dst_war, buf_war[1:]), (buf_war[:-1], src2)])
    ref_dst_war.copy_(ref_buf_war[1:], non_blocking=True)
    ref_buf_war[:-1].copy_(src2, non_blocking=True)
    torch.cuda.synchronize(device)
    assert foreach_calls == [[pad_d.data_ptr(), dst_war.data_ptr()]]
    assert torch.equal(dst_war, ref_dst_war)
    assert torch.equal(buf_war, ref_buf_war)

    # 4. Self-overlapping single copy: buf[1:] <- buf[:-1] falls back to native copy_ and raises RuntimeError.
    foreach_calls.clear()
    buf_self = torch.arange(1, 9, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="single memory location"):
        InferStateInfo._batch_copy_tensors(pairs=[(buf_self[1:], buf_self[:-1])])
    assert foreach_calls == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batch_copy_gpu_same_storage_disjoint_slices_stay_batched(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda:0")
    foreach_sizes: list[int] = []
    orig_foreach = torch._foreach_copy_

    def spy_foreach(dsts, srcs, non_blocking=False):
        foreach_sizes.append(len(dsts))
        return orig_foreach(dsts, srcs, non_blocking=non_blocking)

    monkeypatch.setattr(torch, "_foreach_copy_", spy_foreach)

    reused_dst = torch.zeros((16,), dtype=torch.int32, device=device)
    reused_src = torch.arange(1, 17, dtype=torch.int32, device=device)
    pairs = [
        (reused_dst[0:4], reused_src[0:4]),
        (reused_dst[4:8], reused_src[4:8]),
        (reused_dst[8:12], reused_src[8:12]),
        (reused_dst[12:16], reused_src[12:16]),
    ]
    InferStateInfo._batch_copy_tensors(pairs=pairs)
    torch.cuda.synchronize(device)

    assert foreach_sizes == [4]
    assert torch.equal(reused_dst, reused_src)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batch_copy_gpu_d2h_fallback_flushes_and_cpu_copy_preserves_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda:0")
    events: list[str] = []
    orig_foreach = torch._foreach_copy_

    def spy_foreach(dsts, srcs, non_blocking=False):
        events.append(f"foreach:{len(dsts)}")
        return orig_foreach(dsts, srcs, non_blocking=non_blocking)

    monkeypatch.setattr(torch, "_foreach_copy_", spy_foreach)

    # D2H after queued CUDA batch must flush first so cpu_dst observes the updated cuda_a values.
    cuda_a = torch.zeros((8,), dtype=torch.int32, device=device)
    cuda_b = torch.zeros((8,), dtype=torch.int32, device=device)
    cuda_src_a = torch.arange(10, 18, dtype=torch.int32, device=device)
    cuda_src_b = torch.arange(20, 28, dtype=torch.int32, device=device)
    cpu_dst = torch.zeros((8,), dtype=torch.int32)
    InferStateInfo._batch_copy_tensors(pairs=[(cuda_a, cuda_src_a), (cuda_b, cuda_src_b), (cpu_dst, cuda_a)])
    torch.cuda.synchronize(device)

    assert events == ["foreach:2"]
    assert torch.equal(cuda_a, cuda_src_a)
    assert torch.equal(cuda_b, cuda_src_b)
    assert torch.equal(cpu_dst, cuda_src_a.cpu())

    # Pure CPU-to-CPU fallback between CUDA pairs must not break CUDA batching.
    events.clear()
    cuda_c = torch.zeros((8,), dtype=torch.int32, device=device)
    cuda_d = torch.zeros((8,), dtype=torch.int32, device=device)
    cpu_d = torch.zeros((4,), dtype=torch.int32)
    cpu_s = torch.tensor([4, 5, 6, 7], dtype=torch.int32)
    InferStateInfo._batch_copy_tensors(pairs=[(cuda_c, cuda_src_a), (cpu_d, cpu_s), (cuda_d, cuda_src_b)])
    torch.cuda.synchronize(device)

    assert events == ["foreach:2"]
    assert torch.equal(cuda_c, cuda_src_a)
    assert torch.equal(cuda_d, cuda_src_b)
    assert torch.equal(cpu_d, cpu_s)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batch_copy_gpu_dlpack_and_set_storage_alias_raw_waw_war() -> None:
    device = torch.device("cuda:0")

    def make_shifted_alias(buf: torch.Tensor, mode: str) -> torch.Tensor:
        byte_slice = buf.view(torch.uint8)[4:8]
        if mode == "dlpack":
            return torch.from_dlpack(byte_slice)
        alias = torch.empty((0,), dtype=torch.uint8, device=device)
        alias.set_(buf.untyped_storage()[4:8], 0, (4,), (1,))
        return alias

    for mode in ("dlpack", "set_"):
        # 1. RAW: independent uint8 copy + int32 buf write + shifted uint8 alias read (offset == 0).
        u8_dst = torch.zeros((4,), dtype=torch.uint8, device=device)
        u8_src = torch.tensor([9, 8, 7, 6], dtype=torch.uint8, device=device)
        buf = torch.zeros((4,), dtype=torch.int32, device=device)
        val = torch.full((4,), 0x01010101, dtype=torch.int32, device=device)
        out = torch.zeros((4,), dtype=torch.uint8, device=device)
        alias = make_shifted_alias(buf=buf, mode=mode)
        assert alias.storage_offset() == 0

        dst_state = InferStateInfo()
        src_state = InferStateInfo()
        dst_state.u8_init, src_state.u8_init = u8_dst, u8_src
        dst_state.buf_write, src_state.buf_write = buf, val
        dst_state.alias_read, src_state.alias_read = out, alias
        dst_state.copy_for_cuda_graph(src_state)
        torch.cuda.synchronize(device)
        assert torch.equal(out, torch.ones((4,), dtype=torch.uint8, device=device)), f"{mode} RAW failed"

        # 2. WAW: int32 buf write followed by shifted uint8 alias overwrite.
        buf_waw = torch.zeros((4,), dtype=torch.int32, device=device)
        ref_waw = buf_waw.clone()
        alias_waw = make_shifted_alias(buf=buf_waw, mode=mode)
        patch = torch.tensor([2, 3, 4, 5], dtype=torch.uint8, device=device)
        InferStateInfo._batch_copy_tensors(pairs=[(u8_dst, u8_src), (buf_waw, val), (alias_waw, patch)])
        ref_waw.copy_(val, non_blocking=True)
        ref_waw.view(torch.uint8)[4:8].copy_(patch, non_blocking=True)
        torch.cuda.synchronize(device)
        assert torch.equal(buf_waw.view(torch.uint8), ref_waw.view(torch.uint8)), f"{mode} WAW failed"

        # 3. WAR: shifted uint8 alias read followed by int32 buf overwrite.
        buf_war = torch.full((4,), 0x07070707, dtype=torch.int32, device=device)
        alias_war = make_shifted_alias(buf=buf_war, mode=mode)
        read_out = torch.zeros((4,), dtype=torch.uint8, device=device)
        InferStateInfo._batch_copy_tensors(pairs=[(u8_dst, u8_src), (read_out, alias_war), (buf_war, val)])
        torch.cuda.synchronize(device)
        assert torch.equal(read_out, torch.full((4,), 7, dtype=torch.uint8, device=device)), f"{mode} WAR read failed"
        assert torch.equal(buf_war, val), f"{mode} WAR write failed"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batch_copy_gpu_fp16_bf16_all_bit_patterns_and_special_dtypes() -> None:
    device = torch.device("cuda:0")

    # Exhaustive 65,536 bit-pattern verification for float16 and bfloat16 (including all NaN payloads and -0.0).
    all_bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
    for dt in (torch.float16, torch.bfloat16):
        src1 = all_bits.view(dt)
        src2 = all_bits.flip(0).contiguous().view(dt)
        dst1 = torch.zeros((65536,), dtype=torch.int16, device=device).view(dt)
        dst2 = torch.zeros((65536,), dtype=torch.int16, device=device).view(dt)
        InferStateInfo._batch_copy_tensors(pairs=[(dst1, src1), (dst2, src2)])
        torch.cuda.synchronize(device)
        assert torch.equal(dst1.view(torch.uint8), src1.view(torch.uint8)), f"{dt} bit mismatch on dst1"
        assert torch.equal(dst2.view(torch.uint8), src2.view(torch.uint8)), f"{dt} bit mismatch on dst2"

    # FP32 / FP64 NaN payloads and -0.0 must stay byte-exact.
    f32_bits = torch.tensor(
        [0x00000000, 0x80000000, 0x7F800001, 0x7FC00001, 0x7FFFFFFF, 0xFF800001, 0xFFFFFFFF],
        dtype=torch.int64,
        device=device,
    ).to(torch.int32)
    f32_s1, f32_s2 = f32_bits.view(torch.float32), f32_bits.flip(0).contiguous().view(torch.float32)
    f32_d1, f32_d2 = torch.zeros_like(f32_s1), torch.zeros_like(f32_s2)
    InferStateInfo._batch_copy_tensors(pairs=[(f32_d1, f32_s1), (f32_d2, f32_s2)])
    torch.cuda.synchronize(device)
    assert torch.equal(f32_d1.view(torch.uint8), f32_s1.view(torch.uint8))
    assert torch.equal(f32_d2.view(torch.uint8), f32_s2.view(torch.uint8))

    # Unsigned integers, FP8/FP4 formats, and complex dtypes must never raise NotImplementedError and stay byte-exact.
    for dtype_name in (
        "uint16",
        "uint32",
        "uint64",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e8m0fnu",
        "float4_e2m1fn_x2",
        "complex64",
        "complex128",
    ):
        dt = getattr(torch, dtype_name, None)
        if dt is None:
            continue
        raw1 = torch.arange(32, dtype=torch.uint8, device=device)
        raw2 = torch.arange(32, 64, dtype=torch.uint8, device=device)
        s1, s2 = raw1.view(dt), raw2.view(dt)
        d1, d2 = torch.zeros_like(raw1).view(dt), torch.zeros_like(raw2).view(dt)
        InferStateInfo._batch_copy_tensors(pairs=[(d1, s1), (d2, s2)])
        torch.cuda.synchronize(device)
        assert torch.equal(d1.view(torch.uint8), raw1), f"{dtype_name} byte mismatch on d1"
        assert torch.equal(d2.view(torch.uint8), raw2), f"{dtype_name} byte mismatch on d2"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batch_copy_gpu_conj_and_neg_views_not_deduplicated() -> None:
    device = torch.device("cuda:0")

    # Complex conjugate view shares data_ptr with src; sequential copy must yield 3-4j, not 3+4j.
    src_c = torch.tensor([3.0 + 4.0j, -1.0 + 2.0j], dtype=torch.complex64, device=device)
    dst_c = torch.zeros_like(src_c)
    dst_state = InferStateInfo()
    src_state = InferStateInfo()
    dst_state.c_first, src_state.c_first = dst_c, src_c
    dst_state.c_second, src_state.c_second = dst_c, src_c.conj()
    dst_state.copy_for_cuda_graph(src_state)
    torch.cuda.synchronize(device)
    assert torch.equal(dst_c, torch.tensor([3.0 - 4.0j, -1.0 - 2.0j], dtype=torch.complex64, device=device))

    # Negated view shares data_ptr with src; sequential copy must yield -3, not 3.
    src_f = torch.tensor([3.0, -5.0], dtype=torch.float32, device=device)
    dst_f = torch.zeros_like(src_f)
    dst_state_f = InferStateInfo()
    src_state_f = InferStateInfo()
    dst_state_f.f_first, src_state_f.f_first = dst_f, src_f
    dst_state_f.f_second, src_state_f.f_second = dst_f, torch._neg_view(src_f)
    dst_state_f.copy_for_cuda_graph(src_state_f)
    torch.cuda.synchronize(device)
    assert torch.equal(dst_f, torch.tensor([-3.0, 5.0], dtype=torch.float32, device=device))

    # Reverse order (neg first, then positive) must end with positive values.
    dst_rev = torch.zeros_like(src_f)
    InferStateInfo._batch_copy_tensors(pairs=[(dst_rev, torch._neg_view(src_f)), (dst_rev, src_f)])
    torch.cuda.synchronize(device)
    assert torch.equal(dst_rev, src_f)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batch_copy_gpu_unaligned_set_storage_falls_back_cleanly() -> None:
    device = torch.device("cuda:0")
    for dt in (torch.float16, torch.int32, torch.float64):
        n = 128 // dt.itemsize
        # Unaligned destination (1-byte offset in storage) paired with an aligned copy of the same dtype.
        dst_buf = torch.zeros((129,), dtype=torch.uint8, device=device)
        unaligned_dst = torch.empty((0,), dtype=dt, device=device)
        unaligned_dst.set_(dst_buf.untyped_storage()[1:], 0, (n,), (1,))
        aligned_src = torch.arange(1, 129, dtype=torch.uint8, device=device).view(dt)
        d2 = torch.zeros((n,), dtype=dt, device=device)
        s2 = torch.arange(129, 257, dtype=torch.uint8, device=device).view(dt)
        InferStateInfo._batch_copy_tensors(pairs=[(unaligned_dst, aligned_src), (d2, s2)])
        torch.cuda.synchronize(device)
        assert torch.equal(dst_buf[1:], aligned_src.view(torch.uint8)), f"{dt} unaligned dst mismatch"
        assert dst_buf[0].item() == 0
        assert torch.equal(d2.view(torch.uint8), s2.view(torch.uint8)), f"{dt} sibling copy mismatch"

        # Unaligned source (1-byte offset in storage) paired with an aligned copy of the same dtype.
        src_buf = torch.arange(129, dtype=torch.uint8, device=device)
        unaligned_src = torch.empty((0,), dtype=dt, device=device)
        unaligned_src.set_(src_buf.untyped_storage()[1:], 0, (n,), (1,))
        aligned_dst = torch.zeros((n,), dtype=dt, device=device)
        InferStateInfo._batch_copy_tensors(pairs=[(aligned_dst, unaligned_src), (d2, s2)])
        torch.cuda.synchronize(device)
        assert torch.equal(aligned_dst.view(torch.uint8), src_buf[1:]), f"{dt} unaligned src mismatch"
