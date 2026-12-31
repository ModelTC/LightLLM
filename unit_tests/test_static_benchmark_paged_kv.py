import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_BENCHMARK_DIR = REPO_ROOT / "test" / "benchmark" / "static_inference"
for path in (REPO_ROOT, STATIC_BENCHMARK_DIR):
    if str(path) not in sys.path:
        sys.path.append(str(path))

import static_benchmark
from static_benchmark import (
    BenchmarkCase,
    StaticBenchmarkExecutor,
    decode_profile_batch_divisor,
    resolve_batch_max_prefill_cases,
)


def test_benchmark_sets_hardware_platform_before_spawning_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.platform import get_hardware_backend

    monkeypatch.setenv(name="LIGHTLLM_HARDWARE_PLATFORM", value="cuda")
    monkeypatch.setenv(name="LIGHTLLM_START_ARGS", value="{}")
    monkeypatch.setattr(target=static_benchmark, name="auto_set_fused_shared_experts", value=Mock())
    run = Mock()
    monkeypatch.setattr(target=static_benchmark, name="run_benchmark", value=run)
    get_hardware_backend.cache_clear()
    try:
        static_benchmark.main(
            argv=["--model_dir", "/tmp/dummy", "--data_type", "bfloat16", "--hardware_platform", "musa"]
        )
        run.assert_called_once()
        assert run.call_args.args[0].hardware_platform == get_hardware_backend().name == "musa"
    finally:
        get_hardware_backend.cache_clear()


class FakeKVAllocator:
    def __init__(self, page_size: int):
        self.page_size = page_size
        self.next_index = 0
        self.alloc_sizes = []

    def alloc(self, size: int) -> torch.Tensor:
        assert size % self.page_size == 0
        self.alloc_sizes.append(size)
        indexes = torch.arange(self.next_index, self.next_index + size, dtype=torch.int32)
        self.next_index += size
        return indexes


def make_executor(page_size: int = 4):
    allocator = FakeKVAllocator(page_size=page_size)
    req_manager = SimpleNamespace(
        req_to_token_indexs=torch.full((4, 32), -1, dtype=torch.int32),
    )
    req_manager.page_size = page_size

    model = SimpleNamespace(att_state_manager=SimpleNamespace(full_att_allocator=allocator), req_manager=req_manager)
    args = SimpleNamespace(mtp_mode=None, mtp_step=0)
    executor = StaticBenchmarkExecutor(args=args, model=model, draft_models=[], token_source=None)
    return executor, allocator, req_manager


def assert_complete_physical_pages(indexes: torch.Tensor, page_size: int):
    for start in range(0, indexes.numel(), page_size):
        page = indexes[start : start + page_size]
        assert torch.all(page // page_size == page[0] // page_size)


def test_prefill_allocates_and_reuses_complete_pages_per_request():
    executor, allocator, req_manager = make_executor(page_size=4)
    req_idx = torch.tensor([0, 1], dtype=torch.int32)

    model_input = executor._make_prefill_input(
        token_chunk=np.arange(6, dtype=np.int64).reshape(2, 3),
        req_idx=req_idx,
        ready_cache_len=0,
    )

    assert allocator.alloc_sizes == [4, 4]
    assert model_input.b_is_decode_req.tolist() == [False, False]
    assert executor._hold_kv_len_by_req == {0: 4, 1: 4}
    assert_complete_physical_pages(req_manager.req_to_token_indexs[0, :4], page_size=4)
    assert_complete_physical_pages(req_manager.req_to_token_indexs[1, :4], page_size=4)

    # 两个请求都还在已有页内继续 decode，不应产生新的分配。
    executor._make_decode_input(
        batch_size=2,
        req_idx=req_idx,
        mtp_index=torch.zeros(2, dtype=torch.int32),
        seq_len=torch.tensor([4, 4], dtype=torch.int32),
        input_ids=torch.tensor([1, 2], dtype=torch.int64),
        max_kv_seq_len=4,
    )
    assert allocator.alloc_sizes == [4, 4]

    # 跨过页边界后，每个请求分别追加一整页。
    executor._make_decode_input(
        batch_size=2,
        req_idx=req_idx,
        mtp_index=torch.zeros(2, dtype=torch.int32),
        seq_len=torch.tensor([5, 5], dtype=torch.int32),
        input_ids=torch.tensor([3, 4], dtype=torch.int64),
        max_kv_seq_len=5,
    )
    assert allocator.alloc_sizes == [4, 4, 4, 4]
    assert executor._hold_kv_len_by_req == {0: 8, 1: 8}
    assert_complete_physical_pages(req_manager.req_to_token_indexs[0, :8], page_size=4)
    assert_complete_physical_pages(req_manager.req_to_token_indexs[1, :8], page_size=4)


def test_mtp_expanded_rows_allocate_once_per_request():
    executor, allocator, req_manager = make_executor(page_size=4)
    executor.args.mtp_mode = "eagle_with_att"
    executor.args.mtp_step = 3

    model_input = executor._make_decode_input(
        batch_size=4,
        req_idx=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        mtp_index=torch.tensor([0, 1, 0, 1], dtype=torch.int32),
        seq_len=torch.tensor([3, 4, 3, 4], dtype=torch.int32),
        input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        max_kv_seq_len=4,
        extra_kv_len=2,
    )

    assert model_input.batch_size == 4
    assert allocator.alloc_sizes == [8, 8]
    assert executor._hold_kv_len_by_req == {0: 8, 1: 8}
    assert_complete_physical_pages(req_manager.req_to_token_indexs[0, :8], page_size=4)
    assert_complete_physical_pages(req_manager.req_to_token_indexs[1, :8], page_size=4)


def test_profile_capacity_uses_page_aligned_per_request_cost():
    args = SimpleNamespace(
        mtp_mode=None,
        mtp_step=0,
        page_size=4,
        max_batch_size=0,
        batch_max_tokens=64,
    )
    prefill_case = BenchmarkCase(
        name="prefill",
        stage="prefill",
        batch_size=8,
        context_len=5,
        output_len=0,
        prefill_uncached_len=5,
        prefill_batch_size_by_batch_max_tokens=8,
    )

    resolved = resolve_batch_max_prefill_cases(args, [prefill_case], profiled_max_total_token_num=24)

    assert resolved[0].batch_size == 3
    assert resolved[0].profiled_batch_divisor == 8

    decode_case = BenchmarkCase(
        name="decode",
        stage="decode",
        batch_size=1,
        context_len=6,
        output_len=2,
    )
    assert decode_profile_batch_divisor(args, decode_case) == 20

    args.mtp_mode = "eagle_with_att"
    args.mtp_step = 3
    assert decode_profile_batch_divisor(args, decode_case) == 24


def test_benchmark_service_name_scope_lifecycle_and_external_preservation(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from lightllm.utils.envs_utils import get_unique_server_name
    from lightllm.utils.service_shm_cleanup import SHM_DIR

    monkeypatch.delenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", raising=False)
    monkeypatch.setenv("LIGHTLLM_START_ARGS", "{}")
    get_unique_server_name.cache_clear()
    args = SimpleNamespace(run_mode="normal", node_rank=0)

    # 1. 未预设服务标识时自动生成，正常退出后清理本次创建的共享内存并还原环境
    with static_benchmark._benchmark_service_name_scope(args) as svc_normal:
        assert svc_normal
        assert os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] == svc_normal
        assert get_unique_server_name() == svc_normal
        shm_file = SHM_DIR / f"{svc_normal}_test_normal_shm"
        shm_file.write_bytes(b"1")
        assert shm_file.exists()
    assert not shm_file.exists()
    assert "LIGHTLLM_UNIQUE_SERVICE_NAME_ID" not in os.environ

    # 2. 异常退出后同样回收本次创建的共享内存并还原环境
    with pytest.raises(RuntimeError, match="boom"):
        with static_benchmark._benchmark_service_name_scope(args) as svc_err:
            err_shm_file = SHM_DIR / f"{svc_err}_test_err_shm"
            err_shm_file.write_bytes(b"2")
            assert err_shm_file.exists()
            raise RuntimeError("boom")
    assert not err_shm_file.exists()
    assert "LIGHTLLM_UNIQUE_SERVICE_NAME_ID" not in os.environ

    # 3. 保留外部提供的服务标识及其共享内存资源
    ext_svc = "ext_preserve_test_service_0"
    ext_shm_file = SHM_DIR / f"{ext_svc}_keep_shm"
    ext_shm_file.write_bytes(b"3")
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", ext_svc)
    get_unique_server_name.cache_clear()
    try:
        with static_benchmark._benchmark_service_name_scope(args) as active_svc:
            assert active_svc == ext_svc
            assert os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] == ext_svc
        assert os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] == ext_svc
        assert ext_shm_file.exists()
    finally:
        ext_shm_file.unlink(missing_ok=True)
        get_unique_server_name.cache_clear()
