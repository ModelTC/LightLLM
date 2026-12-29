import json

import pytest


@pytest.fixture
def local_req_memory(monkeypatch):
    """仅替换 Req 的共享数组分配，保留真实初始化与哈希逻辑。"""
    from types import SimpleNamespace
    import numpy as np
    from lightllm.server.core.objs.req import Req

    monkeypatch.setattr(Req, "create_logprobs_shm_array", lambda self: None)
    monkeypatch.setattr(
        Req,
        "create_prompt_ids_shm_array",
        lambda self: setattr(
            self, "shm_prompt_ids", SimpleNamespace(arr=np.zeros(self.alloc_shm_numpy_len, dtype=np.int64))
        ),
    )
    return Req


@pytest.fixture
def single_http_worker_start_args(monkeypatch):
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.utils.envs_utils import get_env_start_args

    monkeypatch.setenv(
        "LIGHTLLM_START_ARGS",
        json.dumps(vars(StartArgs(httpserver_workers=1))),
    )
    get_env_start_args.cache_clear()
    yield
    get_env_start_args.cache_clear()


@pytest.fixture
def cpu_cache_factory(monkeypatch):
    from types import SimpleNamespace
    import torch
    from lightllm.common.cpu_cache import CpuCacheCreator
    from lightllm.server.multi_level_kv_cache import cpu_cache_client, shm_objs

    monkeypatch.setattr(
        shm_objs, "_create_shm", lambda name, byte_size: SimpleNamespace(size=byte_size, buf=bytearray(byte_size))
    )
    monkeypatch.setattr(
        cpu_cache_client,
        "AtomicShmLock",
        lambda **kwargs: SimpleNamespace(acquire_sleep1ms=lambda: None, release=lambda: None),
    )
    monkeypatch.setattr(cpu_cache_client, "get_disk_cache_prompt_limit_length", lambda: 0)
    monkeypatch.setattr(
        CpuCacheCreator,
        "create_or_attach",
        lambda self, **kwargs: torch.zeros(
            self.tensor_spec.shape, dtype=self.tensor_spec.dtype, pin_memory=torch.cuda.is_available()
        ),
    )

    def create(meta):
        monkeypatch.setattr(
            cpu_cache_client,
            "get_env_start_args",
            lambda: SimpleNamespace(cpu_kv_cache_shm_id=0),
        )
        monkeypatch.setattr(cpu_cache_client, "calcu_cpu_cache_meta", lambda: meta)
        return cpu_cache_client.CpuKvCacheClient(only_create_meta_data=False, init_shm_data=True)

    return create


@pytest.fixture
def compiler(monkeypatch):
    from unittest.mock import patch
    import uuid

    import xgrammar as xgr
    from lightllm.server.router.model_infer.structured_output.state_factory import OutputConstraintStateFactory
    from lightllm.utils.envs_utils import get_unique_server_name
    from unit_tests.server.grammar_helpers import remote_grammar_compiler

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "test_grammar_" + uuid.uuid4().hex)
    get_unique_server_name.cache_clear()

    # A complete byte vocabulary makes these tests independent of model files.
    vocab = [bytes([i]) for i in range(256)] + [b"<eos>"]
    tokenizer_info = xgr.TokenizerInfo(vocab, stop_token_ids=[256])
    with (
        patch.object(xgr.TokenizerInfo, "from_huggingface", return_value=tokenizer_info),
        remote_grammar_compiler(object(), 257, [256], max_total_shm_bytes=16 * 1024 * 1024) as (compiler, store, _),
    ):
        compiler.output_constraint_state_factory = OutputConstraintStateFactory(object(), 257, [256])
        # 仅在测试 fixture 上挂载服务端 store，便于用例断言未触发缓存写入
        compiler.metadata_store = store
        try:
            yield compiler
        finally:
            compiler.output_constraint_state_factory.close()
    get_unique_server_name.cache_clear()
