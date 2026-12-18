import asyncio
from types import SimpleNamespace
import uuid

import easydict
import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from lightllm.server.core.objs.req import Req
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.pd_io_struct import NodeRole
from lightllm.server.tokenizer import encode_to_numpy
from lightllm.utils import shm_utils
from lightllm.utils.envs_utils import get_env_start_args, set_env_start_args
from lightllm.utils.error_utils import InvalidRequestError
from lightllm.utils.kv_cache_utils import compute_token_list_hash


@pytest.fixture(scope="module", autouse=True)
def setup_module_env():
    service_id = f"test_req_shm_opt_{uuid.uuid4().hex[:8]}"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(shm_utils, "get_unique_server_name", lambda: service_id)
        monkeypatch.setenv("LIGHTLLM_START_ARGS", "{}")
        set_env_start_args(
            easydict.EasyDict(
                {
                    "mtp_step": 0,
                    "cpu_cache_token_page_size": 256,
                    "enable_cpu_cache": False,
                    "model_dir": "",
                    "page_size": 4,
                }
            )
        )
        get_env_start_args.cache_clear()
        yield
        get_env_start_args.cache_clear()


def _build_fast_tokenizer():
    sample = "LightLLM shared memory optimization test prompt text. " * 20
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.train_from_iterator([sample], trainers.BpeTrainer(vocab_size=500, special_tokens=["<unk>"]))
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")


def test_encode_to_numpy_matches_tokenizer_encode():
    tok = _build_fast_tokenizer()
    text = "LightLLM shared memory optimization test prompt text. " * 5
    expected = tok.encode(text, add_special_tokens=True)
    arr = encode_to_numpy(tok, text, add_special_tokens=True)

    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.int64
    assert arr.ndim == 1
    assert arr.flags.c_contiguous
    assert arr.tolist() == expected

    empty = encode_to_numpy(tok, "", add_special_tokens=False)
    assert isinstance(empty, np.ndarray)
    assert empty.dtype == np.int64
    assert len(empty) == 0


def test_http_encode_numpy_and_validation():
    tok = _build_fast_tokenizer()
    manager = HttpServerManager.__new__(HttpServerManager)
    manager.tokenizer = tok
    manager.enable_multimodal = False
    manager.pd_mode = NodeRole.NORMAL
    manager.max_req_total_len = 8192
    manager.vocab_size = 500
    manager.args = SimpleNamespace(detail_log=False)

    params = SamplingParams()
    params.init(None, max_new_tokens=16)

    text = "LightLLM shared memory optimization test prompt text."
    encoded = asyncio.run(manager._encode(text, None, params))
    assert isinstance(encoded, np.ndarray)
    assert encoded.dtype == np.int64
    assert encoded.tolist() == tok.encode(text, add_special_tokens=params.add_special_tokens)

    # 预分词 np.int64 数组直接校验与透传
    ids_arr = np.array([1, 2, 3, 4], dtype=np.int64)
    encoded_arr = asyncio.run(manager._encode(ids_arr, None, params))
    assert encoded_arr is ids_arr

    # 1M/长数组校验
    large_ids = np.array([i % 400 for i in range(5000)], dtype=np.int64)
    encoded_large = asyncio.run(manager._encode(large_ids, None, params))
    assert encoded_large is large_ids

    # 非 str / 非一维 int64 ndarray（如 list[int] / float64 / 2D 数组）及词表越界均抛出 InvalidRequestError
    with pytest.raises(InvalidRequestError, match="one-dimensional int64"):
        asyncio.run(manager._encode([1, 2, 3], None, params))
    with pytest.raises(InvalidRequestError, match="one-dimensional int64"):
        asyncio.run(manager._encode(np.array([1, 2], dtype=np.int32), None, params))
    with pytest.raises(InvalidRequestError, match="one-dimensional int64"):
        asyncio.run(manager._encode(ids_arr.reshape(1, -1), None, params))
    with pytest.raises(InvalidRequestError, match="outside the model vocabulary"):
        asyncio.run(manager._encode(np.array([1, 500], dtype=np.int64), None, params))
    with pytest.raises(InvalidRequestError, match="outside the model vocabulary"):
        asyncio.run(manager._encode(np.array([-1, 1], dtype=np.int64), None, params))

    # 多模态模式下预分词输入同样必须先校验基础词表范围（防止负 ID 击穿 detokenizer 或越界伪造缓存 ID）
    manager.enable_multimodal = True
    for bad_ids in (np.array([-100, 1], dtype=np.int64), np.array([1, 99999999], dtype=np.int64)):
        with pytest.raises(InvalidRequestError, match="outside the model vocabulary"):
            asyncio.run(manager._encode(bad_ids, SimpleNamespace(images=[], audios=[]), params))
    manager.enable_multimodal = False

    # _generate 入口仅校验并接收 str、list[int] 和 np.ndarray；list 直接原地转为 np.ndarray 后传入 _encode
    captured_prompts = []

    async def fake_encode(prompt, multimodal, sampling):
        captured_prompts.append(prompt)
        raise RuntimeError("stop after _encode")

    async def noop(*_args, **_kwargs):
        return None

    manager.rl_controller = None
    manager.is_multinode_tp_master = False
    manager.output_grammar_compiler = None
    manager.req_id_to_out_inf = {}
    manager.alloc_req_id = lambda sp: 1
    manager._register_running_request = noop
    manager._unregister_running_request = noop
    manager._release_multimodal_resources = noop
    manager.abort = noop
    manager._log_stage_timing = lambda *a, **kw: None
    manager._log_req_header = noop
    manager._encode = fake_encode

    async def run_gen(inp):
        gen = manager._generate(inp, params, SimpleNamespace(images=[], audios=[], verify_and_preload=noop), None)
        async for _ in gen:
            pass

    for list_inp, expected_list in (([1, 2, 3], [1, 2, 3]), ([], [])):
        captured_prompts.clear()
        with pytest.raises(RuntimeError, match="stop after _encode"):
            asyncio.run(run_gen(list_inp))
        assert isinstance(captured_prompts[0], np.ndarray) and captured_prompts[0].dtype == np.int64
        assert captured_prompts[0].tolist() == expected_list

    # 畸形嵌套列表在 np.array 原地转换阶段自然抛出 ValueError
    with pytest.raises(ValueError):
        asyncio.run(run_gen([[1], [2, 3]]))


def test_req_shm_numpy_write_and_round_trip():
    owner = Req()
    owner.index_in_shm_mem = 5
    worker = Req()
    worker.index_in_shm_mem = 5

    try:
        p1 = np.arange(100, 228, dtype=np.int64)
        owner.init(10, p1, {"max_new_tokens": 16}, None)
        assert owner.alloc_shm_numpy_len == 128 + 16 + 1024
        assert owner.get_prompt_ids() == p1.tolist()
        assert np.all(owner.shm_logprobs.arr["logprob"] == 0.0)
        assert np.all(owner.shm_logprobs.arr["rank"] == -1)

        owner.shm_logprobs.arr["logprob"][10] = -1.5
        owner.shm_logprobs.arr["rank"][10] = 7
        owner.detach_shm_arrays()

        p2 = np.arange(500, 756, dtype=np.int64)
        owner.init(11, p2, {"max_new_tokens": 32}, None)
        assert owner.alloc_shm_numpy_len == 256 + 32 + 1024
        worker.alloc_shm_numpy_len = owner.alloc_shm_numpy_len
        worker.input_len = owner.input_len
        worker.link_prompt_ids_shm_array()
        worker.link_logprobs_shm_array()
        assert np.array_equal(worker.get_prompt_ids_numpy(), p2)
        assert worker.shm_logprobs.arr["logprob"][10] == 0.0
        assert worker.shm_logprobs.arr["rank"][10] == -1
    finally:
        worker.detach_shm_arrays()
        for attr in ("shm_prompt_ids", "shm_logprobs"):
            shm_arr = getattr(owner, attr, None)
            if shm_arr is not None:
                shm_arr.close_shm()


def test_compute_token_list_hash_parity():
    tokens_np = np.arange(1025, dtype=np.int64)
    tokens_strided = np.arange(2050, dtype=np.int64)[::2]
    tokens_strided_contig = np.ascontiguousarray(tokens_strided)

    h_np = compute_token_list_hash(tokens_np, 256)
    h_strided = compute_token_list_hash(tokens_strided, 256)

    assert len(h_np) == 4
    assert compute_token_list_hash(tokens_strided_contig, 256) == h_strided

    for bad_tokens in (
        [1, 2, 3],
        np.array([1, 2, 3], dtype=np.uint64),
        np.array([1, 2, 3], dtype=np.int32),
        np.zeros((1, 4), dtype=np.int64),
    ):
        with pytest.raises(AssertionError):
            compute_token_list_hash(bad_tokens, 2)
