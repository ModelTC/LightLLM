import asyncio
import hashlib
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from lightllm.server.core.objs.req import Req
from lightllm.server.core.objs.sampling_params import SamplingParams
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.router.model_infer.structured_output.state import ConstraintState
from lightllm.server.router.model_infer.structured_output.state_factory import (
    OutputConstraintStateFactory,
    _DigestGrammarCache,
)
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.shm_utils import ServiceSharedMemory


def _make_constraint_params(has_constraint=True, has_grammar=True, prev_out_len=0):
    return SimpleNamespace(
        has_constraint=lambda: has_constraint,
        has_grammar_constraint=lambda: has_grammar,
        pd_previous_output_len=prev_out_len,
        guided_reasoning_end=SimpleNamespace(to_list=lambda: []),
        thinking_token_budget=-1,
    )


def test_req_compiled_grammar_descriptor_zero_copy_and_slot_reuse(monkeypatch, local_req_memory):
    service_name = f"test_gram_desc_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", service_name)
    get_unique_server_name.cache_clear()

    args = StartArgs(run_mode="decode", enable_cpu_cache=False)
    monkeypatch.setattr("lightllm.server.core.objs.req.get_env_start_args", lambda: args)
    monkeypatch.setattr("lightllm.server.core.objs.req.is_hybrid_att_model", lambda _: False)

    req = local_req_memory()
    req.index_in_shm_mem = 7
    params = SamplingParams()
    params.init(tokenizer=None, max_new_tokens=8, guided_json='{"type":"object"}')
    req.init(1, [1, 2, 3], params, None)

    assert req.get_compiled_grammar_key() is None

    payload = b'{"compiled":"grammar","n":123}' * 512
    expected_digest = hashlib.blake2b(payload, digest_size=16).digest()
    req.set_compiled_grammar(payload)

    try:
        assert req.get_compiled_grammar_key() == (len(payload), expected_digest)
        with req.open_compiled_grammar_buffer() as mv:
            assert isinstance(mv, memoryview)
            assert len(mv) == len(payload)
            assert bytes(mv) == payload
        assert req.get_compiled_grammar() == payload

        # Slot reuse for a new request without grammar must clear descriptor.
        plain_params = SamplingParams()
        plain_params.init(tokenizer=None, max_new_tokens=8)
        req.init(2, [4, 5], plain_params, None)
        assert req.compiled_grammar_byte_len == 0
        assert req.get_compiled_grammar_key() is None
        with req.open_compiled_grammar_buffer() as mv:
            assert mv is None
    finally:
        try:
            shm = ServiceSharedMemory(name="shm_grammar_7", create=False)
            shm.close()
            shm.unlink()
        except FileNotFoundError:
            pass
        get_unique_server_name.cache_clear()


def test_state_factory_cache_hit_skips_shm_and_respects_replay_threshold():
    factory = OutputConstraintStateFactory(tokenizer=None, vocab_size=32, eos_ids=[1])
    payload = b'{"grammar":"abc"}'
    key = (len(payload), hashlib.blake2b(payload, digest_size=16).digest())

    deser_calls = []

    def fake_deser(buf):
        deser_calls.append(bytes(buf))
        return f"grammar_obj:{len(buf)}"

    factory._deserialize = fake_deser
    # Warm the cache once.
    g = factory.get_grammar.get_or_load(key, lambda: fake_deser(payload))
    assert g == f"grammar_obj:{len(payload)}"
    assert len(deser_calls) == 1

    # Mock ConstraintState.from_grammar to verify per-request independent states & token replay.
    commits = []

    class _FakeState:
        def __init__(self, grammar):
            self.grammar = grammar
            self.error = None

        def commit(self, tok):
            commits.append(tok)

    def _forbid_shm(*_a, **_k):
        raise AssertionError("Cache hit must NEVER open SHM or copy bytes(shm.buf)!")

    shm_req = SimpleNamespace(
        input_len=100,
        get_compiled_grammar_key=lambda: key,
        open_compiled_grammar_buffer=_forbid_shm,
        get_compiled_grammar=_forbid_shm,
        shm_prompt_ids=SimpleNamespace(arr=list(range(100))),
    )

    with patch.object(ConstraintState, "from_grammar", side_effect=lambda gr, _cp: _FakeState(gr)):
        # Short replay (prev_out_len=4 <= 64): synchronous fast path, zero SHM open!
        sp_short = SimpleNamespace(
            shm_param=SimpleNamespace(constraint_out_params=_make_constraint_params(True, True, prev_out_len=4))
        )
        state, fut = factory.submit_create_state(shm_req, sp_short)
        assert fut is None
        assert state is not None
        assert state.grammar == g
        assert commits == [96, 97, 98, 99]

        # Long replay (prev_out_len=80 > 64): offloaded to executor, still zero SHM open!
        commits.clear()
        sp_long = SimpleNamespace(
            shm_param=SimpleNamespace(constraint_out_params=_make_constraint_params(True, True, prev_out_len=80))
        )
        state2, fut2 = factory.submit_create_state(shm_req, sp_long)
        assert state2 is None
        assert fut2 is not None
        res2 = fut2.result(timeout=5.0)
        assert res2.grammar == g
        assert len(commits) == 80
        assert res2 is not state

    assert len(deser_calls) == 1
    if factory._executor is not None:
        factory._executor.shutdown(wait=True)


def test_digest_cache_single_flight_dedup_and_error_recovery():
    started = threading.Event()
    release = threading.Event()
    calls = []

    def slow_loader():
        calls.append("run")
        started.set()
        release.wait(timeout=5.0)
        return "compiled_once"

    cache = _DigestGrammarCache(lambda b: b, maxsize=8)
    key = (16, b"0123456789abcdef")
    results = []

    def worker():
        results.append(cache.get_or_load(key, slow_loader))

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    assert started.wait(timeout=5.0)
    t2.start()
    time.sleep(0.03)
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert results == ["compiled_once", "compiled_once"]
    assert len(calls) == 1
    info = cache.cache_info()
    assert info.misses == 1
    assert info.hits == 1

    # Error in loader must propagate to all waiters AND clear _inflight so retry succeeds.
    err_key = (8, b"fedcba9876543210")
    started2 = threading.Event()
    release2 = threading.Event()
    errors = []

    def failing_loader():
        started2.set()
        release2.wait(timeout=5.0)
        raise RuntimeError("bad json")

    def err_worker():
        try:
            cache.get_or_load(err_key, failing_loader)
        except RuntimeError as exc:
            errors.append(str(exc))

    et1 = threading.Thread(target=err_worker)
    et2 = threading.Thread(target=err_worker)
    et1.start()
    assert started2.wait(timeout=5.0)
    et2.start()
    time.sleep(0.03)
    release2.set()
    et1.join(timeout=5.0)
    et2.join(timeout=5.0)

    assert errors == ["bad json", "bad json"]
    assert err_key not in cache._inflight
    assert cache.get_or_load(err_key, lambda: "recovered") == "recovered"


def test_deserialize_rejects_truncated_utf8():
    factory = OutputConstraintStateFactory(tokenizer=None, vocab_size=32, eos_ids=[1])
    fake_xgr = SimpleNamespace(
        CompiledGrammar=SimpleNamespace(deserialize_json=lambda text, _ti: f"ok:{text}")
    )
    with patch.dict("sys.modules", {"xgrammar": fake_xgr}):
        # Valid UTF-8 memoryview succeeds without copying.
        mv_ok = memoryview(b'{"a":"\xe4\xb8\xad"}')
        assert factory._deserialize(mv_ok) == '{"a":"中"}' or factory._deserialize(mv_ok) == 'ok:{"a":"中"}'
        mv_ok.release()

        # Incomplete trailing multi-byte UTF-8 sequence must raise UnicodeDecodeError (final=True).
        mv_bad = memoryview(b'{"a":"\xe4\xb8"}')
        try:
            with pytest.raises(UnicodeDecodeError):
                factory._deserialize(mv_bad)
        finally:
            mv_bad.release()


def test_http_grammar_digest_cache_and_cancellation_cleanup():
    async def run():
        mgr = object.__new__(HttpServerManager)
        mgr._grammar_digest_cache = {}
        mgr._grammar_digest_cache = __import__("collections").OrderedDict()

        sp = SamplingParams()
        sp.init(tokenizer=None, max_new_tokens=4, guided_json='{"type":"object"}')
        payload = b'{"x":1}' * 200
        d1 = await mgr._get_compiled_grammar_digest(sp, payload)
        d2 = await mgr._get_compiled_grammar_digest(sp, payload)
        assert d1 == d2 == hashlib.blake2b(payload, digest_size=16).digest()
        assert len(mgr._grammar_digest_cache) == 1

        # Test cancellation safety: _release_unregistered_shm_reqs waits for in-flight writer before freeing slots.
        events = []
        writer_gate = threading.Event()

        def slow_writer():
            time.sleep(0.05)
            writer_gate.set()
            events.append("writer_done")

        mgr.shm_req_manager = SimpleNamespace(
            async_put_back_req_obj=AsyncMock(side_effect=lambda obj: events.append(f"put_back:{obj}")),
            async_release_req_index=AsyncMock(side_effect=lambda idx: events.append(f"release:{idx}")),
        )
        task = asyncio.create_task(asyncio.to_thread(slow_writer))
        await mgr._release_unregistered_shm_reqs([10, 11], ["req_a"], grammar_write_task=task)
        assert writer_gate.is_set()
        assert events == ["writer_done", "put_back:req_a", "release:10", "release:11"]

    asyncio.run(run())
