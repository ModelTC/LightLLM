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


def test_off_gil_tvm_ffi_bridge_skips_utf8_decode_and_cleans_up_handles():
    import ctypes
    from lightllm.server.router.model_infer.structured_output import state_factory as sf

    events = []
    fake_str_ptr = 0x11110000
    fake_cg_ptr = 0x22220000
    fake_err_ptr = 0x33330000
    fake_tok_ptr = 0x44440000
    fake_fn_ptr = 0x55550000

    class _FakeCompiledGrammar:
        @staticmethod
        def deserialize_json(text, ti):
            raise AssertionError("Python str deserialize_json must not be called on off-GIL path")

        @classmethod
        def _create_from_handle(cls, handle):
            return ("wrapped_cg", handle)

    fake_xgr = SimpleNamespace(CompiledGrammar=_FakeCompiledGrammar)

    class _FakeTokHandle:
        __tvm_ffi_type_info__ = SimpleNamespace(type_index=99)

        def __chandle__(self):
            return fake_tok_ptr

    fake_tok_info = SimpleNamespace(_handle=_FakeTokHandle())
    fake_deser_fn = SimpleNamespace(__chandle__=lambda: fake_fn_ptr)

    class _FakeLib:
        def __init__(self, fail_call=False):
            self.fail_call = fail_call

        def TVMFFIStringFromByteArray(self, ba_ptr, out_ptr):
            ba = ctypes.cast(ba_ptr, ctypes.POINTER(sf._TVMFFIByteArray)).contents
            out = ctypes.cast(out_ptr, ctypes.POINTER(sf._TVMFFIAny)).contents
            events.append(("str_from_ba", ba.size))
            out.type_index = 65
            out.zero_padding = 0
            out.value.v_ptr = fake_str_ptr
            return 0

        def TVMFFIFunctionCall(self, fn_handle, args, num_args, res_ptr):
            events.append(("func_call", fn_handle, num_args, args[0].type_index, args[1].type_index, args[1].value.v_ptr))
            if self.fail_call:
                return -1
            res = ctypes.cast(res_ptr, ctypes.POINTER(sf._TVMFFIAny)).contents
            res.type_index = 101
            res.zero_padding = 0
            res.value.v_ptr = fake_cg_ptr
            return 0

        def TVMFFIObjectDecRef(self, ptr):
            events.append(("decref", ptr))
            return 0

        def TVMFFIErrorMoveFromRaised(self, err_ptr_ref):
            err_ptr = ctypes.cast(err_ptr_ref, ctypes.POINTER(ctypes.c_void_p))
            err_ptr.contents.value = fake_err_ptr

    def _fake_adopt(ptr, type_idx):
        events.append(("adopt", ptr, type_idx))
        if type_idx == sf._TVM_FFI_ERROR_TYPE_INDEX:
            return SimpleNamespace(py_error=lambda: ValueError("invalid json grammar"))
        return (ptr, type_idx)

    # 1. Happy path: payload >= threshold uses off-GIL bridge, skips codecs.utf_8_decode, and decrefs temp string.
    bridge_ok = sf._TvmFfiOffGilGrammarBridge(
        lib=_FakeLib(fail_call=False),
        adopt_fn=_fake_adopt,
        deser_fn=fake_deser_fn,
        compiled_grammar_cls=_FakeCompiledGrammar,
        orig_deserialize_json=_FakeCompiledGrammar.deserialize_json,
    )
    factory = OutputConstraintStateFactory(tokenizer=None, vocab_size=32, eos_ids=[1])
    factory.tokenizer_info = fake_tok_info
    factory._off_gil_deser_threshold_bytes = 8

    payload = memoryview(b'{"compiled":"ok"}')
    try:
        with (
            patch.dict("sys.modules", {"xgrammar": fake_xgr}),
            patch.object(sf, "_get_tvm_ffi_grammar_bridge", return_value=bridge_ok),
            patch.object(sf.codecs, "utf_8_decode", side_effect=AssertionError("must not call utf_8_decode")),
        ):
            res = factory._deserialize(payload)
    finally:
        payload.release()

    assert res == ("wrapped_cg", (fake_cg_ptr, 101))
    assert events == [
        ("str_from_ba", 17),
        ("func_call", fake_fn_ptr, 2, 65, 99, fake_tok_ptr),
        ("decref", fake_str_ptr),
        ("adopt", fake_cg_ptr, 101),
    ]

    # 2. Error path: TVMFFIFunctionCall failure still decrefs temp string AND raises native py_error().
    events.clear()
    bridge_err = sf._TvmFfiOffGilGrammarBridge(
        lib=_FakeLib(fail_call=True),
        adopt_fn=_fake_adopt,
        deser_fn=fake_deser_fn,
        compiled_grammar_cls=_FakeCompiledGrammar,
        orig_deserialize_json=_FakeCompiledGrammar.deserialize_json,
    )
    bad_payload = memoryview(b'{"broken":')
    try:
        with (
            patch.dict("sys.modules", {"xgrammar": fake_xgr}),
            patch.object(sf, "_get_tvm_ffi_grammar_bridge", return_value=bridge_err),
        ):
            with pytest.raises(ValueError, match="invalid json grammar"):
                factory._deserialize(bad_payload)
    finally:
        bad_payload.release()

    assert ("decref", fake_str_ptr) in events
    assert ("adopt", fake_err_ptr, sf._TVM_FFI_ERROR_TYPE_INDEX) in events

    # 3. Small payload (< threshold) falls back to standard UTF-8 decode path.
    factory._off_gil_deser_threshold_bytes = 1024
    fallback_xgr = SimpleNamespace(
        CompiledGrammar=SimpleNamespace(deserialize_json=lambda text, _ti: f"fallback:{text}")
    )
    with (
        patch.dict("sys.modules", {"xgrammar": fallback_xgr}),
        patch.object(sf, "_get_tvm_ffi_grammar_bridge", return_value=bridge_ok),
    ):
        assert factory._deserialize(b'{"a":1}') == 'fallback:{"a":1}'

    # 4. UTF-8 parity: malformed UTF-8 (0xff or truncated multi-byte) is rejected identically above threshold.
    factory._off_gil_deser_threshold_bytes = 8
    events.clear()
    with (
        patch.dict("sys.modules", {"xgrammar": fake_xgr}),
        patch.object(sf, "_get_tvm_ffi_grammar_bridge", return_value=bridge_ok),
    ):
        with pytest.raises(UnicodeDecodeError):
            factory._deserialize(b'{"a":"' + b"x" * 16 + b'\xff"}')
        with pytest.raises(UnicodeDecodeError):
            factory._deserialize(b'{"a":"' + b"x" * 16 + b'\xe4\xb8')
        # Valid multi-byte UTF-8 across chunk boundary succeeds on off-GIL path.
        events.clear()
        res_utf8 = factory._deserialize(b'{"a":"\xe4\xb8\xad","b":"ok"}')
        assert res_utf8 == ("wrapped_cg", (fake_cg_ptr, 101))
        assert ("decref", fake_str_ptr) in events

    # 5. Fault injection: if error adoption raises, err_ptr is still decref'd without leaking.
    events.clear()

    def _failing_adopt(ptr, type_idx):
        events.append(("adopt_fail", ptr, type_idx))
        raise RuntimeError("adopt boom")

    bridge_adopt_err = sf._TvmFfiOffGilGrammarBridge(
        lib=_FakeLib(fail_call=True),
        adopt_fn=_failing_adopt,
        deser_fn=fake_deser_fn,
        compiled_grammar_cls=_FakeCompiledGrammar,
        orig_deserialize_json=_FakeCompiledGrammar.deserialize_json,
    )
    with (
        patch.dict("sys.modules", {"xgrammar": fake_xgr}),
        patch.object(sf, "_get_tvm_ffi_grammar_bridge", return_value=bridge_adopt_err),
    ):
        with pytest.raises(RuntimeError, match="adopt boom"):
            factory._deserialize(b'{"broken":"json"}')
    assert ("decref", fake_str_ptr) in events
    assert ("decref", fake_err_ptr) in events

    # 6. Real SharedMemory malformed-UTF-8 test: must raise UnicodeDecodeError (never BufferError on shm.close()).
    from multiprocessing.shared_memory import SharedMemory

    bad_shm_bytes = b'{"a":"' + b"x" * 16 + b"\xff\"}"
    shm = SharedMemory(create=True, size=len(bad_shm_bytes))
    try:
        shm.buf[: len(bad_shm_bytes)] = bad_shm_bytes
        with (
            patch.dict("sys.modules", {"xgrammar": fake_xgr}),
            patch.object(sf, "_get_tvm_ffi_grammar_bridge", return_value=bridge_ok),
        ):
            with pytest.raises(UnicodeDecodeError):
                mv = memoryview(shm.buf)[: len(bad_shm_bytes)]
                try:
                    factory._deserialize(mv)
                finally:
                    mv.release()
        # Must close cleanly without BufferError: cannot close exported pointers exist.
        shm.close()
    finally:
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
