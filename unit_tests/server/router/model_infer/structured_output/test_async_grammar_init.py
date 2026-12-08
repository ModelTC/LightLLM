import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lightllm.server.router.model_infer.infer_batch import InferReq, g_infer_context
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
from lightllm.server.router.model_infer.structured_output.state import ConstraintState
from lightllm.server.router.model_infer.structured_output.state_factory import (
    OutputConstraintStateFactory,
    _DigestGrammarCache,
)


def _make_fake_constraint_params(has_constraint=True, has_grammar=True, prev_out_len=0):
    return SimpleNamespace(
        has_constraint=lambda: has_constraint,
        has_grammar_constraint=lambda: has_grammar,
        pd_previous_output_len=prev_out_len,
        guided_reasoning_end=SimpleNamespace(to_list=lambda: []),
        thinking_token_budget=-1,
    )


class TestAsyncGrammarInit(unittest.TestCase):
    def test_digest_grammar_cache_dedups_evicts_and_drops_raw_payload(self):
        calls = []

        def fake_deser(payload: bytes):
            calls.append(len(payload))
            return f"compiled:{len(payload)}:{payload[:4].decode()}"

        cache = _DigestGrammarCache(fake_deser, maxsize=2)
        p1 = b"aaaa" + b"x" * 100
        p1_copy = bytes(p1)
        p2 = b"bbbb" + b"y" * 100
        p3 = b"cccc" + b"z" * 100

        g1 = cache(p1)
        g1_hit = cache(p1_copy)
        self.assertEqual(g1, g1_hit)
        self.assertEqual(len(calls), 1)
        info = cache.cache_info()
        self.assertEqual((info.hits, info.misses, info.maxsize, info.currsize), (1, 1, 2, 1))

        # Cache key must be (len, digest), NOT the raw payload bytes object.
        for k in cache._cache.keys():
            self.assertEqual(k[0], len(p1))
            self.assertEqual(len(k[1]), 16)

        # LRU eviction at maxsize=2.
        cache(p2)
        cache(p1)  # touch p1 so p2 becomes LRU
        cache(p3)  # evicts p2
        self.assertEqual(cache.cache_info().currsize, 2)
        cache(p1)  # still cached
        self.assertEqual(len(calls), 3)

        cache.cache_clear()
        self.assertEqual(cache.cache_info().currsize, 0)

    def test_submit_create_state_nonblocking_and_filter_not_ready_reqs(self):
        release = threading.Event()
        started = threading.Event()

        factory = OutputConstraintStateFactory(tokenizer=None, vocab_size=32, eos_ids=[1])
        expected_state = ConstraintState(matcher=None, in_reasoning=False, error=None)

        def slow_create_state(_shm_req, _sampling_params):
            started.set()
            release.wait(timeout=5.0)
            return expected_state

        factory.create_state = slow_create_state
        shm_req = SimpleNamespace(input_len=10)
        sampling_params = SimpleNamespace(
            shm_param=SimpleNamespace(constraint_out_params=_make_fake_constraint_params(True, True))
        )

        t0 = time.perf_counter()
        state, fut = factory.submit_create_state(shm_req, sampling_params)
        submit_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNone(state)
        self.assertIsNotNone(fut)
        self.assertLess(submit_ms, 50.0)
        self.assertTrue(started.wait(timeout=5.0))

        # Build two minimal InferReq instances: req_slow (grammar loading) and req_fast (ready).
        req_slow = object.__new__(InferReq)
        req_slow.output_constraint = None
        req_slow._output_constraint_future = fut

        req_fast = object.__new__(InferReq)
        req_fast.output_constraint = None
        req_fast._output_constraint_future = None

        backend = object.__new__(ModeBackend)
        backend.args = SimpleNamespace(enable_cpu_cache=False)

        with patch.object(g_infer_context, "requests_mapping", {1: req_slow, 2: req_fast}):
            # While slow grammar is still deserializing, only req_fast is ready.
            ready = ModeBackend._filter_not_ready_reqs(backend, [1, 2])
            self.assertEqual(ready, [req_fast])
            self.assertIsNone(req_slow.output_constraint)

            # Release background deserializer; once done, req_slow becomes ready with state attached.
            release.set()
            fut.result(timeout=5.0)
            ready_after = ModeBackend._filter_not_ready_reqs(backend, [1, 2])
            self.assertEqual(ready_after, [req_slow, req_fast])
            self.assertIs(req_slow.output_constraint, expected_state)
            self.assertIsNone(req_slow._output_constraint_future)

        if factory._executor is not None:
            factory._executor.shutdown(wait=True)

    def test_submit_create_state_sync_fast_paths(self):
        factory = OutputConstraintStateFactory(tokenizer=None, vocab_size=32, eos_ids=[1])

        # 1) No constraint -> (None, None)
        sp_none = SimpleNamespace(
            shm_param=SimpleNamespace(constraint_out_params=_make_fake_constraint_params(False, False))
        )
        self.assertEqual(factory.submit_create_state(SimpleNamespace(), sp_none), (None, None))

        # 2) Thinking-budget-only (has_constraint=True, has_grammar=False) -> sync (state, None)
        budget_state = ConstraintState(matcher=None, in_reasoning=True, error=None)
        factory.create_state = lambda *_a: budget_state
        sp_budget = SimpleNamespace(
            shm_param=SimpleNamespace(constraint_out_params=_make_fake_constraint_params(True, False))
        )
        self.assertEqual(factory.submit_create_state(SimpleNamespace(), sp_budget), (budget_state, None))

        # 3) LIGHTLLM_ASYNC_GRAMMAR_INIT=0 -> sync (state, None) even for grammar constraint
        with patch.dict(os.environ, {"LIGHTLLM_ASYNC_GRAMMAR_INIT": "0"}):
            sync_factory = OutputConstraintStateFactory(tokenizer=None, vocab_size=32, eos_ids=[1])
            sync_factory.create_state = lambda *_a: budget_state
            sp_gram = SimpleNamespace(
                shm_param=SimpleNamespace(constraint_out_params=_make_fake_constraint_params(True, True))
            )
            self.assertEqual(sync_factory.submit_create_state(SimpleNamespace(), sp_gram), (budget_state, None))

    def test_real_xgrammar_async_deserialization_end_to_end(self):
        import xgrammar as xgr

        tok_info = xgr.TokenizerInfo([bytes([i]) for i in range(256)] + [b"<eos>"], stop_token_ids=[255])
        payload = xgr.GrammarCompiler(tok_info).compile_regex("ab").serialize_json().encode("utf-8")

        factory = OutputConstraintStateFactory(tokenizer=None, vocab_size=257, eos_ids=[255])
        factory.tokenizer_info = tok_info

        shm_req = SimpleNamespace(
            input_len=4,
            get_compiled_grammar=lambda: payload,
            shm_prompt_ids=SimpleNamespace(arr=[0, 1, 2, 3]),
        )
        sp = SimpleNamespace(
            shm_param=SimpleNamespace(constraint_out_params=_make_fake_constraint_params(True, True, prev_out_len=0))
        )
        state, fut = factory.submit_create_state(shm_req, sp)
        self.assertIsNone(state)
        self.assertIsNotNone(fut)
        res = fut.result(timeout=5.0)
        self.assertIsNone(res.error)
        self.assertIsNotNone(res.matcher)
        self.assertTrue(res.matcher.accept_token(ord("a")))
        self.assertTrue(res.matcher.accept_token(ord("b")))
        self.assertTrue(res.matcher.accept_token(255))
        self.assertEqual(factory.get_grammar.cache_info().currsize, 1)

        if factory._executor is not None:
            factory._executor.shutdown(wait=True)

    def test_pd_decode_defers_first_gen_token_until_async_grammar_ready_and_commits(self):
        from concurrent.futures import Future
        from unittest.mock import MagicMock
        import torch

        from lightllm.server.pd_io_struct import PDChunckedTransTaskRet

        committed = []

        class _FakeConstraint:
            error = None

            def commit(self, tok_id):
                committed.append(tok_id)

            def is_terminated(self):
                return False

        fut = Future()
        req = object.__new__(InferReq)
        req.req_id = 42
        req.req_idx = 0
        req.cur_output_len = 0
        req.pd_task_num = 1
        req.pd_task_success_num = 0
        req.pd_task_failed_num = 0
        req.output_constraint = None
        req._output_constraint_future = fut

        req_to_next_token_ids = torch.zeros((2, 1), dtype=torch.int64)
        backend = object.__new__(ModeBackend)
        backend.is_pd_decode_mode = True
        backend.is_master_in_dp = True
        backend.eos_id = [1]
        backend.args = SimpleNamespace(enable_cpu_cache=False)
        backend.model = SimpleNamespace(
            req_manager=SimpleNamespace(
                req_sampling_params_manager=SimpleNamespace(req_to_next_token_ids=req_to_next_token_ids)
            )
        )
        ret = PDChunckedTransTaskRet(
            request_id=42,
            start_kv_index=0,
            end_kv_index=256,
            has_error=False,
            first_gen_token_id=1234,
            first_gen_token_logprob=-0.5,
        )
        backend.shm_pd_trans_io_buffer = SimpleNamespace(read_obj=lambda: [ret], sub_state=lambda: None)

        published = []

        def fake_handle(self_pack, **kwargs):
            # Verify output_constraint is already attached when handle() runs and commit() is invoked!
            published.append((kwargs["next_token_id"], self_pack.req_obj.output_constraint))
            self_pack.req_obj.output_constraint.commit(kwargs["next_token_id"])

        with patch.object(g_infer_context, "requests_mapping", {42: req}), \
             patch("lightllm.server.router.model_infer.mode_backend.base_backend.InferReqUpdatePack.handle", new=fake_handle):
            # 1) NIXL KV transfer finishes while async grammar future is STILL running:
            #    first_gen_token_id must be buffered, NOT published yet!
            backend._read_pd_trans_io_buffer_and_update_req_status()
            self.assertEqual(req.pd_task_success_num, 1)
            self.assertEqual(req.cur_output_len, 0)
            self.assertEqual(published, [])
            self.assertEqual(committed, [])
            self.assertEqual(req._pending_first_gen_token, (1234, -0.5))
            self.assertEqual(ModeBackend._filter_not_ready_reqs(backend, [42]), [])

            # 2) Async grammar future finishes: _filter_not_ready_reqs attaches output_constraint
            #    and immediately publishes first_gen_token_id WITH constraint.commit(1234)!
            constraint = _FakeConstraint()
            fut.set_result(constraint)
            ready = ModeBackend._filter_not_ready_reqs(backend, [42])
            self.assertEqual(ready, [req])
            self.assertIs(req.output_constraint, constraint)
            self.assertEqual(req.cur_output_len, 1)
            self.assertIsNone(req._pending_first_gen_token)
            self.assertEqual(int(req_to_next_token_ids[0, 0].item()), 1234)
            self.assertEqual(published, [(1234, constraint)])
            self.assertEqual(committed, [1234])


if __name__ == "__main__":
    unittest.main()
