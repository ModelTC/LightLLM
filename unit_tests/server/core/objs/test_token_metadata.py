import asyncio
import base64
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import pytest

from lightllm.server.core.objs import token_metadata
from lightllm.server.core.objs.req import Req
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.core.objs.token_metadata import ReqFinalTokenMetadata
from lightllm.server.router.model_infer import infer_req_ext
from lightllm.server.router.model_infer.infer_req_ext import FinalTokenMetadataExt
from lightllm.utils import shm_utils
from lightllm.utils.envs_utils import get_env_start_args, get_unique_server_name


@pytest.fixture(autouse=True)
def enable_prompt_logprobs_start_args(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(
        "LIGHTLLM_START_ARGS",
        json.dumps(vars(StartArgs(enable_prompt_logprobs=True))),
    )
    get_env_start_args.cache_clear()
    yield
    get_env_start_args.cache_clear()


class _FakeShmHandle:
    def __init__(self, store: Dict[str, bytearray], name: str, data: bytearray) -> None:
        self._store = store
        self.name = name
        self.buf = memoryview(data)
        self.size = len(data)
        self.closed = False

    def close(self) -> None:
        if not self.closed:
            self.buf.release()
            self.closed = True

    def unlink(self) -> None:
        if self.name not in self._store:
            raise FileNotFoundError(self.name)
        del self._store[self.name]


@pytest.fixture
def fake_token_metadata_shm(
    monkeypatch: pytest.MonkeyPatch,
) -> Tuple[Dict[str, bytearray], List[_FakeShmHandle], List[Tuple[str, str]]]:
    store: Dict[str, bytearray] = {}
    handles: List[_FakeShmHandle] = []
    ops: List[Tuple[str, str]] = []

    def fake_create_or_link_shm(
        name: str,
        expected_size: int,
        force_mode: Optional[str] = None,
        init_fn: Optional[Callable[[_FakeShmHandle], None]] = None,
    ) -> _FakeShmHandle:
        ops.append((str(force_mode), name))
        if force_mode == "create":
            data = bytearray(expected_size)
            store[name] = data
            handle = _FakeShmHandle(store=store, name=name, data=data)
            if init_fn is not None:
                init_fn(handle)
            handles.append(handle)
            return handle
        if force_mode == "link":
            if name not in store:
                raise FileNotFoundError(name)
            data = store[name]
            if expected_size != -1 and len(data) != expected_size:
                raise ValueError(f"size mismatch: expected {expected_size}, got {len(data)}")
            handle = _FakeShmHandle(store=store, name=name, data=data)
            handles.append(handle)
            return handle
        raise AssertionError(f"Unexpected force_mode={force_mode}")

    def fake_unlink_shm(name: str) -> None:
        ops.append(("unlink", name))
        store.pop(name, None)

    monkeypatch.setattr(token_metadata, "create_or_link_shm", fake_create_or_link_shm)
    monkeypatch.setattr(token_metadata, "unlink_shm", fake_unlink_shm)
    return store, handles, ops


def _make_req(
    req_cls: Type[Req],
    request_id: int,
    index_in_shm_mem: int,
    prompt_ids: List[int],
    prompt_logprobs: int,
) -> Req:
    req = req_cls()
    req.index_in_shm_mem = index_in_shm_mem
    req.init(
        request_id=request_id,
        prompt_ids=np.array(prompt_ids, dtype=np.int64),
        sample_param={"max_new_tokens": 1, "prompt_logprobs": prompt_logprobs},
        tokenizer=None,
    )
    return req


def test_save_empty_unlinks_stale_shm_for_reused_slot(local_req_memory: Type[Req], fake_token_metadata_shm):
    store, handles, _ = fake_token_metadata_shm
    req_a = _make_req(
        req_cls=local_req_memory, request_id=8, index_in_shm_mem=0, prompt_ids=[10, 11, 12], prompt_logprobs=2
    )
    req_b = _make_req(
        req_cls=local_req_memory, request_id=16, index_in_shm_mem=0, prompt_ids=[20, 21, 22], prompt_logprobs=2
    )

    ReqFinalTokenMetadata(req=req_a).save(
        prompt_top_token_ids=np.array([[100, 101], [200, 201]], dtype=np.int64),
        prompt_top_logprobs=np.array([[-0.1, -0.2], [-0.3, -0.4]], dtype=np.float32),
        routed_experts=np.array([[1, 2], [3, 4]], dtype=np.int32),
    )
    assert "shm_final_token_metadata_0" in store

    # Slot 0 is recycled to req_b, which has no metadata to emit (e.g. aborted mid-prefill).
    ReqFinalTokenMetadata(req=req_b).save(
        prompt_top_token_ids=None,
        prompt_top_logprobs=None,
        routed_experts=None,
    )
    assert "shm_final_token_metadata_0" not in store

    metadata = ReqFinalTokenMetadata(req=req_b).read()
    assert metadata["prompt_token_ids"] == [20, 21, 22]
    assert metadata["prompt_logprobs"] == [None, {}, {}]
    assert metadata["routed_experts"] is None
    assert all(handle.closed for handle in handles)


def test_read_rejects_and_unlinks_stale_shm_when_reused_slot_skips_save(
    local_req_memory: Type[Req], fake_token_metadata_shm
):
    store, handles, _ = fake_token_metadata_shm
    req_a = _make_req(
        req_cls=local_req_memory, request_id=8, index_in_shm_mem=0, prompt_ids=[10, 11, 12], prompt_logprobs=2
    )
    req_b = _make_req(
        req_cls=local_req_memory, request_id=16, index_in_shm_mem=0, prompt_ids=[30, 31, 32], prompt_logprobs=2
    )

    ReqFinalTokenMetadata(req=req_a).save(
        prompt_top_token_ids=np.array([[100, 101], [200, 201]], dtype=np.int64),
        prompt_top_logprobs=np.array([[-0.1, -0.2], [-0.3, -0.4]], dtype=np.float32),
        routed_experts=np.array([[5, 6], [7, 8]], dtype=np.int32),
    )
    assert "shm_final_token_metadata_0" in store

    # Slot 0 is recycled to req_b, which aborts in the waiting queue before entering Infer (save() never runs).
    metadata = ReqFinalTokenMetadata(req=req_b).read()

    assert metadata["prompt_token_ids"] == [30, 31, 32]
    assert metadata["prompt_logprobs"] == [None, {}, {}]
    assert metadata["routed_experts"] is None
    assert "shm_final_token_metadata_0" not in store
    assert all(handle.closed for handle in handles)


def test_read_rejects_stale_routed_experts_while_preserving_prompt_logprobs_zero(
    local_req_memory: Type[Req], fake_token_metadata_shm
):
    store, handles, _ = fake_token_metadata_shm
    req_a = _make_req(
        req_cls=local_req_memory, request_id=8, index_in_shm_mem=0, prompt_ids=[10, 11, 12], prompt_logprobs=-1
    )
    req_b = _make_req(
        req_cls=local_req_memory, request_id=16, index_in_shm_mem=0, prompt_ids=[40, 41, 42], prompt_logprobs=0
    )
    req_b.shm_logprobs = SimpleNamespace(
        arr=np.array(
            [(0.0, -1), (-0.5, 3), (-1.25, 1)],
            dtype=[("logprob", np.float32), ("rank", np.int32)],
        )
    )

    ReqFinalTokenMetadata(req=req_a).save(routed_experts=np.array([[9, 10]], dtype=np.int32))
    assert "shm_final_token_metadata_0" in store

    metadata = ReqFinalTokenMetadata(req=req_b).read()

    assert metadata["prompt_token_ids"] == [40, 41, 42]
    assert metadata["prompt_logprobs"] == [
        None,
        {41: {"logprob": -0.5, "rank": 3, "decoded_token": None}},
        {42: {"logprob": -1.25, "rank": 1, "decoded_token": None}},
    ]
    assert metadata["routed_experts"] is None
    assert "shm_final_token_metadata_0" not in store
    assert all(handle.closed for handle in handles)


@pytest.mark.parametrize(
    "request_id, raw_payload",
    [
        (
            1,
            {
                "prompt_top_token_ids": np.array([[100]], dtype=np.int64),
                "prompt_top_logprobs": np.array([[-0.1]], dtype=np.float32),
                "routed_experts": np.array([[1]], dtype=np.int32),
            },
        ),
        (
            1,
            {
                "request_id": True,
                "prompt_top_token_ids": np.array([[100]], dtype=np.int64),
                "prompt_top_logprobs": np.array([[-0.1]], dtype=np.float32),
                "routed_experts": np.array([[1]], dtype=np.int32),
            },
        ),
        (
            0,
            {
                "request_id": False,
                "prompt_top_token_ids": np.array([[100]], dtype=np.int64),
                "prompt_top_logprobs": np.array([[-0.1]], dtype=np.float32),
                "routed_experts": np.array([[1]], dtype=np.int32),
            },
        ),
        (
            1,
            {
                "request_id": np.bool_(True),
                "prompt_top_token_ids": np.array([[100]], dtype=np.int64),
                "prompt_top_logprobs": np.array([[-0.1]], dtype=np.float32),
                "routed_experts": np.array([[1]], dtype=np.int32),
            },
        ),
        (
            0,
            {
                "request_id": np.bool_(False),
                "prompt_top_token_ids": np.array([[100]], dtype=np.int64),
                "prompt_top_logprobs": np.array([[-0.1]], dtype=np.float32),
                "routed_experts": np.array([[1]], dtype=np.int32),
            },
        ),
        (
            0,
            {
                "request_id": 0.0,
                "prompt_top_token_ids": np.array([[100]], dtype=np.int64),
                "prompt_top_logprobs": np.array([[-0.1]], dtype=np.float32),
                "routed_experts": np.array([[1]], dtype=np.int32),
            },
        ),
        (
            1,
            {
                "request_id": 1.0,
                "prompt_top_token_ids": np.array([[100]], dtype=np.int64),
                "prompt_top_logprobs": np.array([[-0.1]], dtype=np.float32),
                "routed_experts": np.array([[1]], dtype=np.int32),
            },
        ),
        (
            1,
            {
                "request_id": np.array([1], dtype=np.int64),
                "prompt_top_token_ids": np.array([[100]], dtype=np.int64),
                "prompt_top_logprobs": np.array([[-0.1]], dtype=np.float32),
                "routed_experts": np.array([[1]], dtype=np.int32),
            },
        ),
        (0, ["not", "a", "dict"]),
    ],
)
def test_read_rejects_payload_without_valid_int_request_id(
    local_req_memory: Type[Req], fake_token_metadata_shm, request_id: int, raw_payload: Any
):
    store, handles, _ = fake_token_metadata_shm
    req = _make_req(
        req_cls=local_req_memory, request_id=request_id, index_in_shm_mem=0, prompt_ids=[10, 11], prompt_logprobs=1
    )
    store["shm_final_token_metadata_0"] = bytearray(pickle.dumps(raw_payload, protocol=pickle.HIGHEST_PROTOCOL))

    metadata = ReqFinalTokenMetadata(req=req).read()

    assert metadata["prompt_logprobs"] == [None, {}]
    assert metadata["routed_experts"] is None
    assert "shm_final_token_metadata_0" not in store
    assert all(handle.closed for handle in handles)


@pytest.mark.parametrize("request_id", [0, 8])
def test_save_and_read_roundtrip_matching_request_id(
    local_req_memory: Type[Req], fake_token_metadata_shm, request_id: int
):
    store, handles, _ = fake_token_metadata_shm
    req = _make_req(
        req_cls=local_req_memory, request_id=request_id, index_in_shm_mem=2, prompt_ids=[10, 11, 12], prompt_logprobs=2
    )
    routed = np.array([[1, 2], [3, 4]], dtype=np.int32)

    ReqFinalTokenMetadata(req=req).save(
        prompt_top_token_ids=np.array([[100, 101], [200, 201]], dtype=np.int64),
        prompt_top_logprobs=np.array([[-0.25, -0.5], [-0.75, -1.0]], dtype=np.float32),
        routed_experts=routed,
    )
    assert "shm_final_token_metadata_2" in store

    metadata = ReqFinalTokenMetadata(req=req).read()

    assert metadata["prompt_token_ids"] == [10, 11, 12]
    assert metadata["prompt_logprobs"] == [
        None,
        {
            100: {"logprob": -0.25, "rank": 1, "decoded_token": None},
            101: {"logprob": -0.5, "rank": 2, "decoded_token": None},
        },
        {
            200: {"logprob": -0.75, "rank": 1, "decoded_token": None},
            201: {"logprob": -1.0, "rank": 2, "decoded_token": None},
        },
    ]
    assert metadata["routed_experts"] is not None
    assert metadata["routed_experts"]["shape"] == [2, 2]
    assert metadata["routed_experts"]["dtype"] == "int32"
    decoded = np.frombuffer(base64.b64decode(metadata["routed_experts"]["data"]), dtype=np.int32).reshape(2, 2)
    np.testing.assert_array_equal(decoded, routed)
    assert "shm_final_token_metadata_2" not in store
    assert all(handle.closed for handle in handles)


def test_save_empty_noop_when_no_stale_shm_exists(local_req_memory: Type[Req], fake_token_metadata_shm):
    store, handles, ops = fake_token_metadata_shm
    req = _make_req(req_cls=local_req_memory, request_id=8, index_in_shm_mem=3, prompt_ids=[10, 11], prompt_logprobs=1)

    ReqFinalTokenMetadata(req=req).save(prompt_top_token_ids=None, prompt_top_logprobs=None, routed_experts=None)

    assert store == {}
    assert handles == []
    assert ops == [("unlink", "shm_final_token_metadata_3")]


def test_save_partial_prompt_logprobs_raises_without_leaking_stale_shm(
    local_req_memory: Type[Req], fake_token_metadata_shm
):
    store, handles, _ = fake_token_metadata_shm
    req_a = _make_req(
        req_cls=local_req_memory, request_id=8, index_in_shm_mem=4, prompt_ids=[10, 11], prompt_logprobs=1
    )
    req_b = _make_req(
        req_cls=local_req_memory, request_id=16, index_in_shm_mem=4, prompt_ids=[20, 21], prompt_logprobs=1
    )
    ReqFinalTokenMetadata(req=req_a).save(
        prompt_top_token_ids=np.array([[100]], dtype=np.int64),
        prompt_top_logprobs=np.array([[-0.1]], dtype=np.float32),
    )

    with pytest.raises(ValueError, match="prompt_top_token_ids and prompt_top_logprobs must be set together"):
        ReqFinalTokenMetadata(req=req_b).save(prompt_top_token_ids=np.array([[200]], dtype=np.int64))

    metadata = ReqFinalTokenMetadata(req=req_b).read()
    assert metadata["prompt_logprobs"] == [None, {}]
    assert metadata["routed_experts"] is None
    assert "shm_final_token_metadata_4" not in store
    assert all(handle.closed for handle in handles)


def test_merge_final_token_metadata_end_to_end_reused_slot(local_req_memory: Type[Req], fake_token_metadata_shm):
    store, handles, _ = fake_token_metadata_shm
    req_a = _make_req(
        req_cls=local_req_memory, request_id=8, index_in_shm_mem=0, prompt_ids=[10, 11, 12], prompt_logprobs=2
    )
    ReqFinalTokenMetadata(req=req_a).save(
        prompt_top_token_ids=np.array([[100, 101], [200, 201]], dtype=np.int64),
        prompt_top_logprobs=np.array([[-0.1, -0.2], [-0.3, -0.4]], dtype=np.float32),
        routed_experts=np.array([[1, 2]], dtype=np.int32),
    )

    # Waiting-queue abort on reused slot 0: save() never runs, shm_infer_released=True is set by router.
    req_b = _make_req(
        req_cls=local_req_memory, request_id=16, index_in_shm_mem=0, prompt_ids=[20, 21, 22], prompt_logprobs=2
    )
    req_b.shm_infer_released = True
    http_metadata_b: Dict[str, Any] = {}
    asyncio.run(
        req_b.merge_final_token_metadata(
            metadata=http_metadata_b,
            tokenizer=None,
            enable_return_routed_experts=True,
        )
    )
    assert http_metadata_b == {
        "prompt_logprobs": [None, {}, {}],
        "prompt_token_ids": [20, 21, 22],
    }
    assert "routed_experts" not in http_metadata_b
    assert "shm_final_token_metadata_0" not in store

    # Stale routed_experts on reused slot 0 with prompt_logprobs=0: preserves own shm_logprobs, omits routed_experts.
    ReqFinalTokenMetadata(req=req_a).save(routed_experts=np.array([[7, 8]], dtype=np.int32))
    req_c = _make_req(
        req_cls=local_req_memory, request_id=24, index_in_shm_mem=0, prompt_ids=[30, 31], prompt_logprobs=0
    )
    req_c.shm_logprobs = SimpleNamespace(
        arr=np.array([(0.0, -1), (-0.75, 2)], dtype=[("logprob", np.float32), ("rank", np.int32)])
    )
    req_c.shm_infer_released = True
    http_metadata_c: Dict[str, Any] = {}
    asyncio.run(
        req_c.merge_final_token_metadata(
            metadata=http_metadata_c,
            tokenizer=None,
            enable_return_routed_experts=True,
        )
    )
    assert http_metadata_c == {
        "prompt_logprobs": [None, {31: {"logprob": -0.75, "rank": 2, "decoded_token": None}}],
        "prompt_token_ids": [30, 31],
    }
    assert "routed_experts" not in http_metadata_c
    assert "shm_final_token_metadata_0" not in store
    assert all(handle.closed for handle in handles)


def test_final_token_metadata_ext_dump_skips_shm_when_capture_disabled(
    monkeypatch: pytest.MonkeyPatch, local_req_memory: Type[Req], fake_token_metadata_shm
):
    _, _, ops = fake_token_metadata_shm
    req_shm = _make_req(
        req_cls=local_req_memory, request_id=8, index_in_shm_mem=1, prompt_ids=[10, 11], prompt_logprobs=-1
    )
    flushed: List[bool] = []
    infer_req = SimpleNamespace(
        shm_req=req_shm,
        prompt_selected_logprobs=SimpleNamespace(flush=lambda: flushed.append(True)),
    )
    monkeypatch.setattr(infer_req_ext.PromptLogprobsCaptureManager, "get_instance", classmethod(lambda cls: None))
    monkeypatch.setattr(infer_req_ext.MoeRouteInfoManager, "get_instance", classmethod(lambda cls: None))

    FinalTokenMetadataExt(req=infer_req).dump()

    assert flushed == [True]
    assert ops == []


def test_final_token_metadata_ext_dump_unlinks_stale_shm_on_mid_prefill_abort(
    monkeypatch: pytest.MonkeyPatch, local_req_memory: Type[Req], fake_token_metadata_shm
):
    store, _, _ = fake_token_metadata_shm
    req_a = _make_req(
        req_cls=local_req_memory, request_id=8, index_in_shm_mem=1, prompt_ids=[10, 11, 12], prompt_logprobs=2
    )
    ReqFinalTokenMetadata(req=req_a).save(
        prompt_top_token_ids=np.array([[100, 101], [200, 201]], dtype=np.int64),
        prompt_top_logprobs=np.array([[-0.1, -0.2], [-0.3, -0.4]], dtype=np.float32),
    )
    assert "shm_final_token_metadata_1" in store

    req_b = _make_req(
        req_cls=local_req_memory, request_id=16, index_in_shm_mem=1, prompt_ids=[20, 21, 22], prompt_logprobs=2
    )
    infer_req_b = SimpleNamespace(
        shm_req=req_b,
        cur_kv_len=1,
        cur_output_len=0,
        sampling_param=SimpleNamespace(shm_param=req_b.sample_params),
        prompt_selected_logprobs=SimpleNamespace(flush=lambda: None),
    )
    fake_prompt_mgr = SimpleNamespace(is_buffer_initialized=lambda: True)
    monkeypatch.setattr(
        infer_req_ext.PromptLogprobsCaptureManager, "get_instance", classmethod(lambda cls: fake_prompt_mgr)
    )
    monkeypatch.setattr(infer_req_ext.MoeRouteInfoManager, "get_instance", classmethod(lambda cls: None))

    FinalTokenMetadataExt(req=infer_req_b).dump()

    assert "shm_final_token_metadata_1" not in store


def test_multi_sub_requests_slot_isolation_and_reuse(local_req_memory: Type[Req], fake_token_metadata_shm):
    store, handles, _ = fake_token_metadata_shm
    sub_0 = _make_req(
        req_cls=local_req_memory, request_id=16, index_in_shm_mem=0, prompt_ids=[10, 11], prompt_logprobs=1
    )
    sub_1 = _make_req(
        req_cls=local_req_memory, request_id=17, index_in_shm_mem=1, prompt_ids=[10, 11], prompt_logprobs=1
    )

    ReqFinalTokenMetadata(req=sub_0).save(
        prompt_top_token_ids=np.array([[100]], dtype=np.int64),
        prompt_top_logprobs=np.array([[-0.1]], dtype=np.float32),
    )
    ReqFinalTokenMetadata(req=sub_1).save(
        prompt_top_token_ids=np.array([[200]], dtype=np.int64),
        prompt_top_logprobs=np.array([[-0.2]], dtype=np.float32),
    )

    # sub_0 is read cleanly while sub_1's segment stays orphaned on slot 1 and is later reused by req 24.
    meta_sub_0 = ReqFinalTokenMetadata(req=sub_0).read()
    assert 100 in meta_sub_0["prompt_logprobs"][1]
    assert "shm_final_token_metadata_0" not in store
    assert "shm_final_token_metadata_1" in store

    reused_slot_1 = _make_req(
        req_cls=local_req_memory, request_id=24, index_in_shm_mem=1, prompt_ids=[30, 31], prompt_logprobs=1
    )
    meta_reused = ReqFinalTokenMetadata(req=reused_slot_1).read()
    assert meta_reused["prompt_logprobs"] == [None, {}]
    assert "shm_final_token_metadata_1" not in store
    assert all(handle.closed for handle in handles)


def test_cleanup_resilience_on_close_and_unlink_errors(
    monkeypatch: pytest.MonkeyPatch, local_req_memory: Type[Req], caplog: pytest.LogCaptureFixture
):
    req = _make_req(req_cls=local_req_memory, request_id=8, index_in_shm_mem=5, prompt_ids=[10, 11], prompt_logprobs=1)
    blob = pickle.dumps(
        {
            "request_id": 8,
            "prompt_top_token_ids": np.array([[100]], dtype=np.int64),
            "prompt_top_logprobs": np.array([[-0.25]], dtype=np.float32),
            "routed_experts": None,
        },
        protocol=pickle.HIGHEST_PROTOCOL,
    )

    def _make_stub_linker(factory: Callable[[], Any]) -> Callable[..., Any]:
        def _link(
            name: str,
            expected_size: int,
            force_mode: Optional[str] = None,
            init_fn: Optional[Callable[[Any], None]] = None,
        ) -> Any:
            return factory()

        return _link

    # 1. close() raises BufferError -> unlink() still runs and decoded metadata is preserved.
    unlink_called: List[bool] = []

    class _CloseErrorShm:
        def __init__(self) -> None:
            self.buf = memoryview(bytearray(blob))

        def close(self) -> None:
            raise BufferError("exported pointers exist")

        def unlink(self) -> None:
            unlink_called.append(True)

    monkeypatch.setattr(token_metadata, "create_or_link_shm", _make_stub_linker(factory=_CloseErrorShm))
    metadata = ReqFinalTokenMetadata(req=req).read()
    assert unlink_called == [True]
    assert metadata["prompt_logprobs"][1][100]["logprob"] == -0.25

    # 2. unlink() raises FileNotFoundError -> ignored silently and decoded metadata is preserved.
    class _UnlinkMissingShm:
        def __init__(self) -> None:
            self.buf = memoryview(bytearray(blob))

        def close(self) -> None:
            self.buf.release()

        def unlink(self) -> None:
            raise FileNotFoundError("already unlinked")

    monkeypatch.setattr(token_metadata, "create_or_link_shm", _make_stub_linker(factory=_UnlinkMissingShm))
    metadata = ReqFinalTokenMetadata(req=req).read()
    assert metadata["prompt_logprobs"][1][100]["logprob"] == -0.25

    # 3. unlink() raises PermissionError -> logged and decoded metadata is still preserved.
    class _UnlinkPermErrorShm:
        def __init__(self) -> None:
            self.buf = memoryview(bytearray(blob))

        def close(self) -> None:
            self.buf.release()

        def unlink(self) -> None:
            raise PermissionError("denied")

    monkeypatch.setattr(token_metadata, "create_or_link_shm", _make_stub_linker(factory=_UnlinkPermErrorShm))
    metadata = ReqFinalTokenMetadata(req=req).read()
    assert metadata["prompt_logprobs"][1][100]["logprob"] == -0.25
    assert "Failed to unlink final token metadata shm" in caplog.text

    # 4. unlink_shm() raises PermissionError in save(None, None, None) -> logged without raising.
    def _fail_unlink(name: str) -> None:
        raise PermissionError(f"cannot unlink {name}")

    monkeypatch.setattr(token_metadata, "unlink_shm", _fail_unlink)
    ReqFinalTokenMetadata(req=req).save(prompt_top_token_ids=None, prompt_top_logprobs=None, routed_experts=None)
    assert "Failed to unlink stale final token metadata shm" in caplog.text


def test_real_posix_shm_roundtrip_and_stale_unlink(monkeypatch: pytest.MonkeyPatch, local_req_memory: Type[Req]):
    # Keep service prefix <= 2 chars so "/{svc}_shm_final_token_metadata_0" stays within macOS PSHMNAMLEN (31).
    service_name = f"m{os.getpid() % 10}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", service_name)
    get_unique_server_name.cache_clear()

    shm_name = "shm_final_token_metadata_0"
    lock_file = Path(f"/tmp/{service_name}_{shm_name}.lock")
    req_a = _make_req(
        req_cls=local_req_memory, request_id=8, index_in_shm_mem=0, prompt_ids=[10, 11], prompt_logprobs=1
    )
    req_b = _make_req(
        req_cls=local_req_memory, request_id=16, index_in_shm_mem=0, prompt_ids=[20, 21], prompt_logprobs=1
    )

    try:
        shm_utils.unlink_shm(name=shm_name)

        # Empty save unlinks real POSIX SHM from req_a.
        ReqFinalTokenMetadata(req=req_a).save(
            prompt_top_token_ids=np.array([[100]], dtype=np.int64),
            prompt_top_logprobs=np.array([[-0.25]], dtype=np.float32),
            routed_experts=np.array([[1, 2]], dtype=np.int32),
        )
        ReqFinalTokenMetadata(req=req_b).save(prompt_top_token_ids=None, prompt_top_logprobs=None, routed_experts=None)
        with pytest.raises(FileNotFoundError):
            shm_utils.create_or_link_shm(name=shm_name, expected_size=-1, force_mode="link")

        # Stale read rejects req_a's real POSIX SHM and unlinks it.
        ReqFinalTokenMetadata(req=req_a).save(
            prompt_top_token_ids=np.array([[100]], dtype=np.int64),
            prompt_top_logprobs=np.array([[-0.25]], dtype=np.float32),
            routed_experts=np.array([[1, 2]], dtype=np.int32),
        )
        meta_b = ReqFinalTokenMetadata(req=req_b).read()
        assert meta_b["prompt_logprobs"] == [None, {}]
        assert meta_b["routed_experts"] is None
        with pytest.raises(FileNotFoundError):
            shm_utils.create_or_link_shm(name=shm_name, expected_size=-1, force_mode="link")

        # Matching request_id roundtrips cleanly over real POSIX SHM.
        ReqFinalTokenMetadata(req=req_a).save(
            prompt_top_token_ids=np.array([[100]], dtype=np.int64),
            prompt_top_logprobs=np.array([[-0.25]], dtype=np.float32),
            routed_experts=np.array([[1, 2]], dtype=np.int32),
        )
        meta_a = ReqFinalTokenMetadata(req=req_a).read()
        assert meta_a["prompt_logprobs"][1][100]["logprob"] == -0.25
        assert meta_a["routed_experts"]["shape"] == [1, 2]
        with pytest.raises(FileNotFoundError):
            shm_utils.create_or_link_shm(name=shm_name, expected_size=-1, force_mode="link")
    finally:
        shm_utils.unlink_shm(name=shm_name)
        lock_file.unlink(missing_ok=True)
        get_unique_server_name.cache_clear()
