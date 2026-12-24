import asyncio
import gc
import glob
import json
import os
from contextlib import suppress
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import numpy as np
import pytest

from lightllm.server.core.objs import FinishStatus, SamplingParams
from lightllm.server.core.objs.req import Req
from lightllm.server.core.objs.shm_req_manager import ShmReqManager
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.pd_io_struct import NodeRole
from lightllm.utils.envs_utils import get_env_start_args, get_unique_server_name


@pytest.fixture
def shm_req_manager(monkeypatch):
    service_name = f"test_shm_init_rollback_{uuid4().hex}"
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", service_name)
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(asdict(StartArgs(running_max_req_size=4))))
    monkeypatch.setattr("lightllm.server.core.objs.req.is_hybrid_att_model", lambda _: False)
    get_unique_server_name.cache_clear()
    get_env_start_args.cache_clear()
    manager = ShmReqManager()
    yield manager

    monkeypatch.undo()
    manager.reqs = None
    manager.linked_req_manager._values = None
    manager.linked_req_manager._shm_array.arr = None
    manager.alloc_state_shm.arr = None
    gc.collect()
    with suppress(BufferError):
        manager.linked_req_manager._shm_array.close_shm()
    with suppress(BufferError):
        manager.alloc_state_shm.close_shm()
    for shm in (manager.reqs_shm, manager.reqs_lock.shm, manager.manager_lock.shm):
        with suppress(BufferError):
            shm.close()
        with suppress(FileNotFoundError):
            shm.unlink()
    for path in glob.glob(f"/dev/shm/{service_name}_*"):
        with suppress(FileNotFoundError):
            os.unlink(path)
    for path in glob.glob(f"/tmp/{service_name}_*.lock"):
        with suppress(FileNotFoundError):
            os.unlink(path)
    get_env_start_args.cache_clear()
    get_unique_server_name.cache_clear()


def _make_manager(shm_req_manager, group_request_id=128):
    manager = HttpServerManager.__new__(HttpServerManager)
    manager.args = SimpleNamespace(
        run_mode="normal",
        running_max_req_size=shm_req_manager.max_req_num,
        reasoning_parser=None,
        enable_rl=False,
        enable_return_routed_experts=False,
        chunked_prefill_size=1,
        detail_log=False,
        disable_vision=True,
        disable_audio=True,
        enable_cpu_cache=False,
        model_dir=None,
        mtp_step=0,
        enable_prompt_logprobs=False,
        max_req_total_len=4096,
    )
    manager.pd_mode = NodeRole.NORMAL
    manager.is_multinode_tp_slave = False
    manager.is_multinode_tp_master = False
    manager.alloc_req_id = MagicMock(return_value=group_request_id)
    manager.rl_controller = None
    manager.output_grammar_compiler = None
    manager.req_id_to_out_inf = {}
    manager.tokenizer = None
    manager.enable_multimodal = False
    manager.shm_req_manager = shm_req_manager
    manager._log_stage_timing = MagicMock()
    manager._log_req_header = AsyncMock()
    manager._encode = AsyncMock(return_value=np.array([10, 11, 12], dtype=np.int64))
    manager._check_and_repair_length = AsyncMock(side_effect=lambda prompt_ids, _params: prompt_ids)
    manager._release_multimodal_resources = AsyncMock()
    manager.abort = AsyncMock(return_value=False)
    manager._register_running_request = AsyncMock()
    manager._unregister_running_request = AsyncMock()
    manager.transfer_to_next_module_or_node = AsyncMock()
    manager._wait_to_token_package = MagicMock()
    manager.metric_client = MagicMock()
    return manager


def _sampling_params(n=2, regular_constraint=""):
    params = SamplingParams()
    params.init(
        None,
        n=n,
        best_of=n,
        max_new_tokens=1,
        group_request_id=128,
        regular_constraint=regular_constraint,
    )
    return params


def _multimodal_params():
    return SimpleNamespace(audios=[], images=[], verify_and_preload=AsyncMock())


async def _drain_generate(manager, sampling_params, multimodal_params):
    async for _ in manager.generate("prompt", sampling_params, multimodal_params, None):
        pass


def _record_borrowed(shm_req_manager, monkeypatch):
    borrowed = []
    real_get = shm_req_manager.async_get_req_obj_by_index

    async def record_get(index):
        req_obj = await real_get(index)
        borrowed.append(req_obj)
        return req_obj

    monkeypatch.setattr(shm_req_manager, "async_get_req_obj_by_index", record_get)
    return borrowed


async def _assert_pool_recovered(shm_req_manager, borrowed):
    assert shm_req_manager.is_idle()
    assert shm_req_manager.linked_req_manager.test_is_full()
    assert np.all(shm_req_manager.alloc_state_shm.arr == 0)
    assert np.all(shm_req_manager.proc_private_get_state == 0)
    for req_obj in borrowed:
        assert req_obj.ref_count == 0
        assert not hasattr(req_obj, "shm_prompt_ids")
        assert not hasattr(req_obj, "shm_logprobs")
    indexes = await shm_req_manager.async_alloc_req_indexes(shm_req_manager.max_req_num)
    assert indexes is not None
    assert len(indexes) == shm_req_manager.max_req_num
    assert len(set(indexes)) == shm_req_manager.max_req_num
    for index in indexes:
        await shm_req_manager.async_release_req_index(index)


@pytest.mark.parametrize("fail_index", [0, 1])
def test_req_init_failure_releases_borrowed_shm_resources(shm_req_manager, monkeypatch, fail_index):
    async def run():
        manager = _make_manager(shm_req_manager)
        borrowed = _record_borrowed(shm_req_manager, monkeypatch)
        original_init = Req.init
        init_calls = 0

        def fail_init(req_obj, *args, **kwargs):
            nonlocal init_calls
            call_index = init_calls
            init_calls += 1
            if call_index == fail_index:
                raise RuntimeError("req init failed")
            return original_init(req_obj, *args, **kwargs)

        monkeypatch.setattr(Req, "init", fail_init)
        with pytest.raises(RuntimeError, match="req init failed"):
            await _drain_generate(manager, _sampling_params(), _multimodal_params())
        assert init_calls == fail_index + 1
        assert len(borrowed) == fail_index + 1
        assert 128 not in manager.req_id_to_out_inf
        manager.abort.assert_awaited_once_with(128)
        await _assert_pool_recovered(shm_req_manager, borrowed)

    asyncio.run(run())


def test_set_compiled_grammar_failure_releases_borrowed_shm_resources(shm_req_manager, monkeypatch):
    async def run():
        manager = _make_manager(shm_req_manager)
        manager.output_grammar_compiler = SimpleNamespace(
            validate_only=False, compile=AsyncMock(return_value=b"compiled")
        )
        borrowed = _record_borrowed(shm_req_manager, monkeypatch)
        original_set = Req.set_compiled_grammar
        grammar_calls = 0

        def fail_second_set(req_obj, payload):
            nonlocal grammar_calls
            grammar_calls += 1
            if grammar_calls == 2:
                raise RuntimeError("set compiled grammar failed")
            return original_set(req_obj, payload)

        monkeypatch.setattr(Req, "set_compiled_grammar", fail_second_set)
        with pytest.raises(RuntimeError, match="set compiled grammar failed"):
            await _drain_generate(
                manager,
                _sampling_params(regular_constraint="ab"),
                _multimodal_params(),
            )
        assert grammar_calls == 2
        assert len(borrowed) == 2
        assert 128 not in manager.req_id_to_out_inf
        manager.abort.assert_awaited_once_with(128)
        await _assert_pool_recovered(shm_req_manager, borrowed)

    asyncio.run(run())


def test_req_status_failure_releases_borrowed_shm_resources(shm_req_manager, monkeypatch):
    async def run():
        manager = _make_manager(shm_req_manager)
        borrowed = _record_borrowed(shm_req_manager, monkeypatch)

        def fail_req_status(*args, **kwargs):
            raise RuntimeError("req status failed")

        monkeypatch.setattr("lightllm.server.httpserver.manager.ReqStatus", fail_req_status)
        with pytest.raises(RuntimeError, match="req status failed"):
            await _drain_generate(manager, _sampling_params(), _multimodal_params())
        assert len(borrowed) == 2
        assert 128 not in manager.req_id_to_out_inf
        manager.abort.assert_awaited_once_with(128)
        await _assert_pool_recovered(shm_req_manager, borrowed)

    asyncio.run(run())


def test_cancellation_after_first_borrow_releases_shm_resources(shm_req_manager, monkeypatch):
    async def run():
        manager = _make_manager(shm_req_manager)
        borrowed = []
        entered_second_get = asyncio.Event()
        blocked = asyncio.Event()
        real_get = shm_req_manager.async_get_req_obj_by_index

        async def controlled_get(index):
            if len(borrowed) == 1:
                entered_second_get.set()
                await blocked.wait()
            req_obj = await real_get(index)
            borrowed.append(req_obj)
            return req_obj

        monkeypatch.setattr(shm_req_manager, "async_get_req_obj_by_index", controlled_get)
        task = asyncio.create_task(_drain_generate(manager, _sampling_params(), _multimodal_params()))
        await asyncio.wait_for(entered_second_get.wait(), timeout=2)
        assert len(borrowed) == 1
        assert borrowed[0].request_id == 128
        assert hasattr(borrowed[0], "shm_prompt_ids")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert 128 not in manager.req_id_to_out_inf
        manager.abort.assert_awaited_once_with(128)
        await _assert_pool_recovered(shm_req_manager, borrowed)

    asyncio.run(run())


def test_successful_handoff_keeps_borrowed_objects_until_recycle(shm_req_manager, monkeypatch):
    async def run():
        manager = _make_manager(shm_req_manager)
        borrowed = _record_borrowed(shm_req_manager, monkeypatch)
        for name in ("async_put_back_req_obj", "async_release_req_index"):
            monkeypatch.setattr(shm_req_manager, name, AsyncMock(wraps=getattr(shm_req_manager, name)))

        async def results(*args):
            for sub_req_id in (128, 129):
                yield sub_req_id, "", {"id": 1}, FinishStatus(FinishStatus.FINISHED_STOP)

        manager._wait_to_token_package = results
        outputs = [
            output async for output in manager.generate("prompt", _sampling_params(), _multimodal_params(), None)
        ]
        assert [output[0] for output in outputs] == [128, 129]
        assert len(borrowed) == 2
        manager.abort.assert_not_awaited()
        manager._release_multimodal_resources.assert_not_awaited()
        shm_req_manager.async_put_back_req_obj.assert_not_awaited()
        shm_req_manager.async_release_req_index.assert_not_awaited()
        assert not shm_req_manager.is_idle()
        assert not shm_req_manager.linked_req_manager.test_is_full()

        req_status = manager.req_id_to_out_inf[128]
        req_objs = req_status.group_req_objs.shm_req_objs
        assert all(actual is expected for actual, expected in zip(req_objs, borrowed))
        for req_obj in req_objs:
            index = req_obj.index_in_shm_mem
            assert req_obj.ref_count == 1
            assert shm_req_manager.proc_private_get_state[index] == 1
            assert shm_req_manager.alloc_state_shm.arr[index] == 1

        manager.req_id_to_out_inf.pop(128)
        for req_obj in req_objs:
            await shm_req_manager.async_put_back_req_obj(req_obj)
            await shm_req_manager.async_release_req_index(req_obj.index_in_shm_mem)
        assert shm_req_manager.async_put_back_req_obj.await_count == 2
        assert shm_req_manager.async_release_req_index.await_count == 2
        await _assert_pool_recovered(shm_req_manager, req_objs)

    asyncio.run(run())
