from types import SimpleNamespace

import numpy as np
import pytest

from lightllm.server import pd_io_struct
from lightllm.server.api_start import _validate_pd_features
from lightllm.server.core.objs.start_args_type import StartArgs
from lightllm.server.pd_io_struct import PDChunckedTransTaskGroup
from lightllm.server.router.model_infer.mode_backend.pd.decode_node_impl.decode_impl import PDDecodeNode
from lightllm.server.router.model_infer.mode_backend.pd.prefill_node_impl.prefill_impl import (
    PDChunkedPrefillForPrefillNode,
)
from lightllm.utils import envs_utils


@pytest.fixture(autouse=True)
def clear_pd_kv_transfer_timeout_cache():
    envs_utils.get_pd_kv_transfer_timeout_seconds.cache_clear()
    yield
    envs_utils.get_pd_kv_transfer_timeout_seconds.cache_clear()


def test_pd_kv_transfer_timeout_uses_legacy_default_and_explicit_value(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_PD_KV_TRANSFER_TIMEOUT_SECONDS", raising=False)
    assert envs_utils.get_pd_kv_transfer_timeout_seconds() == 180
    monkeypatch.setenv("LIGHTLLM_PD_KV_TRANSFER_TIMEOUT_SECONDS", "600")
    envs_utils.get_pd_kv_transfer_timeout_seconds.cache_clear()
    assert envs_utils.get_pd_kv_transfer_timeout_seconds() == 600


@pytest.mark.parametrize("value", ("0", "-1", "invalid"))
def test_pd_kv_transfer_timeout_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("LIGHTLLM_PD_KV_TRANSFER_TIMEOUT_SECONDS", value)
    with pytest.raises(ValueError, match="must be a positive integer"):
        envs_utils.get_pd_kv_transfer_timeout_seconds()


@pytest.mark.parametrize("role", ("prefill", "decode", "normal", "pd_master"))
def test_pd_startup_validates_kv_transfer_timeout_only_on_workers(monkeypatch, role):
    monkeypatch.setenv("LIGHTLLM_PD_KV_TRANSFER_TIMEOUT_SECONDS", "0")
    args = StartArgs(run_mode=role)
    if role in ("prefill", "decode"):
        with pytest.raises(ValueError, match="LIGHTLLM_PD_KV_TRANSFER_TIMEOUT_SECONDS"):
            _validate_pd_features(args)
    else:
        _validate_pd_features(args)


def _decode_request():
    return SimpleNamespace(
        req_id=1,
        pd_trans_device_id=0,
        sampling_param=SimpleNamespace(pd_master_node_id=0),
        pd_task_num=0,
    )


def _prefill_request():
    return SimpleNamespace(
        req_id=2,
        req_idx=3,
        pd_trans_device_id=0,
        pd_task_num=0,
        sampling_param=SimpleNamespace(
            pd_master_node_id=0,
            pd_decode_node=SimpleNamespace(agent_name="decode", agent_metadata=b"m", num_pages=1, page_reg_desc=b"p"),
        ),
        token_index=SimpleNamespace(
            get_cpu_token_indexes=lambda start, end: SimpleNamespace(
                numpy=lambda: np.arange(start, end, dtype=np.int32)
            )
        ),
    )


def test_pd_task_creation_uses_env_timeout_for_decode_and_prefill(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_PD_KV_TRANSFER_TIMEOUT_SECONDS", "600")
    decode = PDDecodeNode.__new__(PDDecodeNode)
    decode.dp_rank_in_node = 0
    decode.node_world_size = 1
    decode_group = PDChunckedTransTaskGroup()
    PDDecodeNode._create_pd_trans_task(
        decode,
        _decode_request(),
        np.array([0], dtype=np.int32),
        0,
        1,
        decode_group,
    )

    prefill = PDChunkedPrefillForPrefillNode.__new__(PDChunkedPrefillForPrefillNode)
    prefill.dp_rank_in_node = 0
    prefill.node_world_size = 1
    prefill_task = PDChunkedPrefillForPrefillNode._create_pd_trans_task(prefill, _prefill_request(), 0, 1)

    assert decode_group.task_list[0].time_out_secs == 600
    assert prefill_task.time_out_secs == 602


def test_pd_task_pending_timeout_uses_configured_wait_and_active_timeout_remains_legacy(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_PD_KV_TRANSFER_TIMEOUT_SECONDS", "600")
    decode = PDDecodeNode.__new__(PDDecodeNode)
    decode.dp_rank_in_node = 0
    decode.node_world_size = 1
    group = PDChunckedTransTaskGroup()
    PDDecodeNode._create_pd_trans_task(
        decode,
        _decode_request(),
        np.array([0], dtype=np.int32),
        0,
        1,
        group,
    )
    task = group.task_list[0]
    task.create_time = 0
    monkeypatch.setattr(pd_io_struct.time, "time", lambda: 599)
    assert not task.time_out()
    monkeypatch.setattr(pd_io_struct.time, "time", lambda: 601)
    assert task.time_out()
    task.start_trans_time = 0
    monkeypatch.setattr(pd_io_struct.time, "time", lambda: 67)
    assert task.time_out()
