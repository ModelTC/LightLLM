"""Request IDs are owned by one RPyC service instead of shared memory."""

import socket
import threading
import uuid
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from rpyc.utils.server import ThreadedServer

from lightllm.server.httpserver import req_id_generator_client
from lightllm.server.httpserver.req_id_generator_server import (
    CLIENT_REQUEST_ID_RANGE_SIZE,
    CONFIG_SERVER_REQUEST_TIMEOUT_SECONDS,
    MAX_BEST_OF,
    get_req_id_generator_socket_address,
)
from lightllm.utils.net_utils import get_abstract_unix_socket_address
from lightllm.server.httpserver.req_id_generator_client import ReqIDGenerator
from lightllm.server.httpserver.req_id_generator_server import (
    ConfigServerReqIDGeneratorState,
    StandaloneReqIDGeneratorState,
    _create_req_id_generator_state,
)


def _args(**overrides):
    values = {
        "run_mode": "normal",
        "config_server_host": None,
        "config_server_port": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _remote_client(ipc_name):
    socket_address = get_abstract_unix_socket_address("req_id_generator", ipc_name)
    with patch.object(
        req_id_generator_client,
        "get_req_id_generator_socket_address",
        return_value=socket_address,
    ):
        return ReqIDGenerator()


def test_server_allocates_aligned_request_id_ranges():
    state = StandaloneReqIDGeneratorState()

    first = state.allocate_id_range(4)
    second = state.allocate_id_range(2)

    assert first == (8, 40)
    assert second == (40, 56)


def test_client_generates_locally_until_its_range_is_exhausted(monkeypatch):
    connection = Mock()
    connection.root.allocate_id_range.side_effect = [(8, 8200), (8200, 16392)]
    connect = Mock(return_value=connection)
    monkeypatch.setattr(req_id_generator_client, "unix_connect", connect)
    client = _remote_client("request-id-client")

    assert req_id_generator_client.RPC_TIMEOUT_SECONDS == 60
    assert connect.call_args.kwargs["config"]["sync_request_timeout"] == 60

    first_range = [client.generate_id() for _ in range(CLIENT_REQUEST_ID_RANGE_SIZE)]

    assert first_range == list(range(8, 8200, MAX_BEST_OF))
    connection.root.allocate_id_range.assert_called_once_with(CLIENT_REQUEST_ID_RANGE_SIZE)
    assert client.generate_id() == 8200
    assert connection.root.allocate_id_range.call_count == 2


def test_config_server_range_is_used_and_renewed(monkeypatch):
    responses = [
        Mock(status_code=200, json=Mock(return_value={"start_id": 0, "end_id": 800000})),
        Mock(
            status_code=200,
            json=Mock(return_value={"start_id": 800000, "end_id": 1600000}),
        ),
    ]
    get = Mock(side_effect=responses)
    monkeypatch.setattr("lightllm.server.httpserver.req_id_generator_server.requests.get", get)
    state = ConfigServerReqIDGeneratorState("10.0.0.1", 9000)

    assert state.allocate_id_range(1) == (8, 16)
    state.next_id = state.range_end - MAX_BEST_OF
    assert state.allocate_id_range(1) == (799992, 800000)
    assert state.allocate_id_range(2) == (800000, 800016)
    assert [call.args for call in get.call_args_list] == [
        ("http://10.0.0.1:9000/allocate_global_unique_id_range",),
        ("http://10.0.0.1:9000/allocate_global_unique_id_range",),
    ]
    assert [call.kwargs for call in get.call_args_list] == [
        {"timeout": CONFIG_SERVER_REQUEST_TIMEOUT_SECONDS},
        {"timeout": CONFIG_SERVER_REQUEST_TIMEOUT_SECONDS},
    ]


def test_request_id_socket_uses_configured_ipc_name():
    with patch(
        "lightllm.server.httpserver.req_id_generator_server.get_pd_master_unix_socket_address",
        return_value=get_abstract_unix_socket_address("req_id_generator", "launcher-name"),
    ):
        assert get_req_id_generator_socket_address().endswith(b"launcher-name_req_id_generator")


def test_state_type_is_selected_once_during_server_startup():
    assert isinstance(_create_req_id_generator_state(_args()), StandaloneReqIDGeneratorState)
    assert isinstance(
        _create_req_id_generator_state(_args(config_server_host="127.0.0.1")),
        StandaloneReqIDGeneratorState,
    )
    assert isinstance(
        _create_req_id_generator_state(_args(config_server_port=9000)),
        StandaloneReqIDGeneratorState,
    )
    assert isinstance(
        _create_req_id_generator_state(
            _args(
                run_mode="normal",
                config_server_host="127.0.0.1",
                config_server_port=9000,
            )
        ),
        ConfigServerReqIDGeneratorState,
    )


def test_real_rpc_clients_share_one_sequence():
    ipc_name = uuid.uuid4().hex
    state = StandaloneReqIDGeneratorState()
    server = ThreadedServer(
        state,
        socket_path=get_abstract_unix_socket_address("req_id_generator", ipc_name),
        protocol_config={"allow_pickle": True},
    )
    thread = threading.Thread(target=server.start, daemon=True)
    thread.start()
    clients = [_remote_client(ipc_name) for _ in range(4)]
    try:
        ids = [clients[index % len(clients)].generate_id() for index in range(200)]
        assert len(set(ids)) == len(ids)
        assert all(request_id % MAX_BEST_OF == 0 for request_id in ids)
        assert state.next_id == 8 + 4 * CLIENT_REQUEST_ID_RANGE_SIZE * MAX_BEST_OF
        assert clients[0].connection._channel.stream.sock.family == socket.AF_UNIX
    finally:
        for client in clients:
            client.connection.close()
        server.close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_standalone_pd_master_seeds_epoch_aligned_int64_ids(monkeypatch) -> None:
    from lightllm.server.core.objs.req import Req
    from lightllm.server.core.objs.sampling_params import SamplingParams
    from lightllm.server.httpserver import req_id_generator_server as mod

    seen_bounds = []
    current_draw = [0]

    def fake_randbelow(upper: int) -> int:
        seen_bounds.append(upper)
        return current_draw[0]

    monkeypatch.setattr(mod.secrets, "randbelow", fake_randbelow)

    # Distinct draws from the uniform non-zero 21-bit space yield distinct starting IDs
    # without collapsing 0 and 1 together.
    state_a = _create_req_id_generator_state(_args(run_mode="pd_master"))
    current_draw[0] = 1
    state_b = _create_req_id_generator_state(_args(run_mode="pd_master"))
    current_draw[0] = (1 << 21) - 2
    state_max = _create_req_id_generator_state(_args(run_mode="pd_master"))

    assert seen_bounds == [(1 << 21) - 1] * 3
    assert isinstance(state_a, StandaloneReqIDGeneratorState)
    assert isinstance(state_b, StandaloneReqIDGeneratorState)
    assert isinstance(state_max, StandaloneReqIDGeneratorState)
    assert state_a.next_id == (1 << 31)
    assert state_b.next_id == (2 << 31)
    assert state_max.next_id == (((1 << 21) - 1) << 31)
    assert len({state_a.next_id, state_b.next_id, state_max.next_id}) == 3

    for state in (state_a, state_b, state_max):
        start, end = state.allocate_id_range(4)
        assert start >= (1 << 31)
        assert end < (1 << 53)
        assert end < (1 << 63)
        assert start % MAX_BEST_OF == 0
        assert end - start == 4 * MAX_BEST_OF
        for sub_offset in range(MAX_BEST_OF):
            assert mod.convert_sub_id_to_group_id(start + sub_offset) == start

    # Normal mode keeps default starting ID (8) for deterministic local runs.
    normal_state = _create_req_id_generator_state(_args(run_mode="normal"))
    assert normal_state.allocate_id_range(1) == (8, 16)

    sample_id = state_a.next_id
    req = Req()
    req.request_id = sample_id
    req.group_req_id = sample_id
    assert req.request_id == sample_id
    assert req.group_req_id == sample_id
    sp = SamplingParams()
    sp.group_request_id = sample_id
    assert sp.group_request_id == sample_id


def test_standalone_pd_master_same_prefix_residual_collision_risk(monkeypatch) -> None:
    from lightllm.server.httpserver import req_id_generator_server as mod

    monkeypatch.setattr(mod.secrets, "randbelow", lambda _upper: 42)
    first_state = _create_req_id_generator_state(_args(run_mode="pd_master"))
    second_state = _create_req_id_generator_state(_args(run_mode="pd_master"))

    assert first_state.next_id == second_state.next_id == (43 << 31)
    assert first_state.allocate_id_range(1) == second_state.allocate_id_range(1)


def test_pd_master_config_server_takes_priority_over_epoch(monkeypatch) -> None:
    from lightllm.server.httpserver import req_id_generator_server as mod

    def fail_randbelow(_upper: int) -> int:
        raise AssertionError("secrets.randbelow must not be called when config_server is configured")

    monkeypatch.setattr(mod.secrets, "randbelow", fail_randbelow)
    state = _create_req_id_generator_state(
        _args(
            run_mode="pd_master",
            config_server_host="127.0.0.1",
            config_server_port=9000,
        )
    )
    assert isinstance(state, ConfigServerReqIDGeneratorState)


def test_surviving_old_request_abort_does_not_hit_new_epoch_request(monkeypatch) -> None:
    import asyncio
    import secrets

    from lightllm.server.httpserver.manager import HttpServerManager

    draws = iter([0, 1])
    monkeypatch.setattr(secrets, "randbelow", lambda _upper: next(draws))

    old_state = _create_req_id_generator_state(_args(run_mode="pd_master"))
    new_state = _create_req_id_generator_state(_args(run_mode="pd_master"))
    old_id = old_state.allocate_id_range(CLIENT_REQUEST_ID_RANGE_SIZE)[0] + MAX_BEST_OF
    new_id = new_state.allocate_id_range(CLIENT_REQUEST_ID_RANGE_SIZE)[0] + MAX_BEST_OF

    new_req = SimpleNamespace(is_aborted=False)
    manager = HttpServerManager.__new__(HttpServerManager)
    manager.req_id_to_out_inf = {
        new_id: SimpleNamespace(group_req_objs=SimpleNamespace(shm_req_objs=[new_req], group_req_id=new_id))
    }

    assert asyncio.run(manager.abort(old_id)) is False, f"old_id={old_id} collided with new_id={new_id}"
    assert new_req.is_aborted is False
    assert (old_id, new_id) == ((1 << 31) + MAX_BEST_OF, (2 << 31) + MAX_BEST_OF)
    assert asyncio.run(manager.abort(new_id)) is True
    assert new_req.is_aborted is True


@pytest.mark.parametrize(
    "bad_initial_next_id",
    [0, MAX_BEST_OF - 1, MAX_BEST_OF + 1, 1 << 63, 8.0, True, False],
)
def test_standalone_req_id_generator_rejects_invalid_initial_next_id(bad_initial_next_id) -> None:
    with pytest.raises(ValueError):
        StandaloneReqIDGeneratorState(initial_next_id=bad_initial_next_id)


def test_standalone_req_id_generator_accepts_boundary_initial_next_ids() -> None:
    min_state = StandaloneReqIDGeneratorState(initial_next_id=MAX_BEST_OF)
    assert min_state.allocate_id_range(1) == (MAX_BEST_OF, 2 * MAX_BEST_OF)

    max_aligned = (1 << 63) - MAX_BEST_OF
    max_state = StandaloneReqIDGeneratorState(initial_next_id=max_aligned)
    assert max_state.allocate_id_range(1) == (max_aligned, 1 << 63)
    with pytest.raises(OverflowError):
        max_state.allocate_id_range(1)
