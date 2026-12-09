"""Regression test: the node-local parent <-> ViT worker unix-socket RPyC channel.

P0-SEC-04 hardened ``visualserver.objs.rpyc_config`` (no pickle, no attribute access). The
local ViT worker channel in ``visualserver/model_infer/__init__.py`` reused it, so
``VisualModelRpcServer.exposed_init_model -> obtain(kvargs)`` raised
``ValueError: pickling is disabled`` and every Prefill node failed to start.
"""

import os
import stat
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import pytest

rpyc = pytest.importorskip("rpyc")
from rpyc.utils.classic import obtain  # noqa: E402
from rpyc.utils.factory import unix_connect  # noqa: E402
from rpyc.utils.server import ThreadedServer  # noqa: E402

from lightllm.server.visualserver.objs import local_rpyc_config, rpyc_config  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class _FakeImage:
    uuid: int
    token_num: int


class _FakeVisualModelRpcServer(rpyc.Service):
    """Mirrors the obtain()/event.set() usage of VisualModelRpcServer."""

    def exposed_init_model(self, kvargs):
        kvargs = obtain(kvargs)
        assert isinstance(kvargs, dict)
        return (kvargs["weight_dir"], kvargs["visual_nccl_port"], tuple(kvargs["quant_cfg"]["layers"]))

    def exposed_run_task(self, images, ref_event_list):
        images = obtain(images)
        for event in ref_event_list:
            event.set()
        return sum(img.token_num for img in images)


def _start_server(config):
    socket_path = os.path.join(tempfile.gettempdir(), f"lightllm_test_vit_{uuid.uuid4().hex[:8]}.sock")
    server = ThreadedServer(_FakeVisualModelRpcServer(), socket_path=socket_path, protocol_config=config)
    os.chmod(socket_path, 0o600)
    thread = threading.Thread(target=server.start, daemon=True)
    thread.start()
    return server, socket_path


def _connect(socket_path, config):
    deadline = time.time() + 10
    while True:
        try:
            conn = unix_connect(socket_path, config=config)
            break
        except OSError:
            if time.time() > deadline:
                raise
            time.sleep(0.05)
    conn._bg_thread = rpyc.BgServingThread(conn)
    return conn


def _kvargs():
    return {
        "weight_dir": "/nvme/fake-model",
        "visual_nccl_port": 40681,
        "quant_cfg": {"layers": [1, 2, 3]},
        "quant_type": None,
    }


def test_local_unix_socket_obtain_kvargs_and_images_roundtrip():
    server, socket_path = _start_server(local_rpyc_config)
    conn = None
    try:
        assert stat.S_IMODE(os.stat(socket_path).st_mode) == 0o600
        conn = _connect(socket_path, local_rpyc_config)
        assert conn.root.init_model(_kvargs()) == ("/nvme/fake-model", 40681, (1, 2, 3))

        events = [threading.Event(), threading.Event()]
        images = [_FakeImage(uuid=1, token_num=100), _FakeImage(uuid=2, token_num=28)]
        assert conn.root.run_task(images, events) == 128
        assert all(e.wait(timeout=5) for e in events)
    finally:
        if conn is not None:
            conn._bg_thread.stop()
            conn.close()
        server.close()
        if os.path.exists(socket_path):
            os.remove(socket_path)


def test_hardened_config_rejects_obtain_on_local_channel():
    """Documents the failure mode the local config exists to avoid."""
    server, socket_path = _start_server(rpyc_config)
    conn = None
    try:
        conn = _connect(socket_path, rpyc_config)
        with pytest.raises(Exception, match="pickling is disabled"):
            conn.root.init_model(_kvargs())
    finally:
        if conn is not None:
            conn._bg_thread.stop()
            conn.close()
        server.close()
        if os.path.exists(socket_path):
            os.remove(socket_path)


def test_model_infer_uses_local_config_and_network_paths_stay_hardened():
    model_infer_src = (REPO_ROOT / "lightllm/server/visualserver/model_infer/__init__.py").read_text()
    assert "protocol_config=local_rpyc_config" in model_infer_src
    assert "unix_connect)(socket_path, config=local_rpyc_config)" in model_infer_src
    assert "protocol_config=rpyc_config" not in model_infer_src

    visual_only_src = (REPO_ROOT / "lightllm/server/visualserver/visual_only_manager.py").read_text()
    assert "local_rpyc_config" not in visual_only_src
    assert rpyc_config["allow_pickle"] is False
    assert rpyc_config["allow_all_attrs"] is False
    assert local_rpyc_config["allow_pickle"] is True
