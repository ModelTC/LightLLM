from lightllm.server.api_cli import make_argument_parser
from lightllm.server.api_start import _hypercorn_config_args


def test_hypercorn_config_defaults_to_none():
    args = make_argument_parser().parse_args([])

    assert args.hypercorn_config is None


def test_hypercorn_config_is_parsed():
    args = make_argument_parser().parse_args(["--hypercorn_config", "hypercorn.toml"])

    assert args.hypercorn_config == "hypercorn.toml"


def test_hypercorn_args_use_default_keep_alive_without_config():
    args = make_argument_parser().parse_args([])

    assert _hypercorn_config_args(args) == ["--keep-alive", "10"]


def test_hypercorn_args_do_not_set_keep_alive_with_config():
    args = make_argument_parser().parse_args(["--hypercorn_config", "hypercorn.toml"])

    assert _hypercorn_config_args(args) == ["--config", "hypercorn.toml"]


def test_pd_worker_rejects_unpatched_handler_before_initializing(monkeypatch, tmp_path):
    import asyncio

    import pytest
    from hypercorn.protocol import h2
    from lightllm.server import api_http
    from lightllm.server.core.objs import StartArgs

    stale = tmp_path / "h2.py"
    stale.write_text("# stale handler")
    monkeypatch.setattr(h2, "__file__", str(stale))
    state = api_http.G_Objs()
    monkeypatch.setattr(api_http, "g_objs", state)
    monkeypatch.setattr(api_http, "get_env_start_args", lambda: StartArgs(run_mode="pd_master"))
    with pytest.raises(RuntimeError, match="--force-reinstall"):
        asyncio.run(api_http.startup_event())
    assert state.args is None and state.httpserver_manager is None
