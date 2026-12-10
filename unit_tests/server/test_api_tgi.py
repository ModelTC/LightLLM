import json
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from lightllm.server import api_http
from lightllm.server.api_tgi import tgi_generate_impl, tgi_generate_stream_impl
from lightllm.server.core.objs import FinishStatus, StartArgs
from lightllm.utils.envs_utils import get_env_start_args


@pytest.fixture
def tgi_service(monkeypatch):
    args = StartArgs(model_name="m")
    monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(vars(args)))
    get_env_start_args.cache_clear()

    async def generate(prompt, sampling_params, *args, **kwargs):
        metadata = {"id": 1, "prompt_tokens": 1, "logprobs": None, "cumlogprob": -1.0}
        yield 0, "OK", metadata, FinishStatus(FinishStatus.FINISHED_STOP)

    manager = SimpleNamespace(tokenizer=Mock(), output_grammar_compiler=None, generate=Mock(wraps=generate))
    monkeypatch.setattr(
        api_http,
        "g_objs",
        SimpleNamespace(
            args=args,
            httpserver_manager=manager,
            metric_client=Mock(),
            g_generate_func=tgi_generate_impl,
            g_generate_stream_func=tgi_generate_stream_impl,
        ),
    )
    # Exercise the ASGI route with the test manager, without starting inference workers.
    with closing(TestClient(api_http.app)) as client:
        yield client, manager.generate
    get_env_start_args.cache_clear()


@pytest.mark.parametrize("path", ["/generate", "/generate_stream"])
@pytest.mark.parametrize(
    "parameters,seed",
    [
        ({"seed": 1234}, 1234),
        ({"seed": 0}, 0),
        ({"seed": None}, -1),
        ({}, -1),
    ],
)
def test_tgi_seed_reaches_sampling_params(tgi_service, path, parameters, seed):
    client, generate = tgi_service
    response = client.post(path, json={"inputs": "Hi", "parameters": {"max_new_tokens": 3, **parameters}})
    assert response.status_code == 200, response.text
    assert generate.call_args.args[1].seed == seed
