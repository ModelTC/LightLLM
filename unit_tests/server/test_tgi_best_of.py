from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from lightllm.server import api_http, api_tgi
from lightllm.server.core.objs import FinishStatus


@pytest.fixture
def tgi_client(monkeypatch):
    async def generate(prompt, sampling, multimodal, request, compiled_grammar):
        for i, score in enumerate([-3.0, -1.0, -2.0][: sampling.n]):
            metadata = {"cumlogprob": score, "logprobs": None, "prompt_tokens": 1}
            yield i, str(i), metadata, FinishStatus(init_state=FinishStatus.FINISHED_STOP)

    manager = SimpleNamespace(tokenizer=None, output_grammar_compiler=None, generate=Mock(wraps=generate))
    monkeypatch.setattr(api_tgi, "RETURN_LIST", False)
    monkeypatch.setattr(api_http.g_objs, "g_generate_func", api_tgi.tgi_generate_impl)
    monkeypatch.setattr(api_http.g_objs, "g_generate_stream_func", api_tgi.tgi_generate_stream_impl)
    monkeypatch.setattr(api_http.g_objs, "httpserver_manager", manager)
    monkeypatch.setattr(api_http.g_objs, "metric_client", Mock())
    with closing(TestClient(api_http.app)) as client:
        yield client, manager.generate


@pytest.mark.parametrize(
    "parameters, fields, expected",
    [
        ({}, {}, 1),
        ({"best_of": 3}, {}, 3),
        ({"best_of": None}, {"num_beam": 2}, 2),
        ({}, {"num_beam": 2}, 2),
        ({"best_of": 2}, {"num_beam": 2}, 2),
    ],
)
def test_tgi_best_of(tgi_client, parameters: dict, fields: dict, expected: int):
    client, generate = tgi_client
    body = {"inputs": "Hello", "parameters": {"details": True, "do_sample": True, **parameters}, **fields}
    response = client.post("/generate", json=body)
    assert response.status_code == 200
    sampling = generate.call_args.args[1]
    assert sampling.best_of == sampling.n == expected
    result = response.json()
    assert result["generated_text"] == ("1" if expected > 1 else "0")
    assert len(result["details"]["beam_sequences"]) == expected


@pytest.mark.parametrize(
    "path, body",
    [
        ("/generate", {"parameters": {"best_of": 3}, "num_beam": 1}),
        ("/generate", {"parameters": {"best_of": 3, "n": 1}}),
        ("/generate", {"parameters": {"best_of": 0}}),
        ("/generate_stream", {"parameters": {"best_of": 3}}),
        ("/generate_stream", {"parameters": {}, "num_beam": 2}),
    ],
)
def test_tgi_rejects_invalid_best_of_before_generation(tgi_client, path: str, body: dict):
    client, generate = tgi_client
    response = client.post(path, json={"inputs": "Hello", **body})
    assert response.status_code == 400
    generate.assert_not_called()
