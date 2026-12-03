import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from lightllm.server import api_http, build_prompt
from lightllm.server.core.objs import StartArgs
from lightllm.server.httpserver_for_pd_master import manager as pd_manager
from lightllm.server.httpserver_for_pd_master.prompt_processing import PDPromptPool


def test_concurrent_token_counts_keep_truncation_local_to_the_worker(monkeypatch, tmp_path):
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]").save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "bert", "architectures": ["BertModel"]}))
    args = StartArgs(model_dir=str(tmp_path), run_mode="pd_master", max_req_total_len=250000, running_max_req_size=4)
    monkeypatch.setattr(pd_manager, "get_shm_port_args", lambda: SimpleNamespace(metric_port=0))
    for service in ("MetricClient", "PDManager", "ReqIDGenerator", "create_output_grammar_compiler"):
        monkeypatch.setattr(pd_manager, service, Mock())
    manager = pd_manager.HttpServerManagerForPDMaster(args)
    monkeypatch.setattr(api_http, "g_objs", SimpleNamespace(args=args, httpserver_manager=manager))
    pool = PDPromptPool(cpu_budget=3)
    monkeypatch.setattr(api_http, "get_pd_prompt_pool", lambda: pool)
    monkeypatch.setattr(build_prompt, "get_pd_prompt_pool", lambda: pool)
    monkeypatch.setattr(build_prompt, "_pd_master", True)

    # Rendezvous at the real encode call so both pool threads are exercised
    # even when one request could otherwise finish before the other starts.
    rendezvous = threading.Barrier(2)
    backends = {}
    tokenizer_type = type(manager.tokenizer)
    encode = tokenizer_type.encode

    def concurrent_encode(tokenizer, *args, **kwargs):
        backends[threading.get_ident()] = tokenizer.backend_tokenizer
        rendezvous.wait(timeout=10)
        return encode(tokenizer, *args, **kwargs)

    monkeypatch.setattr(tokenizer_type, "encode", concurrent_encode)

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_http.app), base_url="http://worker"
        ) as client:
            full, truncated = await asyncio.gather(
                client.post("/tokens", json={"text": "hello " * 200000}),
                client.post(
                    "/tokens", json={"text": "hello " * 32, "parameters": {"truncation": True, "max_length": 8}}
                ),
            )
        assert (full.status_code, truncated.status_code) == (200, 200), (full.text, truncated.text)
        assert (full.json()["ntokens"], truncated.json()["ntokens"]) == (200000, 8)

    try:
        asyncio.run(run())
    finally:
        pool.executor.shutdown()
    assert threading.get_ident() not in backends
    assert len(backends) == 2
    first, second = backends.values()
    assert first is not second
    assert all(backend is not manager.tokenizer.backend_tokenizer for backend in backends.values())
