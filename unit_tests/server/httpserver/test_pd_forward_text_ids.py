import asyncio
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster


def test_pretokenized_forward_requires_compatible_node():
    master = object.__new__(HttpServerManagerForPDMaster)
    master.args = SimpleNamespace(model_dir="/weights", tokenizer_mode="fast", trust_remote_code=False)
    master.tokenizer = Mock()
    master.tokenizer.encode.return_value = [0, 4097, 129000]
    node = SimpleNamespace(start_args=vars(master.args).copy())
    assert not master._can_forward_ids(node)
    node.start_args["supports_pure_text_pretokenized_forward"] = True
    assert master._can_forward_ids(node)
    node.start_args["model_dir"] = "/different"
    assert not master._can_forward_ids(node)
    ids = master._encode_pure_text_for_prefill("text", False)
    master.tokenizer.encode.assert_called_once_with("text", None, add_special_tokens=False)
    assert ids == array("q", [0, 4097, 129000])
    prefill = object.__new__(HttpServerManager)
    prefill.pd_mode = SimpleNamespace(is_D=lambda: False, is_P=lambda: True)
    prefill.tokenizer = master.tokenizer
    prefill.tokenizer.supports_pure_text_pretokenized_forward = True
    media = SimpleNamespace(images=[], audios=[])
    assert asyncio.run(prefill._encode(ids, media, None)) is ids
    master.tokenizer.encode.assert_called_once()
