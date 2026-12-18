import asyncio
from types import SimpleNamespace

import pytest

from lightllm.server.core.objs import SamplingParams
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.pd_io_struct import NodeRole
from lightllm.utils.error_utils import InvalidRequestError


def _manager(vocab_size: int) -> HttpServerManager:
    manager = object.__new__(HttpServerManager)
    manager.enable_multimodal = False
    manager.pd_mode = NodeRole.NORMAL
    manager.vocab_size = vocab_size
    return manager


def _encode(manager: HttpServerManager, prompt):
    params = SamplingParams()
    params.init(None, max_new_tokens=4)
    return asyncio.run(manager._encode(prompt, SimpleNamespace(), params))


def test_token_id_prompt_inside_the_vocabulary_is_accepted():
    assert _encode(_manager(vocab_size=8), [0, 3, 7]) == [0, 3, 7]


@pytest.mark.parametrize("prompt", [[8], [1, -1], [-(2 ** 40)]])
def test_token_id_prompt_outside_the_vocabulary_is_rejected(prompt):
    with pytest.raises(InvalidRequestError, match="outside the model vocabulary"):
        _encode(_manager(vocab_size=8), prompt)
