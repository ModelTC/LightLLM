import asyncio
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from tokenizers import Tokenizer, models, processors

from lightllm.models.glm5_next.tokenizer import Glm5NextTokenizer
from lightllm.models.qwen3_5.model import QWen3_5Tokenizer
from lightllm.server.core.objs import SamplingParams
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.httpserver_for_pd_master.manager import HttpServerManagerForPDMaster
from lightllm.server.pd_io_struct import NodeRole
from lightllm.utils.error_utils import InvalidRequestError


def test_pd_decode_keeps_the_int64_prompt_array():
    manager = object.__new__(HttpServerManager)
    manager.pd_mode = NodeRole.D
    manager.max_req_total_len = 20
    manager.get_real_supported_max_req_total_len = lambda: 20
    params = SamplingParams()
    params.init(None, max_new_tokens=4)
    prompt_ids = np.array([-(2 ** 63), 2 ** 40, 2 ** 63 - 1], dtype=np.int64)

    encoded = asyncio.run(manager._encode(prompt_ids, None, params))
    assert encoded is prompt_ids
    assert asyncio.run(manager._check_and_repair_length(encoded, params)) is encoded
    with pytest.raises(InvalidRequestError, match="must not be empty"):
        asyncio.run(manager._check_and_repair_length(encoded[:0], params))
    with pytest.raises(InvalidRequestError, match="one-dimensional int64"):
        asyncio.run(manager._encode(encoded.reshape(1, 3), None, params))


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("add_special_tokens", [False, True])
def test_master_counts_prompt_tokens_and_prefill_preserves_output_ids(multimodal, add_special_tokens):
    tokenizer = Tokenizer(models.BPE({"P": 0, "a": 1, "Pa": 2, "<bos>": 3}, [("P", "a")]))
    tokenizer.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 3)])
    master = object.__new__(HttpServerManagerForPDMaster)
    master.tokenizer = SimpleNamespace(
        encode=Mock(side_effect=lambda text, **kwargs: tokenizer.encode(text, **kwargs).ids)
    )
    params = SamplingParams()
    params.init(None, add_special_tokens=add_special_tokens)
    resources = SimpleNamespace(images=[], audios=[], verify_resource_limits=lambda: None)
    token_count = master.tokens("P", resources, params)
    prompt_ids = ([3] if add_special_tokens else []) + [0]
    assert token_count == len(prompt_ids)
    master.tokenizer.encode.assert_called_once_with("P", add_special_tokens=add_special_tokens)

    manager = object.__new__(HttpServerManager)
    manager.enable_multimodal = multimodal
    manager.pd_mode = NodeRole.P
    manager.vocab_size = 4
    manager.args = SimpleNamespace(detail_log=False)
    manager._alloc_multimodal_resources = AsyncMock()
    # P expands media placeholders in the supplied IDs without text tokenization.
    manager.tokenizer = SimpleNamespace(
        expand_multimodal_token_ids=Mock(
            side_effect=lambda prompt_ids, multimodal_params=None: np.concatenate(
                (np.array([2 ** 32], dtype=np.int64), prompt_ids)
            )
        )
    )
    params.constraint_out_params.pd_previous_output_len = 1
    continuation_ids = pickle.loads(pickle.dumps(np.asarray(prompt_ids + [1], dtype=np.int64)))
    result = asyncio.run(manager._encode(continuation_ids, resources, params))

    assert tokenizer.encode("Pa", add_special_tokens=False).ids == [2]
    assert result.tolist() == ([2 ** 32] if multimodal else []) + prompt_ids + [1]
    if multimodal:
        manager.tokenizer.expand_multimodal_token_ids.assert_called_once()
        called_args, called_kwargs = manager.tokenizer.expand_multimodal_token_ids.call_args
        assert called_args == ()
        assert isinstance(called_kwargs["prompt_ids"], np.ndarray) and called_kwargs["prompt_ids"].dtype == np.int64
        assert called_kwargs["prompt_ids"].tolist() == continuation_ids.tolist()
        assert called_kwargs["multimodal_params"] is resources
        manager._alloc_multimodal_resources.assert_awaited_once_with(resources, params)
    else:
        manager.tokenizer.expand_multimodal_token_ids.assert_not_called()
        manager._alloc_multimodal_resources.assert_not_awaited()


@pytest.mark.parametrize("tokenizer_class", [QWen3_5Tokenizer, Glm5NextTokenizer], ids=["qwen3.5", "glm5.3-flash"])
@pytest.mark.parametrize("image_count", [0, 1, 2])
def test_multimodal_continuation_expands_images_without_retokenizing(tokenizer_class, image_count):
    tokenizer = object.__new__(tokenizer_class)
    tokenizer.tokenizer = SimpleNamespace(encode=Mock(return_value=[10, 12, 11] * image_count + [1]))
    tokenizer.image_start_id, tokenizer.image_end_id, tokenizer.image_token_id = 10, 11, 12
    tokenizer.get_image_token_length = lambda image: image.token_num
    images = [SimpleNamespace(token_id=1000, token_num=2) for _ in range(image_count)]
    resources = SimpleNamespace(images=images, audios=[], verify_resource_limits=lambda: None)
    params = SamplingParams()
    params.init(None)
    master = object.__new__(HttpServerManagerForPDMaster)
    master.tokenizer = tokenizer
    master.args = SimpleNamespace(max_image_token_count=16, detail_log=False)
    token_count = master.tokens("prompt", resources, params)
    prompt_ids = [10, 11] * image_count + [1]

    manager = object.__new__(HttpServerManager)
    manager.enable_multimodal = True
    manager.pd_mode = NodeRole.P
    manager.vocab_size = 100
    manager.tokenizer = tokenizer
    manager.args = master.args
    manager._alloc_multimodal_resources = AsyncMock()
    history = [2, 3]
    params.constraint_out_params.pd_previous_output_len = len(history)
    encoded = asyncio.run(manager._encode(np.asarray(prompt_ids + history, dtype=np.int64), resources, params))
    assert encoded.tolist() == [10, 1000, 1001, 11] * image_count + [1] + history
    # tokens() 走纯文本编码不剥除每张图 1 个占位 token，因此保守多计 image_count 个 token
    assert token_count + len(history) == len(encoded) + image_count
    assert [image.start_idx for image in images] == [4 * index + 1 for index in range(image_count)]

    # D receives P's expanded IDs and must preserve them, including the history suffix.
    manager.pd_mode = NodeRole.D
    assert np.array_equal(asyncio.run(manager._encode(encoded, resources, params)), encoded)
    tokenizer.tokenizer.encode.assert_called_once_with("prompt", add_special_tokens=params.add_special_tokens)
    manager._alloc_multimodal_resources.assert_awaited_once_with(resources, params)
    assert master.tokens("prompt", resources, params) == token_count
    assert manager.tokens("prompt", resources, params) == token_count
