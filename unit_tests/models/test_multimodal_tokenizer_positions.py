import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from lightllm.models.gemma3.model import Gemma3Tokenizer
from lightllm.models.gemma4.tokenizer import Gemma4Tokenizer
from lightllm.models.internvl.model import InternvlTokenizer
from lightllm.models.neo_chat_moe.model import NeoChatTokenizer
from lightllm.models.qwen3_omni_moe_thinker.model import QWen3OmniTokenizer
from lightllm.models.qwen_vl.model import QWenVLTokenizer
from lightllm.server.core.objs import SamplingParams
from lightllm.server.httpserver.manager import HttpServerManager
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.server.pd_io_struct import NodeRole
from lightllm.server.tokenizer import encode_to_numpy
from lightllm.utils.error_utils import InvalidRequestError
from lightllm.utils.multimodal_chunk_utils import get_mm_input_spans


def make_params(images=(), audios=()):
    params = MultimodalParams(
        images=[{"type": "url", "data": "unused"} for _ in images],
        audios=[{"type": "url", "data": "unused"} for _ in audios],
    )
    for items, specs in ((params.images, images), (params.audios, audios)):
        for item, (token_id, token_num) in zip(items, specs):
            item.token_id, item.token_num = token_id, token_num
    return params


def make_tokenizer(tokenizer_class, origin_ids):
    tokenizer = tokenizer_class.__new__(tokenizer_class)
    tokenizer.tokenizer = Mock()
    tokenizer.tokenizer.encode.return_value = origin_ids
    tokenizer.image_start_id, tokenizer.image_end_id, tokenizer.image_token_id = 10, 11, 12
    tokenizer.audio_start_id, tokenizer.audio_end_id, tokenizer.audio_token_id = 20, 21, 22
    return tokenizer


@pytest.mark.parametrize("tokenizer_class", [Gemma3Tokenizer, QWenVLTokenizer, InternvlTokenizer])
def test_images_record_positions_even_when_embeddings_are_reused(tokenizer_class):
    tokenizer = make_tokenizer(tokenizer_class, [1, 10, 11, 2, 10, 11, 3])
    tokenizer.tokenizer.side_effect = [SimpleNamespace(input_ids=[token]) for token in (1, 2, 3)]
    tokenizer.tokenizer.tokenizer = tokenizer.tokenizer
    tokenizer.image_token = tokenizer.boi_token = "<image>"
    tokenizer.image_length = tokenizer.mm_tokens_per_image = 2
    tokenizer.boi_token_index, tokenizer.eoi_token_index = 10, 11
    tokenizer.image_start_tag, tokenizer.image_end_tag = "<img>", "</img>"
    tokenizer.skip_start = False
    params = make_params(images=[(100, 2), (100, 2)])

    prompt = "a<img></img>b<img></img>c" if tokenizer_class is QWenVLTokenizer else "a<image>b<image>c"
    kwargs = {"add_special_tokens": False} if tokenizer_class is InternvlTokenizer else {}
    origin_ids = tokenizer.encode(prompt, **kwargs)
    input_ids = tokenizer.expand_multimodal_token_ids(prompt_ids=origin_ids, multimodal_params=params)

    assert isinstance(input_ids, np.ndarray) and input_ids.dtype == np.int64
    assert input_ids.tolist() == [1, 10, 100, 101, 11, 2, 10, 100, 101, 11, 3]
    expected_spans = [(2, 4), (7, 9)]
    assert get_mm_input_spans(input_ids, params.to_dict()) == expected_spans


@pytest.mark.parametrize("tokenizer_class", [InternvlTokenizer, QWen3OmniTokenizer])
@pytest.mark.parametrize(
    "origin_ids,image_starts,audio_starts,expected_ids",
    [
        (
            [1, 20, 21, 2, 10, 11, 3, 20, 21, 4, 10, 11, 5],
            [7, 19],
            [2, 13],
            [1, 20, 200, 201, 21, 2, 10, 100, 101, 102, 11, 3, 20, 300, 301, 302, 21, 4, 10, 100, 101, 102, 11, 5],
        ),
        (
            [1, 10, 11, 2, 20, 21, 3, 10, 11, 4, 20, 21, 5],
            [2, 13],
            [8, 19],
            [1, 10, 100, 101, 102, 11, 2, 20, 200, 201, 21, 3, 10, 100, 101, 102, 11, 4, 20, 300, 301, 302, 21, 5],
        ),
    ],
)
def test_positions_refer_to_final_input_after_both_modalities_expand(
    tokenizer_class, origin_ids, image_starts, audio_starts, expected_ids
):
    tokenizer = make_tokenizer(tokenizer_class, origin_ids)
    params = make_params(images=[(100, 3), (100, 3)], audios=[(200, 2), (300, 3)])

    prompt_ids = tokenizer.encode("mixed image/audio input", add_special_tokens=False)
    input_ids = tokenizer.expand_multimodal_token_ids(prompt_ids=prompt_ids, multimodal_params=params)

    assert isinstance(input_ids, np.ndarray) and input_ids.dtype == np.int64
    assert input_ids.tolist() == expected_ids
    assert [image.start_idx for image in params.images] == image_starts
    assert [audio.start_idx for audio in params.audios] == audio_starts
    spans = get_mm_input_spans(input_ids, params.to_dict())
    assert len(spans) == 4
    for item in params.images + params.audios:
        assert (item.start_idx, item.start_idx + item.token_num) in spans
        assert input_ids[item.start_idx : item.start_idx + item.token_num].tolist() == list(
            range(item.token_id, item.token_id + item.token_num)
        )


def test_qwen3_omni_expand_multimodal_token_ids_expands_audio_and_image():
    origin_ids = np.array([1, 20, 22, 21, 2, 10, 12, 11, 3], dtype=np.int64)
    tokenizer = make_tokenizer(QWen3OmniTokenizer, origin_ids.tolist())
    params = make_params(images=[(100, 3)], audios=[(200, 2)])

    expanded = tokenizer.expand_multimodal_token_ids(prompt_ids=origin_ids, multimodal_params=params)
    assert isinstance(expanded, np.ndarray) and expanded.dtype == np.int64
    assert expanded.tolist() == [1, 20, 200, 201, 21, 2, 10, 100, 101, 102, 11, 3]
    assert [audio.start_idx for audio in params.audios] == [2]
    assert [image.start_idx for image in params.images] == [7]


@pytest.mark.parametrize(
    "origin_ids,images,audios,match",
    [
        ([1, 20, 21, 2, 20, 21], [], [(200, 2)], "invalid audio tag num"),
        ([1, 20, 21], [], [(200, 2), (300, 2)], "invalid audio tag num"),
        ([1, 20, 22, 21], [], [], "invalid audio tag num"),
        ([1, 10, 11, 2, 10, 11], [(100, 2)], [], "invalid image tag num"),
        ([1, 10, 11], [(100, 2), (200, 2)], [], "invalid image tag num"),
        ([1, 10, 12, 11], [], [], "invalid image tag num"),
    ],
)
def test_qwen3_omni_expand_multimodal_token_ids_validates_counts(origin_ids, images, audios, match):
    tokenizer = make_tokenizer(QWen3OmniTokenizer, origin_ids)
    params = make_params(images=images, audios=audios)
    with pytest.raises(InvalidRequestError, match=match):
        tokenizer.expand_multimodal_token_ids(prompt_ids=np.array(origin_ids, dtype=np.int64), multimodal_params=params)
    assert all(item.start_idx is None for item in params.images + params.audios)


def test_qwen3_omni_expand_multimodal_token_ids_passthrough_when_params_none():
    raw = np.array([1, 20, 21, 2], dtype=np.int64)
    tokenizer = make_tokenizer(QWen3OmniTokenizer, raw.tolist())
    assert tokenizer.expand_multimodal_token_ids(prompt_ids=raw, multimodal_params=None) is raw


def test_qwen3_omni_encode_without_multimodal_params_skips_multimodal_checks():
    tokenizer = make_tokenizer(QWen3OmniTokenizer, [1, 20, 22, 10])
    encoded = tokenizer.encode("truncated_tail", add_special_tokens=False)
    assert isinstance(encoded, np.ndarray) and encoded.dtype == np.int64
    assert encoded.tolist() == [1, 20, 22, 10]


def test_neo_chat_expand_multimodal_token_ids_validates_counts_and_trailing_start():
    tokenizer = make_tokenizer(NeoChatTokenizer, [])
    # 末尾孤立的 <img>（t2i 场景）保留且不计入占位对
    trailing = np.array([1, 10, 11, 2, 10], dtype=np.int64)
    params = make_params(images=[(100, 2)])
    expanded = tokenizer.expand_multimodal_token_ids(prompt_ids=trailing, multimodal_params=params)
    assert expanded.tolist() == [1, 10, 100, 101, 11, 2, 10]
    assert params.images[0].start_idx == 2

    # 标签多于图片、图片多于标签、无图却含标签均应报错且不修改 start_idx
    for ids, images in (
        ([1, 10, 11, 10, 11], [(100, 2)]),
        ([1, 10, 11], [(100, 2), (200, 2)]),
        ([1, 10, 11], []),
    ):
        bad_params = make_params(images=images)
        with pytest.raises(InvalidRequestError, match="invalid image tag num"):
            tokenizer.expand_multimodal_token_ids(
                prompt_ids=np.array(ids, dtype=np.int64), multimodal_params=bad_params
            )
        assert all(img.start_idx is None for img in bad_params.images)

    raw = np.array([1, 10, 11], dtype=np.int64)
    assert tokenizer.expand_multimodal_token_ids(prompt_ids=raw, multimodal_params=None) is raw


def test_gemma3_gemma4_internvl_qwenvl_two_step_expand_and_count_validation():
    # Gemma3：先纯文本 encode_to_numpy，再 expand_multimodal_token_ids
    gemma3 = make_tokenizer(Gemma3Tokenizer, [])
    gemma3.tokenizer.side_effect = [SimpleNamespace(input_ids=[1]), SimpleNamespace(input_ids=[2])]
    gemma3.boi_token = "<image>"
    gemma3.boi_token_index, gemma3.eoi_token_index = 10, 11
    gemma3.image_length = gemma3.mm_tokens_per_image = 2
    gemma3_ids = encode_to_numpy(tokenizer=gemma3, prompt="a<image>b")
    assert gemma3_ids.tolist() == [1, 10, 2]
    gemma3_params = make_params(images=[(100, 2)])
    assert gemma3.expand_multimodal_token_ids(prompt_ids=gemma3_ids, multimodal_params=gemma3_params).tolist() == [
        1,
        10,
        100,
        101,
        11,
        2,
    ]
    assert gemma3_params.images[0].start_idx == 2
    with pytest.raises(InvalidRequestError, match="invalid image tag num"):
        gemma3.expand_multimodal_token_ids(prompt_ids=gemma3_ids, multimodal_params=make_params(images=[]))

    # Gemma4：连续 image_token_index 占位段展开与数量校验
    gemma4 = make_tokenizer(Gemma4Tokenizer, [])
    gemma4.tokenizer.side_effect = lambda text, **kwargs: SimpleNamespace(input_ids=[1, 12, 12, 2])
    gemma4.bos_token_id = None
    gemma4.boi_token_index, gemma4.eoi_token_index, gemma4.image_token_index = 10, 11, 12
    gemma4_ids = encode_to_numpy(tokenizer=gemma4, prompt="a<img_pad>b", add_special_tokens=False)
    assert gemma4_ids.tolist() == [1, 12, 12, 2]
    gemma4_params = make_params(images=[(100, 3)])
    assert gemma4.expand_multimodal_token_ids(prompt_ids=gemma4_ids, multimodal_params=gemma4_params).tolist() == [
        1,
        10,
        100,
        101,
        102,
        11,
        2,
    ]
    assert gemma4_params.images[0].start_idx == 2
    with pytest.raises(InvalidRequestError, match="invalid image tag num"):
        gemma4.expand_multimodal_token_ids(prompt_ids=gemma4_ids, multimodal_params=make_params(images=[]))

    # InternVL：同时支持图像和音频单遍展开与数量校验
    internvl = make_tokenizer(InternvlTokenizer, [1, 10, 11, 2, 20, 21, 3])
    internvl_ids = encode_to_numpy(tokenizer=internvl, prompt="a<image>b<audio></audio>c", add_special_tokens=False)
    internvl_params = make_params(images=[(100, 2)], audios=[(200, 3)])
    assert internvl.expand_multimodal_token_ids(
        prompt_ids=internvl_ids, multimodal_params=internvl_params
    ).tolist() == [
        1,
        10,
        100,
        101,
        11,
        2,
        20,
        200,
        201,
        202,
        21,
        3,
    ]
    assert internvl_params.images[0].start_idx == 2
    assert internvl_params.audios[0].start_idx == 7
    with pytest.raises(InvalidRequestError, match="invalid audio tag num"):
        internvl.expand_multimodal_token_ids(prompt_ids=internvl_ids, multimodal_params=make_params(images=[(100, 2)]))

    # QWenVL：<img>url</img> 区间展开与数量校验
    qwenvl = make_tokenizer(QWenVLTokenizer, [1, 10, 99, 98, 11, 2])
    qwenvl.tokenizer.tokenizer = qwenvl.tokenizer
    qwenvl.image_start_tag, qwenvl.image_end_tag = "<img>", "</img>"
    qwenvl.image_length = 2
    qwenvl_ids = encode_to_numpy(tokenizer=qwenvl, prompt="a<img>url</img>b")
    qwenvl_params = make_params(images=[(100, 2)])
    assert qwenvl.expand_multimodal_token_ids(prompt_ids=qwenvl_ids, multimodal_params=qwenvl_params).tolist() == [
        1,
        10,
        100,
        101,
        11,
        2,
    ]
    assert qwenvl_params.images[0].start_idx == 2
    with pytest.raises(InvalidRequestError, match="invalid image tag num"):
        qwenvl.expand_multimodal_token_ids(prompt_ids=qwenvl_ids, multimodal_params=make_params(images=[]))


def test_httpserver_manager_encode_uses_expand_multimodal_token_ids_for_str_prompt():
    tokenizer = make_tokenizer(NeoChatTokenizer, [1, 10, 11, 2])
    manager = object.__new__(HttpServerManager)
    manager.enable_multimodal = True
    manager.pd_mode = NodeRole.NORMAL
    manager.max_req_total_len = 128
    manager.args = SimpleNamespace(detail_log=False)
    manager.tokenizer = tokenizer
    manager._alloc_multimodal_resources = AsyncMock()

    params = SamplingParams()
    params.init(None, add_special_tokens=False)
    multimodal = make_params(images=[(100, 2)])
    multimodal.verify_resource_limits = Mock()

    encoded = asyncio.run(manager._encode("a<image>b", multimodal, params))
    assert isinstance(encoded, np.ndarray) and encoded.dtype == np.int64
    assert encoded.tolist() == [1, 10, 100, 101, 11, 2]
    assert multimodal.images[0].start_idx == 2
    tokenizer.tokenizer.encode.assert_called_once_with("a<img></img>b", add_special_tokens=False)
    multimodal.verify_resource_limits.assert_called_once()
    manager._alloc_multimodal_resources.assert_awaited_once_with(multimodal, params)
