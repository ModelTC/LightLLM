from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from lightllm.models.qwen2_vl.model import QWen2VLTokenizer
from lightllm.models.qwen3_vl.model import QWen3VLTokenizer
from lightllm.utils.error_utils import InvalidRequestError


@pytest.fixture(params=[QWen2VLTokenizer, QWen3VLTokenizer])
def tokenizer(request):
    instance = request.param.__new__(request.param)
    instance.tokenizer = Mock()
    instance.image_start_id = 10
    instance.image_end_id = 11
    instance.image_token_id = 12
    return instance


def test_image_expansion(tokenizer):
    images = [SimpleNamespace(token_id=100, token_num=2), SimpleNamespace(token_id=200, token_num=3)]
    prompt = np.array([1, 10, 12, 11, 2, 10, 11, 3], dtype=np.int64)
    expanded = tokenizer.expand_multimodal_token_ids(prompt, SimpleNamespace(images=images))
    assert isinstance(expanded, np.ndarray) and expanded.dtype == np.int64
    assert expanded.tolist() == [
        1,
        10,
        100,
        101,
        11,
        2,
        10,
        200,
        201,
        202,
        11,
        3,
    ]
    assert [image.start_idx for image in images] == [2, 7]
    assert prompt.tolist() == [1, 10, 12, 11, 2, 10, 11, 3]
    passthrough = tokenizer.expand_multimodal_token_ids(prompt, None)
    assert passthrough is prompt


@pytest.mark.parametrize("prompt,image_count", [([10, 12, 11], 0), ([10, 11, 10, 11], 1), ([1], 1)])
def test_image_count_mismatch(tokenizer, prompt, image_count):
    images = [SimpleNamespace(token_id=100, token_num=2) for _ in range(image_count)]
    with pytest.raises(InvalidRequestError, match="invalid image tag num"):
        tokenizer.expand_multimodal_token_ids(np.array(prompt, dtype=np.int64), SimpleNamespace(images=images))
    assert all(not hasattr(image, "start_idx") for image in images)


@pytest.mark.parametrize("prompt", [[10], [10, 12], [10, 1, 11], [10, 10, 11]])
def test_invalid_image_sequence(tokenizer, prompt):
    with pytest.raises(InvalidRequestError, match="image"):
        tokenizer.expand_multimodal_token_ids(np.array(prompt, dtype=np.int64), SimpleNamespace(images=[]))


def test_non_str_encode_and_non_array_expand_rejected(tokenizer):
    with pytest.raises(ValueError, match="Unsupported prompt type"):
        tokenizer.encode([1, 10, 12, 11])
    with pytest.raises(ValueError, match="Unsupported prompt type"):
        tokenizer.encode(np.array([1, 10, 12, 11], dtype=np.int64))
    with pytest.raises(AssertionError):
        tokenizer.expand_multimodal_token_ids([1, 10, 12, 11], None)


def test_text_and_encode_options(tokenizer):
    tokenizer.tokenizer.encode.return_value = [1, 12, 2]
    encoded = tokenizer.encode("text", add_special_tokens=False)
    assert isinstance(encoded, np.ndarray) and encoded.dtype == np.int64
    assert encoded.tolist() == [1, 12, 2]
    tokenizer.tokenizer.encode.assert_called_once_with("text", add_special_tokens=False)
    expanded = tokenizer.expand_multimodal_token_ids(prompt_ids=encoded, multimodal_params=SimpleNamespace(images=[]))
    assert expanded.tolist() == [1, 12, 2]


def test_encode_without_multimodal_params_skips_multimodal_checks(tokenizer):
    # 例如 stop_seq_match 截断 prompt 尾部或 /tokens 计长度时，不传 multimodal_params 不应触发多模态标签校验
    tokenizer.tokenizer.encode.return_value = [1, 10, 12]
    encoded = tokenizer.encode("truncated_tail", add_special_tokens=False)
    assert isinstance(encoded, np.ndarray) and encoded.dtype == np.int64
    assert encoded.tolist() == [1, 10, 12]


def test_unpaired_image_end_tokens(tokenizer):
    assert tokenizer.expand_multimodal_token_ids(
        np.array([1, 11, 2], dtype=np.int64), SimpleNamespace(images=[])
    ).tolist() == [1, 11, 2]
    images = [SimpleNamespace(token_id=100, token_num=2), SimpleNamespace(token_id=200, token_num=1)]
    prompt = np.array([11, 1, 10, 12, 11, 11, 2, 10, 11, 11], dtype=np.int64)
    assert tokenizer.expand_multimodal_token_ids(prompt, SimpleNamespace(images=images)).tolist() == [
        11,
        1,
        10,
        100,
        101,
        11,
        11,
        2,
        10,
        200,
        11,
        11,
    ]
    assert tokenizer.expand_multimodal_token_ids(prompt, None) is prompt


def test_qwen2_vl_and_omni_image_processor_size_compat():
    from lightllm.models.qwen3_omni_moe_thinker.model import QWen3OmniTokenizer

    cfg = {
        "vision_start_token_id": 10,
        "vision_end_token_id": 11,
        "image_token_id": 12,
        "audio_start_token_id": 20,
        "audio_end_token_id": 21,
        "audio_token_id": 22,
    }
    ip_v4 = SimpleNamespace(min_pixels=3136, max_pixels=1605632, patch_size=14, merge_size=2)
    ip_v5 = SimpleNamespace(size={"shortest_edge": 3136, "longest_edge": 1605632}, patch_size=14, merge_size=2)
    fe = SimpleNamespace(sampling_rate=16000, n_samples=480000, hop_length=160)

    for ip in (ip_v4, ip_v5):
        t_vl = QWen2VLTokenizer(tokenizer=None, image_processor=ip, model_cfg=cfg)
        assert (t_vl.min_pixel, t_vl.max_pixel) == (3136, 1605632)
        t_omni = QWen3OmniTokenizer(
            tokenizer=None, processor=SimpleNamespace(image_processor=ip, feature_extractor=fe), model_cfg=cfg
        )
        assert (t_omni.min_pixel, t_omni.max_pixel) == (3136, 1605632)
