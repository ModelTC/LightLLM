"""Tokenizer entry points must not eagerly load unrelated model implementations."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_qwen4_eos_uses_generation_config(tmp_path):
    from lightllm.utils.config_utils import get_eos_token_ids

    config = {"model_type": "qwen4_moe", "text_config": {"eos_token_id": 248044}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    generation = tmp_path / "generation_config.json"
    generation.write_text(json.dumps({"eos_token_id": [248046, 248044]}))
    assert get_eos_token_ids(str(tmp_path)) == [248046, 248044]

    generation.unlink()
    assert get_eos_token_ids(str(tmp_path)) == [248044]


@pytest.mark.parametrize("wrapped", [False, True])
def test_chat_template_uses_existing_tokenizer(monkeypatch, tmp_path, wrapped):
    from lightllm.server import build_prompt

    template_path = tmp_path / "chat.jinja"
    template_path.write_text("{{ messages[0]['content'] }}")
    base = SimpleNamespace(chat_template="default")
    tokenizer = SimpleNamespace(tokenizer=base) if wrapped else base
    monkeypatch.setattr(build_prompt, "tokenizer", None)

    build_prompt.init_tokenizer(SimpleNamespace(model_dir=str(tmp_path), chat_template=str(template_path)), tokenizer)

    assert build_prompt.tokenizer is tokenizer
    assert base.chat_template == template_path.read_text()


@pytest.mark.parametrize("model_type", ["deepseek_v32", "deepseek_v3"])
def test_deepseek_bytelevel_checkpoint_preserves_whitespace(tmp_path: Path, model_type: str) -> None:
    from tokenizers import Tokenizer, decoders, pre_tokenizers, trainers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast
    from lightllm.server.tokenizer import get_tokenizer

    text = "Question: What is 2 + 3?\nAnswer: #### 5"
    backend = Tokenizer(BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        [text],
        trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<unk>"],
        ),
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    fast.save_pretrained(tmp_path)
    # 真实 DeepSeek checkpoint 声明 LlamaTokenizerFast，但实际编码和解码均为 ByteLevel。
    config_path = tmp_path / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config.update(tokenizer_class="LlamaTokenizerFast", legacy=True)
    config_path.write_text(json.dumps(config))
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "architectures": ["DeepseekV3ForCausalLM"],
            }
        )
    )

    tokenizer = get_tokenizer(str(tmp_path))
    expected_ids = backend.encode(text).ids
    assert tokenizer.encode(text, add_special_tokens=False) == expected_ids
    assert tokenizer.decode(expected_ids, skip_special_tokens=True) == text


@pytest.mark.parametrize("model_type", ["llama", "deepseek_v32", "deepseek_v4"])
def test_tokenizer_imports_are_isolated(model_type):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import json
from pathlib import Path
import sys
import tempfile
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoConfig, PreTrainedTokenizerFast

model_type = sys.argv[1]
class RejectUnrelatedModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("lightllm.models."):
            allowed = {"lightllm.models.registry", "lightllm.models.draft_registry", "lightllm.models.builtin"}
            if model_type == "deepseek_v32":
                allowed.update({
                    "lightllm.models.deepseek3_2",
                    "lightllm.models.deepseek3_2.tokenizer",
                    "lightllm.models.deepseek3_2.encoding_dsv32",
                })
            if model_type == "deepseek_v4":
                allowed.update({"lightllm.models.deepseek_v4", "lightllm.models.deepseek_v4.tokenizer"})
            if fullname not in allowed:
                raise AssertionError("Unexpected model import: " + fullname)
sys.meta_path.insert(0, RejectUnrelatedModels())
from lightllm.server import tokenizer as module
assert not any(name.startswith("lightllm.models.") for name in sys.modules)

with tempfile.TemporaryDirectory() as directory:
    fast = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"hello": 0, "[UNK]": 1}, unk_token="[UNK]")))
    fast.save_pretrained(directory)
    Path(directory, "config.json").write_text(json.dumps({
        "model_type": model_type, "architectures": ["LlamaForCausalLM"],
    }))
    tokenizer = module.get_tokenizer(directory)
    assert tokenizer.encode("hello") == [0]
    if model_type == "deepseek_v32":
        assert AutoConfig.for_model("deepseek_v32").model_type == "deepseek_v32"
        assert tokenizer.__class__.__module__ == "lightllm.models.deepseek3_2.tokenizer"
        prompt = tokenizer.apply_chat_template(messages=[{"role": "user", "content": "hello"}])
        assert "hello" in prompt
        thinking_prompt = tokenizer.apply_chat_template(
            messages=[{"role": "user", "content": "hello"}], thinking=True
        )
        assert "<think>" in thinking_prompt
        tool_prompt = tokenizer.apply_chat_template(
            messages=[{"role": "user", "content": "hello"}],
            tools=[{"name": "echo", "description": "Echo text", "parameters": {"type": "object"}}],
        )
        assert "<functions>" in tool_prompt and "echo" in tool_prompt
        assert "lightllm.models.deepseek3_2.model" not in sys.modules
""",
            model_type,
        ],
        cwd=ROOT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "config,module_name,class_name",
    [
        ({"model_type": "qwen", "visual": {}}, "qwen_vl.model", "QWenVLTokenizer"),
        ({"model_type": "qwen2_vl", "vision_config": {}}, "qwen2_vl.model", "QWen2VLTokenizer"),
        ({"model_type": "qwen2_5_vl", "vision_config": {}}, "qwen2_vl.model", "QWen2VLTokenizer"),
        ({"model_type": "qwen3_vl", "vision_config": {}}, "qwen3_vl.model", "QWen3VLTokenizer"),
        ({"model_type": "qwen3_vl_moe", "vision_config": {}}, "qwen3_vl.model", "QWen3VLTokenizer"),
        ({"model_type": "qwen4_moe", "vision_config": {}}, "qwen4_moe.tokenizer", "Qwen4MoeTokenizer"),
        ({"model_type": "qwen4_moe_text"}, "qwen4_moe.tokenizer", "Qwen4MoeTokenizer"),
        ({"model_type": "qwen3_5", "vision_config": {}}, "qwen3_5.model", "QWen3_5Tokenizer"),
        ({"model_type": "sensenova_loop", "vision_config": {}}, "qwen3_5.model", "QWen3_5Tokenizer"),
        ({"model_type": "qwen3_5_moe", "vision_config": {}}, "qwen3_5.model", "QWen3_5Tokenizer"),
        ({"thinker_config": {}}, "qwen3_omni_moe_thinker.model", "QWen3OmniTokenizer"),
        ({"model_type": "internvl_chat"}, "internvl.model", "InternvlTokenizer"),
        ({"model_type": "gemma3"}, "gemma3.model", "Gemma3Tokenizer"),
        ({"model_type": "gemma4"}, "gemma4.tokenizer", "Gemma4Tokenizer"),
        ({"model_type": "gemma4", "vision_config": {}}, "gemma4.tokenizer", "Gemma4Tokenizer"),
        ({"model_type": "neo_chat"}, "neo_chat_moe.model", "NeoChatTokenizer"),
    ],
)
def test_selected_tokenizer_wrapper_is_loaded(monkeypatch, config, module_name, class_name):
    import transformers
    from lightllm.server import tokenizer as module

    config = {"architectures": ["Example"], **config}
    base_tokenizer = object()
    monkeypatch.setattr(module.PretrainedConfig, "get_config_dict", lambda *a, **kw: (config, {}))
    monkeypatch.setattr(module.AutoTokenizer, "from_pretrained", lambda *a, **kw: base_tokenizer)
    processor = SimpleNamespace(image_processor=object())
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: processor)
    monkeypatch.setattr(transformers.AutoImageProcessor, "from_pretrained", lambda *a, **kw: processor.image_processor)
    vision = ModuleType("lightllm.models.qwen2_vl.vision_process")
    vision.Qwen2VLImageProcessor = SimpleNamespace(from_pretrained=lambda *a, **kw: processor.image_processor)
    monkeypatch.setitem(sys.modules, vision.__name__, vision)
    implementation = ModuleType("lightllm.models." + module_name)
    constructor = Mock()
    setattr(implementation, class_name, constructor)
    monkeypatch.setitem(sys.modules, implementation.__name__, implementation)

    assert module.get_tokenizer("local-checkpoint") is constructor.return_value
    constructor.assert_called_once()
    args, kwargs = constructor.call_args
    assert (args[0] if args else kwargs["tokenizer"]) is base_tokenizer
    assert (args[1] if len(args) > 1 else kwargs["model_cfg"]) is config.get("thinker_config", config)


def test_encode_to_numpy_and_expand_multimodal_token_ids():
    import numpy as np
    from lightllm.common.basemodel.multimodal_tokenizer import expand_token_spans
    from lightllm.models.deepseek_v4.tokenizer import DeepSeekV4Tokenizer
    from lightllm.models.qwen4_moe.tokenizer import Qwen4MoeTokenizer
    from lightllm.server.tokenizer import encode_to_numpy, validate_int64_token_array

    # encode_to_numpy 仅接受 str，非 str 直接报错
    mock_tok = SimpleNamespace(encode=Mock(return_value=[10, 20]))
    arr_from_str = encode_to_numpy(tokenizer=mock_tok, prompt="hi", add_special_tokens=False)
    assert isinstance(arr_from_str, np.ndarray) and arr_from_str.dtype == np.int64
    assert arr_from_str.tolist() == [10, 20]
    mock_tok.encode.assert_called_once_with("hi", add_special_tokens=False)
    with pytest.raises(ValueError, match="Unsupported prompt type"):
        encode_to_numpy(tokenizer=mock_tok, prompt=np.array([1, 2], dtype=np.int64))
    with pytest.raises(ValueError, match="Unsupported prompt type"):
        encode_to_numpy(tokenizer=mock_tok, prompt=[1, 2])

    # validate_int64_token_array 仅接受一维整型 np.ndarray
    arr_from_i32 = validate_int64_token_array(prompt_ids=np.array([1, 2, 3], dtype=np.int32))
    assert arr_from_i32.dtype == np.int64 and arr_from_i32.tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="Unsupported prompt_ids type"):
        validate_int64_token_array(prompt_ids=[1, 2, 3])
    with pytest.raises(ValueError, match="Unsupported np.ndarray prompt_ids"):
        validate_int64_token_array(prompt_ids=np.array([[1, 2]], dtype=np.int64))
    with pytest.raises(ValueError, match="Unsupported np.ndarray prompt_ids"):
        validate_int64_token_array(prompt_ids=np.array([1.5, 2.5]))

    expanded = expand_token_spans(
        origin_ids=np.array([1, 9, 2, 9, 3], dtype=np.int64),
        replacements=[(1, 2, 100, 2), (3, 4, 200, 3)],
    )
    assert expanded.dtype == np.int64 and expanded.tolist() == [1, 100, 101, 2, 200, 201, 202, 3]

    # DeepSeekV4Tokenizer：encode 仅接受 str，expand_multimodal_token_ids 独立处理 np.ndarray
    dsv4 = DeepSeekV4Tokenizer(
        SimpleNamespace(convert_tokens_to_ids=lambda _: 99, encode=Mock(return_value=[5, 6])), "/u"
    )
    assert dsv4.encode("ab").tolist() == [5, 6]
    assert dsv4.expand_multimodal_token_ids(prompt_ids=np.array([5, 6], dtype=np.int64)).tolist() == [5, 6]
    with pytest.raises(ValueError, match="Unsupported prompt type"):
        dsv4.encode(np.array([5, 6], dtype=np.int64))
    with pytest.raises(ValueError, match="Unsupported prompt_ids type"):
        dsv4.expand_multimodal_token_ids(prompt_ids=[5, 6])

    # Qwen4MoeTokenizer（纯文本路径）：encode 仅接受 str，expand_multimodal_token_ids 校验并透传 np.ndarray
    qwen4 = Qwen4MoeTokenizer(SimpleNamespace(encode=Mock(return_value=[7, 8])), "", {})
    out_str = qwen4.encode("cd", add_special_tokens=False)
    out_arr = qwen4.expand_multimodal_token_ids(prompt_ids=np.array([7, 8], dtype=np.int64))
    assert isinstance(out_str, np.ndarray) and out_str.dtype == np.int64 and out_str.tolist() == [7, 8]
    assert isinstance(out_arr, np.ndarray) and out_arr.dtype == np.int64 and out_arr.tolist() == [7, 8]
    with pytest.raises(ValueError, match="Unsupported prompt type"):
        qwen4.encode([7, 8])
