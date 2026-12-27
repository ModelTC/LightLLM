import pytest

from lightllm.server.api_models import ChatCompletionRequest


def _make_req(**kwargs):
    base = {
        "model": "DeepSeek-V4.1-Flash-FP8",
        "messages": [{"role": "user", "content": "hello"}],
    }
    base.update(kwargs)
    return ChatCompletionRequest(**base)


def test_thinking_none_preserves_default():
    req = _make_req()
    assert req.thinking is None
    assert req.chat_template_kwargs is None
    assert req.reasoning_effort is None


def test_thinking_disabled_dict_disables_thinking_and_sets_effort_none():
    req = _make_req(thinking={"type": "disabled"})
    assert req.chat_template_kwargs == {"enable_thinking": False, "thinking": False}
    assert req.reasoning_effort == "none"


def test_thinking_enabled_and_adaptive_dict():
    for t_type in ("enabled", "adaptive"):
        req = _make_req(thinking={"type": t_type})
        assert req.chat_template_kwargs == {"enable_thinking": True, "thinking": True}
        assert req.reasoning_effort is None


def test_thinking_bool_values():
    req_off = _make_req(thinking=False)
    assert req_off.chat_template_kwargs == {"enable_thinking": False, "thinking": False}
    assert req_off.reasoning_effort == "none"

    req_on = _make_req(thinking=True)
    assert req_on.chat_template_kwargs == {"enable_thinking": True, "thinking": True}


def test_explicit_chat_template_kwargs_takes_precedence():
    req = _make_req(
        thinking={"type": "disabled"},
        chat_template_kwargs={"enable_thinking": True},
    )
    assert req.chat_template_kwargs["enable_thinking"] is True
    assert req.chat_template_kwargs["thinking"] is True
    assert req.reasoning_effort is None


def test_preserves_unrelated_chat_template_kwargs():
    req = _make_req(
        thinking={"type": "disabled"},
        chat_template_kwargs={"drop_thinking": False},
    )
    assert req.chat_template_kwargs == {
        "drop_thinking": False,
        "enable_thinking": False,
        "thinking": False,
    }
    assert req.reasoning_effort == "none"


def test_unknown_thinking_type_is_noop():
    req = _make_req(thinking={"type": "unknown"})
    assert req.chat_template_kwargs is None
    assert req.reasoning_effort is None
