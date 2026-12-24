import time
from typing_extensions import deprecated
import uuid

from pydantic import BaseModel, Field, JsonValue, field_validator, model_validator
from typing import Annotated, Any, Dict, List, Optional, Union, Literal, ClassVar

from lightllm.utils.config_utils import get_generation_config_dict

MAX_SEED = (1 << 63) - 1

# Optional sampling fields with a non-null default. OpenAI clients may send null for these to mean "not set",
# so null is treated like an omitted field: the declared or generation-config default applies instead of
# None reaching SamplingParams, which cannot store it.
_NULL_AS_OMITTED_SAMPLING_FIELDS = frozenset(
    {
        "temperature",
        "top_p",
        "n",
        "best_of",
        "presence_penalty",
        "frequency_penalty",
        "do_sample",
        "top_k",
        "repetition_penalty",
        "ignore_eos",
    }
)


def _drop_null_sampling_fields(data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value for key, value in data.items() if value is not None or key not in _NULL_AS_OMITTED_SAMPLING_FIELDS
    }


class ImageURL(BaseModel):
    url: str


class AudioURL(BaseModel):
    url: str


class MessageContent(BaseModel):
    type: str
    text: Optional[str] = None
    image_url: Optional[ImageURL] = None
    audio_url: Optional[AudioURL] = None


class Message(BaseModel):
    role: str
    content: Union[str, List[MessageContent]]


class Function(BaseModel):
    """Function descriptions."""

    name: str = Field(min_length=1)
    description: Optional[str] = Field(default=None, examples=[None])
    parameters: Optional[dict] = None


class Tool(BaseModel):
    """Function wrapper."""

    type: str = Field(default="function", examples=["function"])
    function: Function


class ToolChoiceFuncName(BaseModel):
    """The name of tool choice function."""

    name: str = Field(min_length=1)


class ToolChoice(BaseModel):
    """The tool choice definition."""

    function: ToolChoiceFuncName
    type: Literal["function"] = Field(default="function", examples=["function"])


class StreamOptions(BaseModel):
    include_usage: Optional[bool] = False


class ThinkingConfig(BaseModel):
    type: Literal["enabled", "disabled"]
    # 可选的思考 token 预算上限（严格整数，范围 [0, 2147483647]）；仅在启用思考且未显式传入
    # thinking_token_budget 时，由 ChatCompletionRequest.sync_thinking_chat_template_kwargs
    # 转发给 thinking_token_budget，并由后续预算校验与采样约束消费；禁用思考时仅校验取值。
    budget_tokens: Optional[int] = Field(default=None, ge=0, le=2 ** 31 - 1, strict=True)


class JsonSchemaResponseFormat(BaseModel):
    name: str
    description: Optional[str] = None
    # schema is the field in openai but that causes conflicts with pydantic so
    # instead use json_schema with an alias
    json_schema: Optional[dict[str, Any]] = Field(default=None, alias="schema")
    strict: Optional[bool] = None


class ResponseFormat(BaseModel):
    # type must be "json_schema", "json_object", or "text"
    type: Literal["text", "json_object", "json_schema"]
    json_schema: Optional[JsonSchemaResponseFormat] = None


class FunctionResponse(BaseModel):
    """Function response."""

    name: Optional[str] = None
    arguments: Optional[str] = None


class ToolCall(BaseModel):
    """Tool call response."""

    id: Optional[str] = None
    index: Optional[int] = None
    type: Optional[Literal["function"]] = None
    function: FunctionResponse


class FunctionCallParam(FunctionResponse):
    arguments: JsonValue = None


class ToolCallParam(ToolCall):
    function: FunctionCallParam


class ChatCompletionMessageGenericParam(BaseModel):
    role: Literal["system", "assistant", "tool", "function"]
    content: Union[str, List[MessageContent], None] = Field(default=None)
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
    reasoning: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCallParam]] = Field(default=None, examples=[None])

    @field_validator("role", mode="before")
    @classmethod
    def _normalize_role(cls, v):
        if isinstance(v, str):
            v_lower = v.lower()
            if v_lower not in {"system", "assistant", "tool", "function"}:
                raise ValueError(
                    "'role' must be one of 'system', 'assistant', 'tool', or 'function' (case-insensitive)."
                )
            return v_lower
        raise ValueError("'role' must be a string")

    @model_validator(mode="after")
    def require_message_content(self):
        if self.role in ("system", "tool") and self.content is None:
            raise ValueError(f"{self.role} messages require content")
        return self


ChatCompletionMessageParam = Union[ChatCompletionMessageGenericParam, Message]


class CompletionRequest(BaseModel):
    model: str
    # prompt: string or tokens
    prompt: Union[str, List[str], List[int], List[List[int]]]
    suffix: Optional[str] = None
    max_tokens: Optional[int] = Field(
        default=65536, deprecated="max_tokens is deprecated, please use max_completion_tokens instead"
    )
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    stream: Optional[bool] = False
    stream_options: Optional[StreamOptions] = None
    logprobs: Optional[int] = None
    echo: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    include_stop_str_in_output: bool = False
    presence_penalty: Optional[float] = 0.0
    frequency_penalty: Optional[float] = 0.0
    best_of: Optional[int] = 1
    logit_bias: Optional[Dict[str, float]] = None
    user: Optional[str] = None
    response_format: Optional[ResponseFormat] = Field(
        default=None,
        description=(
            "Similar to chat completion, this parameter specifies the format "
            "of output. Only {'type': 'json_object'}, {'type': 'json_schema'}"
            ", or {'type': 'text' } is supported."
        ),
    )

    # Additional parameters supported by LightLLM
    do_sample: Optional[bool] = True
    top_k: Optional[int] = -1
    repetition_penalty: Optional[float] = 1.0
    ignore_eos: Optional[bool] = False
    seed: Optional[int] = Field(default=None, ge=-1, le=MAX_SEED)

    # Class variables to store loaded default values
    _loaded_defaults: ClassVar[Dict[str, Any]] = {}

    @classmethod
    def load_generation_cfg(cls, weight_dir: str):
        """Load default values from model generation config."""
        try:
            generation_cfg = get_generation_config_dict(weight_dir)
            cls._loaded_defaults = {
                "do_sample": generation_cfg.get("do_sample", True),
                "presence_penalty": generation_cfg.get("presence_penalty", 0.0),
                "frequency_penalty": generation_cfg.get("frequency_penalty", 0.0),
                "repetition_penalty": generation_cfg.get("repetition_penalty", 1.0),
                "temperature": generation_cfg.get("temperature", 1.0),
                "top_p": generation_cfg.get("top_p", 1.0),
                "top_k": generation_cfg.get("top_k", -1),
            }
            # Remove None values
            cls._loaded_defaults = {k: v for k, v in cls._loaded_defaults.items() if v is not None}
        except Exception:
            pass

    @model_validator(mode="before")
    @classmethod
    def apply_loaded_defaults(cls, data: Any):
        """Apply loaded default values if field is not provided. A null sampling field counts as not provided."""
        if isinstance(data, dict):
            data = _drop_null_sampling_fields(data)
        if isinstance(data, dict) and cls._loaded_defaults:
            for key, value in cls._loaded_defaults.items():
                if key not in data:
                    data[key] = value
        return data


class ChatCompletionRequest(BaseModel):
    model: str = "default"
    messages: List[ChatCompletionMessageParam]
    function_call: Optional[str] = "none"
    temperature: Optional[float] = 1
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    stream: Optional[bool] = False
    stream_options: Optional[StreamOptions] = None
    stop: Optional[Union[str, List[str]]] = None
    include_stop_str_in_output: bool = False
    max_tokens: Optional[int] = Field(
        default=65536, deprecated="max_tokens is deprecated, please use max_completion_tokens instead"
    )
    max_completion_tokens: Optional[int] = None
    presence_penalty: Optional[float] = 0.0
    frequency_penalty: Optional[float] = 0.0
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: Optional[bool] = Field(default=False, strict=True)
    top_logprobs: Optional[int] = Field(default=None, ge=0, le=20, strict=True)
    user: Optional[str] = None
    response_format: Optional[ResponseFormat] = Field(
        default=None,
        description=(
            "Similar to chat completion, this parameter specifies the format "
            "of output. Only {'type': 'json_object'}, {'type': 'json_schema'}"
            ", or {'type': 'text' } is supported."
        ),
    )

    # OpenAI Adaptive parameters for tool call
    tools: Optional[List[Tool]] = Field(default=None, examples=[None])
    tool_choice: Union[ToolChoice, Literal["auto", "required", "none"]] = Field(
        default="auto", examples=["none"]
    )  # noqa
    parallel_tool_calls: Optional[bool] = True

    # OpenAI parameters for reasoning and others
    thinking: Optional[ThinkingConfig] = None
    reasoning_effort: Optional[
        Union[
            Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"],
            Annotated[int, Field(strict=True, ge=1, le=100)],
        ]
    ] = None
    thinking_token_budget: Optional[int] = Field(default=None, ge=-1, le=2 ** 31 - 1, strict=True)
    chat_template_kwargs: Optional[Dict] = None
    separate_reasoning: Optional[bool] = True
    stream_reasoning: Optional[bool] = False

    # Additional parameters supported by LightLLM
    do_sample: Optional[bool] = True
    top_k: Optional[int] = -1
    repetition_penalty: Optional[float] = 1.0
    ignore_eos: Optional[bool] = False
    seed: Optional[int] = Field(default=None, ge=-1, le=MAX_SEED)
    role_settings: Optional[Dict[str, str]] = None
    character_settings: Optional[List[Dict[str, str]]] = None

    # Class variables to store loaded default values
    _loaded_defaults: ClassVar[Dict[str, Any]] = {}

    @classmethod
    def load_generation_cfg(cls, weight_dir: str):
        """Load default values from model generation config."""
        try:
            generation_cfg = get_generation_config_dict(weight_dir)
            cls._loaded_defaults = {
                "do_sample": generation_cfg.get("do_sample", True),
                "presence_penalty": generation_cfg.get("presence_penalty", 0.0),
                "frequency_penalty": generation_cfg.get("frequency_penalty", 0.0),
                "repetition_penalty": generation_cfg.get("repetition_penalty", 1.0),
                "temperature": generation_cfg.get("temperature", 1.0),
                "top_p": generation_cfg.get("top_p", 1.0),
                "top_k": generation_cfg.get("top_k", -1),
            }
            # Remove None values
            cls._loaded_defaults = {k: v for k, v in cls._loaded_defaults.items() if v is not None}
        except Exception:
            pass

    @model_validator(mode="before")
    @classmethod
    def apply_loaded_defaults(cls, data: Any):
        """Apply loaded default values if field is not provided. A null sampling field counts as not provided."""
        if isinstance(data, dict):
            data = _drop_null_sampling_fields(data)
        if isinstance(data, dict) and cls._loaded_defaults:
            for key, value in cls._loaded_defaults.items():
                if key not in data:
                    data[key] = value
        return data

    @model_validator(mode="after")
    def sync_thinking_chat_template_kwargs(self):
        """Use one explicit switch for both prompt rendering and reasoning parsing."""
        kwargs = self.chat_template_kwargs or {}
        top_enabled = self.thinking.type == "enabled" if self.thinking is not None else None
        kwargs_enabled = None
        for key in ("thinking", "enable_thinking"):
            if key in kwargs:
                value = kwargs[key]
                if not isinstance(value, bool):
                    raise ValueError(f"chat_template_kwargs.{key} must be a boolean")
                if kwargs_enabled is not None and value != kwargs_enabled:
                    raise ValueError("Explicit thinking settings must agree")
                kwargs_enabled = value

        # Top-level explicit thinking overrides chat_template_kwargs defaults.
        enabled = top_enabled if top_enabled is not None else kwargs_enabled
        if enabled is None and self.reasoning_effort is not None:
            enabled = self.reasoning_effort != "none"
        if enabled is not None:
            self.chat_template_kwargs = {**kwargs, "thinking": enabled, "enable_thinking": enabled}
        if (
            enabled
            and self.thinking is not None
            and self.thinking.budget_tokens is not None
            and self.thinking_token_budget is None
        ):
            # Explicit thinking_token_budget takes precedence over thinking.budget_tokens.
            self.thinking_token_budget = self.thinking.budget_tokens
        return self

    @model_validator(mode="after")
    def validate_logprobs(self):
        if self.top_logprobs is not None and self.logprobs is not True:
            raise ValueError("top_logprobs requires logprobs=true")
        return self


class PromptTokensDetails(BaseModel):
    cached_tokens: int = 0
    audio_tokens: int = 0


class CompletionTokensDetails(BaseModel):
    reasoning_tokens: int = 0


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: Optional[int] = 0
    total_tokens: int = 0
    prompt_tokens_details: Optional[PromptTokensDetails] = None
    completion_tokens_details: Optional[CompletionTokensDetails] = None


class ChatMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    reasoning: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = Field(default=None, examples=[None])


class ChatTopLogprob(BaseModel):
    token: str
    logprob: float
    bytes: Optional[List[int]]


class ChatTokenLogprob(ChatTopLogprob):
    top_logprobs: List[ChatTopLogprob]


class ChatLogprobs(BaseModel):
    content: Optional[List[ChatTokenLogprob]] = None
    reasoning_content: Optional[List[ChatTokenLogprob]] = None


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: ChatMessage
    logprobs: Optional[ChatLogprobs] = None
    finish_reason: Optional[Literal["stop", "length", "tool_calls"]] = None


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: UsageInfo

    @field_validator("id", mode="before")
    def ensure_id_is_str(cls, v):
        return str(v)


class DeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = Field(default=None, examples=[None])
    reasoning: Optional[str] = None
    reasoning_content: Optional[str] = None


class ChatCompletionStreamResponseChoice(BaseModel):
    index: int
    delta: DeltaMessage
    logprobs: Optional[ChatLogprobs] = None
    finish_reason: Optional[Literal["stop", "length", "tool_calls"]] = None


class ChatCompletionStreamResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionStreamResponseChoice]
    usage: Optional[UsageInfo] = None

    @field_validator("id", mode="before")
    def ensure_id_is_str(cls, v):
        return str(v)


class CompletionLogprobs(BaseModel):
    tokens: List[str] = []
    token_logprobs: List[Optional[float]] = []
    top_logprobs: List[Optional[Dict[str, float]]] = []
    text_offset: List[int] = []


class CompletionChoice(BaseModel):
    text: str
    index: int
    logprobs: Optional["CompletionLogprobs"] = None
    finish_reason: Optional[Literal["stop", "length"]] = None


class CompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{uuid.uuid4().hex}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionChoice]
    usage: UsageInfo

    @field_validator("id", mode="before")
    def ensure_id_is_str(cls, v):
        return str(v)


class CompletionStreamChoice(BaseModel):
    text: str
    index: int
    logprobs: Optional[Dict] = None
    finish_reason: Optional[Literal["stop", "length"]] = None


class CompletionStreamResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{uuid.uuid4().hex}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionStreamChoice]
    usage: Optional[UsageInfo] = None

    @field_validator("id", mode="before")
    def ensure_id_is_str(cls, v):
        return str(v)


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "lightllm"
    max_model_len: Optional[int] = None


class ModelListResponse(BaseModel):
    object: str = "list"
    data: List[ModelCard]
