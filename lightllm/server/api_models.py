import time
from typing_extensions import deprecated
import uuid

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Annotated, Any, Dict, List, Optional, Union, Literal, ClassVar

from lightllm.utils.config_utils import get_generation_config_diff_dict

MAX_SEED = (1 << 63) - 1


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

    name: Optional[str] = None
    description: Optional[str] = Field(default=None, examples=[None])
    parameters: Optional[dict] = None


class Tool(BaseModel):
    """Function wrapper."""

    type: str = Field(default="function", examples=["function"])
    function: Function


class ToolChoiceFuncName(BaseModel):
    """The name of tool choice function."""

    name: Optional[str] = None


class ToolChoice(BaseModel):
    """The tool choice definition."""

    function: ToolChoiceFuncName
    type: Literal["function"] = Field(default="function", examples=["function"])


class StreamOptions(BaseModel):
    include_usage: Optional[bool] = False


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


class ChatCompletionMessageGenericParam(BaseModel):
    role: Literal["system", "assistant", "tool", "function"]
    phase: Optional[Literal["commentary", "final_answer"]] = None
    content: Union[str, List[MessageContent], None] = Field(default=None)
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
    reasoning: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = Field(default=None, examples=[None])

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
            generation_cfg = get_generation_config_diff_dict(weight_dir)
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
        """Apply loaded default values if field is not provided."""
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
    reasoning_effort: Optional[
        Union[
            Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"],
            Annotated[int, Field(strict=True, ge=1, le=100)],
        ]
    ] = None
    thinking: Optional[Union[bool, Dict[str, Any]]] = None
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
            generation_cfg = get_generation_config_diff_dict(weight_dir)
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
        """Apply loaded default values if field is not provided."""
        if isinstance(data, dict) and cls._loaded_defaults:
            for key, value in cls._loaded_defaults.items():
                if key not in data:
                    data[key] = value
        return data

    @model_validator(mode="after")
    def sync_thinking_chat_template_kwargs(self):
        """Resolve thinking/reasoning_effort and mirror the thinking template aliases."""
        thinking_enabled: Optional[bool] = None
        if isinstance(self.thinking, bool):
            thinking_enabled = self.thinking
        elif isinstance(self.thinking, dict):
            t_type = self.thinking.get("type")
            if t_type == "disabled":
                thinking_enabled = False
            elif t_type in ("enabled", "adaptive"):
                thinking_enabled = True

        if thinking_enabled is not None:
            if self.chat_template_kwargs is None:
                self.chat_template_kwargs = {}
            if "thinking" not in self.chat_template_kwargs and "enable_thinking" not in self.chat_template_kwargs:
                self.chat_template_kwargs["enable_thinking"] = thinking_enabled
                self.chat_template_kwargs["thinking"] = thinking_enabled
                if not thinking_enabled and self.reasoning_effort is None:
                    self.reasoning_effort = "none"

        if self.reasoning_effort is not None:
            if self.chat_template_kwargs is None:
                self.chat_template_kwargs = {}
            if "thinking" not in self.chat_template_kwargs and "enable_thinking" not in self.chat_template_kwargs:
                self.chat_template_kwargs["enable_thinking"] = self.reasoning_effort != "none"

        if not self.chat_template_kwargs:
            return self
        if "thinking" not in self.chat_template_kwargs and "enable_thinking" in self.chat_template_kwargs:
            self.chat_template_kwargs["thinking"] = self.chat_template_kwargs["enable_thinking"]
        elif "enable_thinking" not in self.chat_template_kwargs and "thinking" in self.chat_template_kwargs:
            self.chat_template_kwargs["enable_thinking"] = self.chat_template_kwargs["thinking"]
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


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Optional[Literal["stop", "length", "tool_calls", "error", "abort"]] = None
    stop_reason: Optional[str] = Field(default=None, exclude=True)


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
    finish_reason: Optional[Literal["stop", "length", "tool_calls", "error", "abort"]] = None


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
