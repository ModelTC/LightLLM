import inspect
import weakref
from typing import Dict, Optional, Tuple, Union, List

from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast
from lightllm.server.embed_cache.utils import MULTIMODAL_TOKEN_ID_START
from .decode_req import DecodeReq

try:
    from lightllm.models.deepseek_v4.tokenizer import DeepSeekV4Tokenizer

    _DEEPSEEK_V4_DECODE = DeepSeekV4Tokenizer.decode
except Exception:
    _DEEPSEEK_V4_DECODE = None

_FAST_DECODE_HAS_SPACES_BETWEEN_SPECIAL_TOKENS = (
    "spaces_between_special_tokens" in inspect.signature(PreTrainedTokenizerFast._decode).parameters
)
_FAST_DECODER_CACHE_ATTR = "_lightllm_fast_rust_decoder_info"
_SINGLE_TOKEN_CACHE_MAX = 262144
_SINGLE_TOKEN_DECODE_CACHE: "weakref.WeakKeyDictionary[object, Dict[Tuple[bool, bool], Dict[int, str]]]" = (
    weakref.WeakKeyDictionary()
)


def _decode_single_token_id_cached(
    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    token_id: int,
    skip_special_tokens: bool,
    spaces_between_special_tokens: bool,
) -> str:
    mode_key = (bool(skip_special_tokens), bool(spaces_between_special_tokens))
    try:
        per_tok = _SINGLE_TOKEN_DECODE_CACHE.get(tokenizer)
        if per_tok is None:
            per_tok = {}
            _SINGLE_TOKEN_DECODE_CACHE[tokenizer] = per_tok
    except TypeError:
        return _decode_ids(tokenizer, [token_id], skip_special_tokens, spaces_between_special_tokens)

    cache = per_tok.get(mode_key)
    if cache is None:
        cache = {}
        per_tok[mode_key] = cache

    cached = cache.get(token_id)
    if cached is not None:
        return cached

    decoded = _decode_ids(tokenizer, [token_id], skip_special_tokens, spaces_between_special_tokens)
    if len(cache) < _SINGLE_TOKEN_CACHE_MAX:
        cache[token_id] = decoded
    return decoded


def _resolve_fast_rust_decoder(tokenizer) -> Optional[Tuple[object, Optional[int], Optional[int]]]:
    """Return (rust_backend, vision_vocab_size, vision_image_token_id) when direct Rust decode is bit-exact."""
    cached = getattr(tokenizer, _FAST_DECODER_CACHE_ATTR, False)
    if cached is not False:
        return cached

    info: Optional[Tuple[object, Optional[int], Optional[int]]] = None
    vision_vocab_size: Optional[int] = None
    vision_image_token_id: Optional[int] = None

    hf_tok = tokenizer
    if not isinstance(hf_tok, PreTrainedTokenizerFast):
        inner = getattr(hf_tok, "tokenizer", None)
        if (
            _DEEPSEEK_V4_DECODE is not None
            and isinstance(inner, PreTrainedTokenizerFast)
            and type(hf_tok).decode is _DEEPSEEK_V4_DECODE
        ):
            if getattr(hf_tok, "has_vision", False):
                model_config = getattr(hf_tok, "model_config", None) or {}
                if "vocab_size" not in model_config:
                    hf_tok = None
                else:
                    vision_vocab_size = model_config["vocab_size"]
                    vision_image_token_id = getattr(hf_tok, "image_token_id", None)
                    hf_tok = inner
            else:
                hf_tok = inner
        else:
            hf_tok = None

    if (
        hf_tok is not None
        and type(hf_tok).decode is PreTrainedTokenizerBase.decode
        and type(hf_tok)._decode is PreTrainedTokenizerFast._decode
    ):
        backend = getattr(hf_tok, "_tokenizer", None)
        if backend is not None and hasattr(backend, "decode"):
            clean_up = getattr(hf_tok, "clean_up_tokenization_spaces", True)
            skips_cleanup = not clean_up
            if not skips_cleanup and hasattr(
                hf_tok, "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output"
            ):
                # transformers >= 5.x skips clean_up_tokenization for BPE unless force-enabled.
                backend_model = getattr(backend, "model", None)
                skips_cleanup = (
                    type(backend_model).__name__ == "BPE"
                    and not hf_tok.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output
                )
            if skips_cleanup:
                info = (backend, vision_vocab_size, vision_image_token_id)

    try:
        setattr(tokenizer, _FAST_DECODER_CACHE_ATTR, info)
    except (AttributeError, TypeError):
        pass
    return info


def _decode_ids(
    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    token_ids: List[int],
    skip_special_tokens: bool,
    spaces_between_special_tokens: bool,
) -> str:
    if not _FAST_DECODE_HAS_SPACES_BETWEEN_SPECIAL_TOKENS or spaces_between_special_tokens:
        fast_info = _resolve_fast_rust_decoder(tokenizer)
        if fast_info is not None:
            backend, vision_vocab_size, vision_image_token_id = fast_info
            if vision_vocab_size is not None:
                token_ids = [
                    vision_image_token_id if int(tid) >= vision_vocab_size else int(tid) for tid in token_ids
                ]
            return backend.decode(token_ids, skip_special_tokens=skip_special_tokens)

    return tokenizer.decode(
        token_ids,
        skip_special_tokens=skip_special_tokens,
        spaces_between_special_tokens=spaces_between_special_tokens,
    )


def decode_token(
    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    decode_req: DecodeReq,
    new_token_id: int,
    eos_id: List[int],
) -> str:

    is_eos_id = new_token_id in eos_id
    if is_eos_id and not decode_req.req.sample_params.print_eos_token:
        return ""

    prefix_tokens, read_tokens = decode_req.get_decode_tokens()
    # 增量反分词会分别解码“已读前缀”和“前缀 + 新 token”，通过两者的文本差提取新增内容。
    # 初始解码窗口会保留 prompt 末尾的上下文（默认最多 5 个 token，由 LIGHTLLM_DECODE_PREFIX_LENGTH 配置），
    # 以正确处理分词边界和未完整的 UTF-8 字符。
    # 多模态 prompt 的末尾可能包含图片/音频缓存的虚拟 ID；这些 ID 从 MULTIMODAL_TOKEN_ID_START
    # 起分配，不属于文本词表，且可能超过底层 tokenizer 接受的整数范围，直接解码可能报错。
    # 因此，prefix_tokens 和 read_tokens 都要按同一规则过滤，保证两次解码使用一致的文本上下文。
    # 注意：
    # 1. 只过滤本次传给 tokenizer 的局部列表，不修改共享内存、prompt_ids 或 output_ids。
    #    prefix_offset/read_offset 和 input_len 都基于原始 token 序列（包含虚拟 ID）；
    #    不能用过滤后的 token 数推进 offset，否则后续会读取错误的位置，导致输出丢失或重复。
    # 2. 只移除预留范围内的虚拟 ID，普通文本、added token 和 special token 应保留，
    #    由 tokenizer 及 skip_special_tokens 等参数决定如何解码；不能按 vocab_size 过滤，
    #    因为 added token 的合法 ID 可能超出基础词表大小。
    # 3. 这里的边界必须与图片/音频虚拟 ID 分配器一致，统一使用共享常量。
    prefix_tokens = [token_id for token_id in prefix_tokens if token_id < MULTIMODAL_TOKEN_ID_START]
    read_tokens = [token_id for token_id in read_tokens if token_id < MULTIMODAL_TOKEN_ID_START]
    skip_special_tokens = decode_req.req.sample_params.skip_special_tokens
    spaces_between_special_tokens = decode_req.req.sample_params.add_spaces_between_special_tokens

    prefix_len = len(prefix_tokens)
    if prefix_len == 0:
        prefix_text = ""
    elif prefix_len == 1:
        # Clean tokens advance prefix_offset = old_read_offset so the next prefix is
        # almost always a single token. Caching single-token decodes is mathematically
        # bit-exact for every tokenizer and eliminates the redundant 2nd FFI call/token.
        prefix_text = _decode_single_token_id_cached(
            tokenizer, prefix_tokens[0], skip_special_tokens, spaces_between_special_tokens
        )
    else:
        prefix_key = (tuple(prefix_tokens), skip_special_tokens, spaces_between_special_tokens)
        if getattr(decode_req, "_cached_prefix_key", None) == prefix_key:
            prefix_text = decode_req._cached_prefix_text
        else:
            prefix_text = _decode_ids(tokenizer, prefix_tokens, skip_special_tokens, spaces_between_special_tokens)
            decode_req._cached_prefix_key = prefix_key
            decode_req._cached_prefix_text = prefix_text

    new_text = _decode_ids(tokenizer, read_tokens, skip_special_tokens, spaces_between_special_tokens)
    if len(new_text) > len(prefix_text) and not new_text.endswith("\ufffd"):
        emitted_text = new_text[len(prefix_text) :]
        decode_req.prefix_offset = decode_req.read_offset
        decode_req.read_offset = len(decode_req.output_ids) + decode_req.input_len
        # Multi-token cached prefix is cleared on window advance; clean single-token
        # advances immediately hit the exact _SINGLE_TOKEN_DECODE_CACHE on the next call.
        decode_req._cached_prefix_key = None
        decode_req._cached_prefix_text = None
        return emitted_text
    else:
        return ""
