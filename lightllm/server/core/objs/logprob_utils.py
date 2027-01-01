from typing import Any, Dict, TypedDict


class TokenLogprobInfo(TypedDict):
    """单个候选 token 在当前位置的概率信息。"""

    # 给定前文时，该 token 的对数概率。
    logprob: float
    # 该 token 在词表中按概率从高到低的排名，从 1 开始，未计算时为 None。
    rank: int | None
    # 单独解码该 token 得到的文本，未提供 tokenizer 时为 None。
    decoded_token: str | None


# 同一位置的候选项按 token ID 索引，空字典表示该位置没有可用的候选数据。
PositionLogprobs = dict[int, TokenLogprobInfo]

# 第 i 项对应 prompt_token_ids[i]，首个 token 没有前文，用 None 占位。
PromptLogprobs = list[PositionLogprobs | None]


def logprob_info(tokenizer: Any, token_id: int, logprob: float, rank: int | None) -> TokenLogprobInfo:
    decoded_token = None
    if tokenizer is not None:
        decoded_token = tokenizer.decode([token_id], skip_special_tokens=False)
    return {
        "logprob": float(logprob),
        "rank": rank,
        "decoded_token": decoded_token,
    }


# Hugging Face ByteLevel encodes raw bytes as printable Unicode characters.
_PRINTABLE_BYTES = [*range(33, 127), *range(161, 173), *range(174, 256)]
_BYTE_LEVEL_BYTES = {chr(byte): byte for byte in _PRINTABLE_BYTES}
_BYTE_LEVEL_BYTES.update(
    (chr(256 + offset), byte) for offset, byte in enumerate(byte for byte in range(256) if byte not in _PRINTABLE_BYTES)
)


def chat_token_logprob(tokenizer: Any, token_id: int, logprob: float) -> Dict[str, Any]:
    token = tokenizer.decode([token_id], skip_special_tokens=False)
    raw_bytes = list(token.encode("utf-8")) if "\ufffd" not in token else None
    decoder = getattr(getattr(tokenizer, "backend_tokenizer", None), "decoder", None)
    added_tokens = getattr(tokenizer, "added_tokens_decoder", {})
    if type(decoder).__name__ == "ByteLevel" and token_id not in added_tokens:
        piece = tokenizer.convert_ids_to_tokens(token_id)
        if piece and all(char in _BYTE_LEVEL_BYTES for char in piece):
            raw_bytes = [_BYTE_LEVEL_BYTES[char] for char in piece]
    return {"token": token, "logprob": logprob, "bytes": raw_bytes}
