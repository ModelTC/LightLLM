from typing import Union, List

from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast
from lightllm.server.embed_cache.utils import MULTIMODAL_TOKEN_ID_START
from .decode_req import DecodeReq


def decode_token(
    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    decode_req: DecodeReq,
    new_token_id: int,
    eos_id: List[int],
) -> str:

    flush = decode_req.should_flush()
    hide_eos = not decode_req.req.sample_params.print_eos_token
    # 未结束时遇隐藏 EOS 直接返回空；该 token 仍留在共享内存中，后续步骤由下方 filter_tokens() 统一过滤。
    # 结束时（flush=True）不能早退，需要继续向下走，以便把 EOS 之前积压的残缺 UTF-8 字节刷出。
    if hide_eos and new_token_id in eos_id and not flush:
        return ""

    prefix_tokens, read_tokens = decode_req.get_decode_tokens()

    # 增量反分词会分别解码“已读前缀”和“前缀 + 新 token”，通过两者的文本差提取新增内容。
    # 初始解码窗口会保留 prompt 末尾的上下文（默认最多 5 个 token，由 LIGHTLLM_DECODE_PREFIX_LENGTH 配置），
    # 以正确处理分词边界和未完整的 UTF-8 字符。
    # prefix_tokens 和 read_tokens 都要按同一规则过滤，保证两次解码使用一致的文本上下文；
    # 只过滤传给 tokenizer 的局部列表，不修改共享内存或 output_ids，offset 始终基于原始序列。
    def filter_tokens(tokens):
        filtered = []
        for index, token_id in enumerate(tokens, start=decode_req.prefix_offset):
            # 跳过图片/音频缓存虚拟 ID（统一使用共享常量边界），避免 tokenizer 解码越界；
            # 普通文本、特殊 token 及超出基础词表大小的合法 added token 都会保留。
            if token_id >= MULTIMODAL_TOKEN_ID_START:
                continue
            # 只隐藏生成区（index >= input_len）的 EOS，保留 prompt 里的 EOS 上下文（如对话模板结尾）；
            # 防止 ignore_eos=True 且 skip_special_tokens=False（或非 special --eos_id）时后续步骤泄漏 EOS 文本。
            if hide_eos and index >= decode_req.input_len and token_id in eos_id:
                continue
            filtered.append(token_id)
        return filtered

    prefix_text = tokenizer.decode(
        filter_tokens(prefix_tokens),
        skip_special_tokens=decode_req.req.sample_params.skip_special_tokens,
        spaces_between_special_tokens=decode_req.req.sample_params.add_spaces_between_special_tokens,
    )
    new_text = tokenizer.decode(
        filter_tokens(read_tokens),
        skip_special_tokens=decode_req.req.sample_params.skip_special_tokens,
        spaces_between_special_tokens=decode_req.req.sample_params.add_spaces_between_special_tokens,
    )
    if len(new_text) > len(prefix_text) and (flush or not new_text.endswith("\ufffd")):
        new_text = new_text[len(prefix_text) :]
        decode_req.prefix_offset = decode_req.read_offset
        decode_req.read_offset = len(decode_req.output_ids) + decode_req.input_len
        return new_text
    else:
        return ""
