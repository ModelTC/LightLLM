import copy
import importlib.util
import json
import os
import sys
import re
from typing import Iterable, List, Optional, Tuple


class SegmentedPrompt(str):
    """A prompt string paired with explicit character spans of template-emitted special tokens.

    Inherits from ``str`` so every downstream consumer (prefix tree routing, length
    checks, logging, stop-sequence matching, unit tests) sees a regular string, while
    ``DeepSeekV4Tokenizer.encode`` can encode plain regions in parallel without the
    added vocabulary.
    """

    special_ranges: Tuple[Tuple[int, int], ...]

    def __new__(cls, text: str, special_ranges: Iterable[Tuple[int, int]] = ()):
        obj = super().__new__(cls, text)
        obj.special_ranges = tuple(special_ranges)
        return obj

    def __reduce__(self):
        return (_reconstruct_segmented_prompt, (str(self), self.special_ranges))


def _reconstruct_segmented_prompt(text: str, special_ranges: Tuple[Tuple[int, int], ...]) -> SegmentedPrompt:
    return SegmentedPrompt(text, special_ranges)


_PLAIN_SUBCHUNK_CHARS = 32768


def _is_newline_safe_pretokenizer(tok_json: dict) -> bool:
    """Verify the HF tokenizer.json pre_tokenizer has DeepSeek-V4/V4.1's newline-bounded splits.

    In DeepSeek-V4/V4.1's Split + ByteLevel(add_prefix_space=False) pipeline, no regex
    branch can cross a ``\\n`` that is followed by a non-blank line (optional spaces/tabs
    then a non-whitespace char), so sub-chunking large plain regions at those boundaries
    is provably bit-exact with single-buffer encoding.
    """
    if tok_json.get("normalizer") not in (None, {"type": "Sequence", "normalizers": []}):
        return False
    pre = tok_json.get("pre_tokenizer") or {}
    if pre.get("type") != "Sequence":
        return False
    steps = pre.get("pretokenizers") or []
    if not steps:
        return False
    last = steps[-1]
    if last.get("type") != "ByteLevel" or last.get("add_prefix_space", False) or last.get("use_regex", False):
        return False
    for step in steps[:-1]:
        if step.get("type") != "Split" or step.get("behavior") != "Isolated" or step.get("invert", False):
            return False
    if len(steps) != 4:
        return False
    regex3 = (steps[2].get("pattern") or {}).get("Regex", "")
    # tokenizer.json may store \r/\n either as literal CR/LF or as regex escapes \\r/\\n.
    has_word_branch = (
        r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+" in regex3
        or "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+" in regex3
    )
    has_newline_branch = r"\s*[\r\n]+" in regex3 or "\\s*[\r\n]+" in regex3
    return has_word_branch and has_newline_branch


def _build_added_tokens_regex(added_tokens: List[dict]) -> Optional[re.Pattern]:
    """Build a compact prefix-trie regex for exact leftmost-longest added-token splitting."""
    if not added_tokens:
        return None
    words = []
    for item in added_tokens:
        if item.get("single_word") or item.get("lstrip") or item.get("rstrip"):
            return None
        content = item.get("content")
        if content:
            words.append(content)
    if not words:
        return None

    trie: dict = {}
    for w in words:
        node = trie
        for ch in w:
            node = node.setdefault(ch, {})
        node[""] = True

    def _emit(node: dict) -> str:
        is_end = "" in node
        children = {k: v for k, v in node.items() if k != ""}
        if not children:
            return ""
        parts = []
        for ch, sub in sorted(children.items(), key=lambda kv: kv[0]):
            prefix = re.escape(ch)
            cur = sub
            while "" not in cur and len(cur) == 1:
                next_ch, next_sub = next(iter(cur.items()))
                prefix += re.escape(next_ch)
                cur = next_sub
            parts.append(prefix + _emit(cur))
        body = parts[0] if len(parts) == 1 else "(?:" + "|".join(parts) + ")"
        # Greedy (?:...)? guarantees longest-match when one added token is a prefix of another.
        return f"(?:{body})?" if is_end else body

    return re.compile(_emit(trie))


def _split_plain_segment_safe(text: str, chunk_chars: int = _PLAIN_SUBCHUNK_CHARS) -> List[str]:
    """Sub-split a large plain text segment at verified non-blank-next-line ``\\n`` boundaries."""
    n = len(text)
    if n <= chunk_chars:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < n:
        target = start + chunk_chars
        if target >= n:
            chunks.append(text[start:])
            break
        pos = text.find("\n", target)
        found = -1
        while pos != -1 and pos + 1 < n:
            # Skip horizontal whitespace on the next line; if the line has non-whitespace
            # content (not \r/\n), \s*[\r\n]+ must terminate at pos and cannot span pos+1.
            j = pos + 1
            while j < n and text[j] in (" ", "\t"):
                j += 1
            if j < n and not text[j].isspace():
                found = pos + 1
                break
            pos = text.find("\n", j)
        if found == -1:
            chunks.append(text[start:])
            break
        chunks.append(text[start:found])
        start = found
    return chunks


class DeepSeekV4Tokenizer:
    """Tokenizer wrapper for DeepSeek-V4's Python prompt encoding."""

    # DeepSeek-V4 has a per-request thinking mode (<think>...</think>) toggled via
    # chat_template_kwargs={"thinking": true}. It has no Jinja chat_template string,
    # so advertise thinking support explicitly for tokenizer_supports_force_thinking().
    supports_thinking = True
    image_token_alignment = 4
    expects_json_tool_arguments = True
    # Pure-text encode(prompt, None) is bit-identical to encode(prompt, empty MultimodalParams),
    # so PD Master can safely forward pretokenized IDs to multimodal Prefill nodes when no
    # images/audios are attached.
    supports_pure_text_pretokenized_forward = True

    def __init__(self, tokenizer, model_dir, model_config=None):
        self.tokenizer = tokenizer
        self.model_dir = model_dir
        self.model_config = {} if model_config is None else model_config
        self.has_vision = self.model_config.get("vision_n_layers", 0) > 0
        self.image_token_id = tokenizer.convert_tokens_to_ids("<｜deepseek_image｜>") if self.has_vision else None
        self._encoding_module = None
        self._added_vocab = None
        self._plain_tokenizer = None
        self._plain_tokenizer_checked = False
        self._safe_newline_split = False
        self._added_tokens_regex: Optional[re.Pattern] = None
        self._post_processor_adds_tokens = True
        # Pre-build the stripped plain tokenizer at startup so the first request
        # does not pay the one-time tokenizer.json rebuild latency.
        self._ensure_plain_tokenizer()

    def _ensure_plain_tokenizer(self):
        if self._plain_tokenizer_checked:
            return self._plain_tokenizer
        self._plain_tokenizer_checked = True
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if backend is None or not hasattr(backend, "to_str"):
            return None
        try:
            import tokenizers as hf_tokenizers

            tok_json = json.loads(backend.to_str())
            self._safe_newline_split = _is_newline_safe_pretokenizer(tok_json)
            added_tokens = tok_json.get("added_tokens", [])
            if self._added_vocab is None:
                self._added_vocab = {item["content"]: int(item["id"]) for item in added_tokens}
            if self._safe_newline_split:
                self._added_tokens_regex = _build_added_tokens_regex(added_tokens)
            post_proc = tok_json.get("post_processor")
            self._post_processor_adds_tokens = not (
                post_proc is None or post_proc.get("type") == "ByteLevel"
            )
            tok_json["added_tokens"] = []
            self._plain_tokenizer = hf_tokenizers.Tokenizer.from_str(json.dumps(tok_json))
        except Exception:
            self._plain_tokenizer = None
            self._safe_newline_split = False
            self._added_tokens_regex = None
            self._post_processor_adds_tokens = True
        return self._plain_tokenizer

    def _can_use_parallel_str_encode(self, kwargs: dict) -> bool:
        if not kwargs:
            return not self._post_processor_adds_tokens
        if len(kwargs) == 1 and "add_special_tokens" in kwargs:
            return (not kwargs["add_special_tokens"]) or (not self._post_processor_adds_tokens)
        return False

    def _encode_ranges_parallel(
        self, prompt: str, special_ranges: Iterable[Tuple[int, int]]
    ) -> Optional[List[int]]:
        plain_tok = self._ensure_plain_tokenizer()
        if plain_tok is None:
            return None
        added_vocab = self.get_added_vocab()
        plain_chunks: List[str] = []
        chunk_counts: List[int] = []
        special_ids: List[int] = []
        subchunk = self._safe_newline_split

        pos = 0
        for start, end in special_ranges:
            seg = prompt[pos:start]
            if seg:
                if subchunk and len(seg) > _PLAIN_SUBCHUNK_CHARS:
                    parts = _split_plain_segment_safe(seg)
                    plain_chunks.extend(parts)
                    chunk_counts.append(len(parts))
                else:
                    plain_chunks.append(seg)
                    chunk_counts.append(1)
            else:
                chunk_counts.append(0)
            tok_id = added_vocab.get(prompt[start:end])
            if tok_id is None:
                return None
            special_ids.append(tok_id)
            pos = end

        tail = prompt[pos:]
        if tail:
            if subchunk and len(tail) > _PLAIN_SUBCHUNK_CHARS:
                parts = _split_plain_segment_safe(tail)
                plain_chunks.extend(parts)
                tail_count = len(parts)
            else:
                plain_chunks.append(tail)
                tail_count = 1
        else:
            tail_count = 0

        encodings = plain_tok.encode_batch_fast(plain_chunks, add_special_tokens=False) if plain_chunks else []

        ids: List[int] = []
        enc_idx = 0
        for count, sp_id in zip(chunk_counts, special_ids):
            for _ in range(count):
                ids.extend(encodings[enc_idx].ids)
                enc_idx += 1
            ids.append(sp_id)
        for _ in range(tail_count):
            ids.extend(encodings[enc_idx].ids)
            enc_idx += 1
        return ids

    def _encode_segmented_prompt(self, prompt: SegmentedPrompt) -> Optional[List[int]]:
        return self._encode_ranges_parallel(prompt, prompt.special_ranges)

    def _encode_plain_str_parallel(self, prompt: str) -> Optional[List[int]]:
        if not self._safe_newline_split or len(prompt) <= _PLAIN_SUBCHUNK_CHARS:
            return None
        pat = self._added_tokens_regex
        if pat is None:
            if self.get_added_vocab():
                return None
            ranges: Iterable[Tuple[int, int]] = ()
        else:
            ranges = ((m.start(), m.end()) for m in pat.finditer(prompt))
        return self._encode_ranges_parallel(prompt, ranges)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def get_added_vocab(self):
        if self._added_vocab is None:
            self._added_vocab = self.tokenizer.get_added_vocab()
        return self._added_vocab

    def init_imageitem_extral_params(self, img, multi_params, sampling_params):
        return

    def get_image_token_length(self, img):
        from lightllm.models.deepseek_v4.image_processor import get_image_grid

        cfg = self.model_config
        _, _, _, _, token_num = get_image_grid(
            img.image_h,
            img.image_w,
            cfg["vision_patch_size"],
            cfg["vision_downsample_ratio"],
            cfg["vision_max_n_token"],
            cfg["vision_min_pixels"],
            cfg.get("vision_max_wh_ratio"),
        )
        return token_num

    def encode(self, prompt, multimodal_params=None, **kwargs):
        if isinstance(prompt, SegmentedPrompt):
            origin_ids = self._encode_segmented_prompt(prompt) if self._can_use_parallel_str_encode(kwargs) else None
            if origin_ids is None:
                origin_ids = self.tokenizer.encode(str(prompt), **kwargs)
        elif isinstance(prompt, str):
            origin_ids = (
                self._encode_plain_str_parallel(prompt) if self._can_use_parallel_str_encode(kwargs) else None
            )
            if origin_ids is None:
                origin_ids = self.tokenizer.encode(prompt, **kwargs)
        elif isinstance(prompt, list):
            origin_ids = prompt
        else:
            raise ValueError(f"Unsupported prompt type: {type(prompt)}")

        images = [] if multimodal_params is None else multimodal_params.images
        if not images:
            return origin_ids

        placeholder_count = sum(token_id == self.image_token_id for token_id in origin_ids)
        if placeholder_count != len(images):
            raise ValueError(f"invalid image placeholder count: {placeholder_count} vs {len(images)}")

        input_ids = []
        image_index = 0
        for token_id in origin_ids:
            if token_id != self.image_token_id:
                input_ids.append(token_id)
                continue

            image = images[image_index]
            image.start_idx = len(input_ids)
            cache_skip = image.start_idx % self.image_token_alignment
            input_ids.extend(range(image.token_id + cache_skip, image.token_id + image.token_num))
            image_index += 1

        return input_ids

    def decode(self, token_ids, **kwargs):
        if self.has_vision:
            # Prompt image embeddings use out-of-vocabulary cache IDs that the HF tokenizer cannot decode.
            vocab_size = self.model_config["vocab_size"]
            token_ids = [
                self.image_token_id if int(token_id) >= vocab_size else int(token_id) for token_id in token_ids
            ]
        return self.tokenizer.decode(token_ids, **kwargs)

    def _get_encoding_path(self):
        # Prefer checkpoint customizations; use the bundled encoder when absent.
        encoding_path = os.path.join(self.model_dir, "encoding", "encoding_dsv4.py")
        if not os.path.exists(encoding_path):
            encoding_path = os.path.join(os.path.dirname(__file__), "encoding", "encoding_dsv4.py")
        return encoding_path

    def _get_encoding_module(self):
        if self._encoding_module is not None:
            return self._encoding_module
        spec = importlib.util.spec_from_file_location("lightllm_deepseek_v4_encoding_dsv4", self._get_encoding_path())
        module = importlib.util.module_from_spec(spec)
        sys.modules["lightllm_deepseek_v4_encoding_dsv4"] = module
        spec.loader.exec_module(module)
        self._encoding_module = module
        return module

    def apply_chat_template(self, conversation=None, messages=None, *args, **kwargs):
        msgs = self._copy_chat_messages(conversation, messages)
        for msg in msgs:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            parts = []
            has_image = False
            for part in content:
                if part["type"] == "text":
                    parts.append(part.get("text") or "")
                elif part["type"] in ("image_url", "image"):
                    has_image = True
                    parts.append("<｜deepseek_image｜>")
                else:
                    raise ValueError(f"Unsupported DeepSeek-V4 content type: {part['type']}")
            # V4 Vision-Exp's checkpoint encoder inserts image placeholders from structured blocks.
            if has_image and callable(getattr(self._get_encoding_module(), "process_image_messages", None)):
                continue
            msg["content"] = "".join(parts)
        return self._render_chat_template(msgs, *args, **kwargs)

    @staticmethod
    def _copy_chat_messages(conversation, messages):
        msgs = conversation if conversation is not None else messages
        if msgs is None:
            raise ValueError("Either 'conversation' or 'messages' must be provided")
        # Shallow-copy message containers (plus mutable content_blocks / dict tool_call args)
        # instead of copy.deepcopy over multi-MB immutable prompt strings.
        copied_msgs = []
        for orig_msg in msgs:
            msg = dict(orig_msg)
            if isinstance(msg.get("content_blocks"), list):
                msg["content_blocks"] = list(msg["content_blocks"])
            copied_msgs.append(msg)
        return copied_msgs

    def _render_chat_template(
        self,
        msgs,
        /,
        tools=None,
        tokenize=False,
        add_generation_prompt=True,
        thinking=None,
        enable_thinking=None,
        **kwargs,
    ):
        # build_prompt normalizes tool arguments to dicts for Jinja templates;
        # avoid round-tripping JSON strings and copy only mutated tool_calls dicts.
        for msg in msgs:
            if msg.get("role") == "developer":
                msg["role"] = "system"
            tool_calls = msg.get("tool_calls")
            if tool_calls:
                needs_copy = any(
                    isinstance(tc.get("function"), dict) and isinstance(tc["function"].get("arguments"), dict)
                    for tc in tool_calls
                )
                if needs_copy:
                    new_tcs = []
                    for tc in tool_calls:
                        fn = tc.get("function")
                        if isinstance(fn, dict) and isinstance(fn.get("arguments"), dict):
                            tc = dict(tc)
                            fn = dict(fn)
                            fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
                            tc["function"] = fn
                        new_tcs.append(tc)
                    msg["tool_calls"] = new_tcs

        if tools:
            wrapped_tools = [tool if "function" in tool else {"type": "function", "function": tool} for tool in tools]
            system_message = next((msg for msg in msgs if msg.get("role") == "system"), None)
            if system_message is None:
                msgs.insert(0, {"role": "system", "content": "", "tools": wrapped_tools})
            else:
                system_message["tools"] = (system_message.get("tools") or []) + wrapped_tools

        effort = kwargs.get("reasoning_effort")
        if thinking is None:
            thinking = bool(enable_thinking) if enable_thinking is not None else effort != "none"
        thinking_mode = "thinking" if thinking else "chat"
        if effort == "none":
            effort = None
        if thinking and effort is None:
            effort = os.getenv("LIGHTLLM_DSV4_THINKING_EFFORT", "high")
        encoding = self._get_encoding_module()
        prompt = encoding.encode_messages(
            msgs,
            thinking_mode=thinking_mode,
            drop_thinking=kwargs.get("drop_thinking", True),
            add_default_bos_token=kwargs.get("add_default_bos_token", True),
            reasoning_effort=effort,
        )
        if type(prompt) is not str and not isinstance(prompt, SegmentedPrompt):
            special_spans = getattr(prompt, "special_spans", None)
            if special_spans is not None:
                prompt = SegmentedPrompt(str(prompt), special_spans)
            else:
                prompt = str(prompt)

        if tokenize:
            return self.encode(prompt, add_special_tokens=False)
        return prompt
