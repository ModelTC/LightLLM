"""多轮对话与重复前缀快速分词加速器（100% 严格等价）。

本模块面向 HuggingFace ``PreTrainedTokenizerFast``（底层为 Rust ``tokenizers.Tokenizer``），
在不改变任何分词结果（与原生 ``tokenizer.encode`` 保持逐 token 数学严格等价）的前提下，
通过**安全 added/special token 分段 + 线程安全分段 LRU 缓存 + 多段批量并行编码**加速长对话分词：

1. **严格等价分段（``AddedTokenSegmenter``）**：
   复刻 HuggingFace ``AddedVocabulary`` 的 ``LeftmostLongest`` 扫描语义——将全部
   ``normalized=False`` 的 added token 按长串优先编入同一扫描正则，但仅在满足全部安全条件
   （非 ``lstrip/rstrip/single_word/normalized``、首字符非空白非词字符、与不安全 token 无任意
   首尾交错重叠、且通过初始化等价性探针）的 special/added token **起始位置之前**切分，
   对其余不安全或短 token 仅消费跳过而不切分。
2. **多轮对话续轮命中（``_SegmentLRUCache``）**：
   Chat / Agent 场景每轮仅在末尾追加新消息，历史 turn 的分段文本完全不变，直接命中线程安全
   LRU 缓存的 ``np.int64`` 数组，只编码新增的末尾段；多段未命中时统一通过 Rust
   ``encode_batch_fast``（Rayon 多核并行）批量编码。
3. **全局前后缀拼接（``_PostProcessorSpec``）**：
   所有分段编码阶段统一使用 ``add_special_tokens=False``，最后在整串首尾一次性补回探针确认
   的固定 BOS/EOS 前后缀；若存在复杂上下文相关模板则自动回退原生 ``tokenizer.encode``。

整体类层次按“外层入口 -> 核心编排器 -> 各职责组件 -> 底层工具”自顶向下组织：
- ``get_fast_tokenizer_accelerator``：统一入口与实例复用缓存；
- ``FastTokenizerAccelerator``：总编排器，串联切段、缓存读写、批量编码与前后缀拼接；
- ``AddedTokenSegmenter``：严格等价的安全 added-token 扫描与切段器；
- ``_SegmentLRUCache``：按字节总量与条数双重淘汰的线程安全分段 LRU 缓存；
- ``_PostProcessorSpec``：全局 BOS/EOS 前后缀探测结果封装，复杂模板自动回退原生路径。
"""

import os
import re
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, FrozenSet, List, Optional, Tuple

import numpy as np
from tokenizers import Tokenizer as RustTokenizer
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

try:
    # Transformers 5.x 将 Rust fast backend 抽为 TokenizersBackend，Qwen2TokenizerFast 等子类直系继承自它
    from transformers import TokenizersBackend as _FastTokenizerBase
except ImportError:
    _FastTokenizerBase = PreTrainedTokenizerFast

# ---------------------------------------------------------------------------
# 运行期可调环境变量
# ---------------------------------------------------------------------------
# 分段 LRU 缓存总内存上限（MB），设为 0 可关闭缓存
_DEFAULT_CACHE_MB = int(os.getenv("LIGHTLLM_TOKENIZER_CACHE_MB", "256"))
# 分段 LRU 缓存最大条目数，避免大量短片段导致哈希表膨胀
_DEFAULT_CACHE_MAX_ENTRIES = int(os.getenv("LIGHTLLM_TOKENIZER_CACHE_MAX_ENTRIES", "4096"))
# 扫描正则允许包含的 added token 上限，防止极端词表构造超大正则拖慢扫描
_MAX_SCAN_ADDED_TOKENS = 2048
# 全局紧急开关：置为 1/TRUE/ON 时强制回退原生 tokenizer.encode
_DISABLE_ACCEL = os.getenv("LIGHTLLM_DISABLE_FAST_TOKENIZER_ACCEL", "0").upper() in ("1", "TRUE", "ON")

# 弱引用映射：随 tokenizer 对象生命周期自动回收对应加速器，避免热重载或单测内存泄漏
_ACCEL_CACHE: "weakref.WeakKeyDictionary[Any, FastTokenizerAccelerator]" = weakref.WeakKeyDictionary()
_ACCEL_CACHE_LOCK = threading.Lock()


def get_fast_tokenizer_accelerator(tokenizer: Any) -> Optional["FastTokenizerAccelerator"]:
    """获取或延迟构建 ``tokenizer`` 对应的加速器实例。

    仅加速底层为未覆写 ``encode`` 的原生 ``PreTrainedTokenizerFast``，且要求未启用
    ``split_special_tokens=True``（该模式下 added token 可能被二次拆词，不满足切段独立性）。
    模型封装类可通过声明 ``fast_text_tokenizer`` 属性显式暴露内部快分词器。
    """
    if _DISABLE_ACCEL:
        return None
    fast_tok = _unwrap_text_fast_tokenizer(tokenizer=tokenizer)
    if fast_tok is None or getattr(fast_tok, "split_special_tokens", False):
        return None

    with _ACCEL_CACHE_LOCK:
        accel = _ACCEL_CACHE.get(fast_tok)
        if accel is None:
            accel = FastTokenizerAccelerator(tokenizer=fast_tok)
            _ACCEL_CACHE[fast_tok] = accel
        return accel


class FastTokenizerAccelerator:
    """多轮对话与重复前缀快速编码编排器。

    执行主流程（``encode_to_numpy``）：
    1. 前置安全性检查（padding/truncation/post_processor 不可加速时返回 ``None`` 兜底）；
    2. 由 ``AddedTokenSegmenter`` 按严格等价的安全 added/special token 切段；
    3. 向 ``_SegmentLRUCache`` 批量查询命中段，仅收集未命中段；
    4. 将全部未命中段打包调用 Rust ``encode_batch_fast``（多段并行编码）；
    5. 回填 LRU 缓存后，按 ``add_special_tokens`` 拼接全局前后缀并输出连续 ``np.int64`` 数组。

    端到端样例（以 2 轮 Chat 对话 + ``<bos>`` 前缀为例）：
    - 输入 ``prompt``：
      ``"<|im_start|>user\\nHi<|im_end|>\\n<|im_start|>assistant\\nHello!<|im_end|>"``
    - ``AddedTokenSegmenter.split`` 切为 4 段：
      ``["<|im_start|>user\\nHi", "<|im_end|>\\n", "<|im_start|>assistant\\nHello!", "<|im_end|>"]``
    - 若第 1~3 段此前已编码过，``_SegmentLRUCache`` 直接命中，仅将第 4 段送入 ``encode_batch_fast``；
    - ``_PostProcessorSpec.affixes(True)`` 给出 ``prefix=[<bos>]``、``suffix=[]``；
    - 最终拼接：``[<bos>] + cache[段1] + cache[段2] + cache[段3] + new[段4]``。
    """

    def __init__(self, tokenizer: PreTrainedTokenizerFast):
        self.tokenizer = tokenizer
        self.backend: RustTokenizer = tokenizer._tokenizer
        self.cache = _SegmentLRUCache(
            max_bytes=_DEFAULT_CACHE_MB * 1024 * 1024,
            max_entries=_DEFAULT_CACHE_MAX_ENTRIES,
        )
        self.segmenter = AddedTokenSegmenter(backend=self.backend)
        self._post_spec = _PostProcessorSpec.probe(
            backend=self.backend,
            sample_added_tok=self.segmenter.sample_token,
        )

    def _can_accelerate(self, add_special_tokens: bool) -> bool:
        """检查当前编码选项是否满足与原生 ``encode`` 严格等价的前置条件。"""
        if _DISABLE_ACCEL:
            return False
        # 若开启了自动截断、填充或把特殊 token 当普通文本切分，跨段无法保证等价
        if (
            self.backend.padding is not None
            or self.backend.truncation is not None
            or self.backend.encode_special_tokens
        ):
            return False
        if add_special_tokens and not self._post_spec.supported:
            return False
        return True

    def encode_to_numpy(self, prompt: str, add_special_tokens: bool = True) -> Optional[np.ndarray]:
        """执行加速编码并返回连续一维 ``np.int64`` 数组；不适用时返回 ``None`` 回退原路径。"""
        if not self._can_accelerate(add_special_tokens=add_special_tokens):
            return None

        if not prompt:
            # 空文本的 post_processor（例如是否仍补 BOS/EOS）交由 HF 原逻辑处理以保证完全一致
            if add_special_tokens and self._post_spec.has_affixes:
                return None
            return np.empty(0, dtype=np.int64)

        segments = self.segmenter.split(text=prompt)
        # 仅单段且未启用缓存时，直接回退单次原生调用避免额外封装开销
        if len(segments) == 1 and not self.cache.enabled:
            return None

        cached_arrays = self.cache.get_many(keys=segments)
        miss_indices = [idx for idx, arr in enumerate(cached_arrays) if arr is None]

        if miss_indices:
            self._encode_missed_segments(
                segments=segments,
                miss_indices=miss_indices,
                cached_arrays=cached_arrays,
            )

        prefix, suffix = self._post_spec.affixes(add_special_tokens=add_special_tokens)
        parts: List[np.ndarray] = [p for p in (prefix, *cached_arrays, suffix) if len(p)]  # type: ignore[arg-type]
        return _concat_int64_parts(parts=parts)

    def _encode_missed_segments(
        self,
        segments: List[str],
        miss_indices: List[int],
        cached_arrays: List[Optional[np.ndarray]],
    ) -> None:
        """批量并行编码所有缓存未命中段，并同步回填结果与缓存。"""
        miss_texts = [segments[idx] for idx in miss_indices]
        # 切点严格位于安全 added token 之前且最终统一拼 post_processor，这里统一设 add_special_tokens=False
        encodings = self.backend.encode_batch_fast(miss_texts, add_special_tokens=False)
        to_cache: List[Tuple[str, np.ndarray]] = []
        for seg_idx, enc in zip(miss_indices, encodings):
            ids = enc.ids
            seg_arr = np.fromiter(ids, dtype=np.int64, count=len(ids))
            cached_arrays[seg_idx] = seg_arr
            to_cache.append((segments[seg_idx], seg_arr))
        self.cache.put_many(items=to_cache)


class AddedTokenSegmenter:
    """100% 严格等价的安全 added/special token 切段器。

    严格等价保证（对齐 HuggingFace ``AddedVocabulary::extract_and_normalize`` 底层语义）：
    1. **全量 ``LeftmostLongest`` 消费扫描**：
       HF 底层在进入 ``normalizer`` 与 ``pre_tokenizer`` 之前，先用包含全部 ``normalized=False``
       added token 的 Aho-Corasick（最左最长匹配）自动机扫描原文。
       因此本类把全部 ``normalized=False`` token（含短 token 及不安全 token）按长度降序编入同一个
       ``_scan_regex`` 同步消费，仅在匹配到安全切分 token 时才记录切点，防止短 token 或不安全 token
       被后续交错 token 从中间劈开（如 ``"<|"`` 与 ``"|im|"`` 在 ``"<|im|>"`` 上的交错竞争）。
    2. **安全切分 token 的严格过滤**：
       - ``lstrip=False``、``rstrip=False``、``single_word=False``、``normalized=False``；
       - 长度 ``>= 3``（避免单字符把正文切碎）；
       - 首字符既非空白又非词字符（如 ``<|im_start|>``、``[INST]``、``<s>`` 以 ``<`` / ``[`` 开头），
         确保紧邻其前的 ``single_word=True`` token 看到非词边界（与切分后的串尾 EOF 完全等价），
         且紧邻其前的 ``rstrip=True`` token 不会跨界吞掉切分 token 首字符；
       - 与所有不安全 ``normalized=False`` token 无任何包含或首尾交错重叠。
    3. **只在 token 起始位置之前切断**：
       例如 ``"hello<|im_start|>world"`` 切为 ``["hello", "<|im_start|>world"]``，而不是把
       ``<|im_start|>`` 单独拆出。这样在 ``Metaspace(prepend_scheme='first')`` 下，后一段由
       ``<|im_start|>`` 占据第 0 槽，``"world"`` 不会误触发串首补 ``▁``，与整串编码严格一致。
    4. **初始化等价性探针**：
       构造时对代表性切分 token 实测 ``encode(L + R) == encode(L) + encode(R)``，若遇任何非常规
       normalizer / pre-tokenizer 破坏可分性则自动关闭切段，退回原生单段路径。
    """

    def __init__(self, backend: RustTokenizer):
        self._scan_regex, self._safe_split_tokens, self.sample_token = self._build_safe_matcher(backend=backend)

    @staticmethod
    def _is_safe_leading_char(ch: str) -> bool:
        """首字符须既非空白又非词字符（如 ``<``、``[``），与切分后的串尾边界语义一致。"""
        return not ch.isspace() and not ch.isalnum() and ch != "_"

    @staticmethod
    def _has_any_overlap(a: str, b: str) -> bool:
        """判断两个字符串是否存在子串包含或任意非空首尾交错重叠。"""
        if a in b or b in a:
            return True
        max_k = min(len(a), len(b)) - 1
        for k in range(1, max_k + 1):
            if a.endswith(b[:k]) or b.endswith(a[:k]):
                return True
        return False

    @staticmethod
    def _verify_split_equivalence(backend: RustTokenizer, split_tok: str) -> bool:
        """用典型探针实测在 ``split_tok`` 前切断是否与整串编码逐 token 严格一致。"""
        for left, right in (
            ("hello", f"{split_tok}world"),
            ("hello ", f"{split_tok} world"),
            (f"{split_tok}hello", f"{split_tok}world"),
        ):
            full_ids = backend.encode(left + right, add_special_tokens=False).ids
            left_ids = backend.encode(left, add_special_tokens=False).ids
            right_ids = backend.encode(right, add_special_tokens=False).ids
            if full_ids != left_ids + right_ids:
                return False
        return True

    @classmethod
    def _build_safe_matcher(cls, backend: RustTokenizer) -> Tuple[Optional[re.Pattern], FrozenSet[str], Optional[str]]:
        decoder = backend.get_added_tokens_decoder()
        if not decoder:
            return None, frozenset(), None

        all_raw_contents: List[str] = []
        safe_candidates: List[str] = []
        unsafe_raw_contents: List[str] = []
        seen_raw = set()

        for added in decoder.values():
            content = added.content
            if not content or added.normalized:
                # normalized=True 的 token 在第一轮切分之后才于各子段内部独立匹配，不参与第一轮原文竞争
                continue
            if content not in seen_raw:
                seen_raw.add(content)
                all_raw_contents.append(content)
            if not added.lstrip and not added.rstrip and not added.single_word:
                if len(content) >= 3 and cls._is_safe_leading_char(ch=content[0]):
                    safe_candidates.append(content)
            else:
                unsafe_raw_contents.append(content)

        if not safe_candidates or len(all_raw_contents) > _MAX_SCAN_ADDED_TOKENS:
            return None, frozenset(), None

        if unsafe_raw_contents:
            # 排除与不安全 token 存在包含或任意首尾交错重叠的候选，防御 single_word 拒匹配等连锁边界效应
            safe_candidates = [
                cand
                for cand in safe_candidates
                if not any(cls._has_any_overlap(a=cand, b=unsafe) for unsafe in unsafe_raw_contents)
            ]

        safe_split_list = sorted(set(safe_candidates), key=len, reverse=True)
        if not safe_split_list:
            return None, frozenset(), None

        sample_token = safe_split_list[0]
        if not cls._verify_split_equivalence(backend=backend, split_tok=sample_token):
            return None, frozenset(), None

        # 全量 normalized=False token 按长串优先编入扫描正则，严格复刻 Aho-Corasick LeftmostLongest 顺序
        scan_tokens = sorted(all_raw_contents, key=len, reverse=True)
        scan_regex = re.compile("|".join(re.escape(tok) for tok in scan_tokens))
        return scan_regex, frozenset(safe_split_list), sample_token

    def split(self, text: str) -> List[str]:
        """按最左最长顺序扫描原文，仅在安全 added token 起始位置之前切分；无切点时返回 ``[text]``。"""
        if self._scan_regex is None or not text:
            return [text]

        cuts = [0]
        last = 0
        safe_tokens = self._safe_split_tokens
        for match in self._scan_regex.finditer(text):
            if match.group() not in safe_tokens:
                # 命中短 token 或不安全 added token：消费跳过但不切分，避免破坏其匹配完整性
                continue
            pos = match.start()
            if pos > last:
                cuts.append(pos)
                last = pos
        if len(cuts) == 1:
            return [text]
        cuts.append(len(text))
        return [text[cuts[i] : cuts[i + 1]] for i in range(len(cuts) - 1)]


class _SegmentLRUCache:
    """线程安全的“字节容量 + 条数”双限文本分段 LRU 缓存。

    设计要点与样例：
    - **双维度淘汰**：同时受 ``max_bytes``（如 256MB）与 ``max_entries``（如 4096）约束，
      先满哪个即从队头（最久未使用）开始淘汰。
    - **单条上限保护（``max(4096, max_bytes // 4)``）**：
      假设缓存上限 256MB（约存 32M 个 ``int64`` token），单条允许上限 64MB（约 8M token）。
      如果一次请求传入 1 条 10M token 的一次性文档（80MB），会直接跳过缓存不写入，避免把前面
      40 轮热对话历史全部挤出淘汰。
    - **批量接口**：单次加锁完成一整条请求数十轮历史的命中查询与热度更新（``move_to_end``）。
    """

    def __init__(self, max_bytes: int, max_entries: int):
        self.max_bytes = max(0, max_bytes)
        self.max_entries = max(0, max_entries)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cur_bytes = 0

    @property
    def enabled(self) -> bool:
        return self.max_bytes > 0 and self.max_entries > 0

    def get_many(self, keys: List[str]) -> List[Optional[np.ndarray]]:
        """批量查询各分段对应的 ``np.int64`` 数组并更新 LRU 热度。"""
        if not self.enabled or not keys:
            return [None] * len(keys)
        out: List[Optional[np.ndarray]] = [None] * len(keys)
        with self._lock:
            for idx, key in enumerate(keys):
                val = self._entries.get(key)
                if val is not None:
                    self._entries.move_to_end(key)
                    out[idx] = val
        return out

    def put_many(self, items: List[Tuple[str, np.ndarray]]) -> None:
        """批量写入新编码的分段数组，并在超出字节或条数上限时按最久未用顺序淘汰。"""
        if not self.enabled or not items:
            return
        max_single_bytes = max(4096, self.max_bytes // 4)
        with self._lock:
            for key, arr in items:
                nbytes = arr.nbytes
                if nbytes == 0 or nbytes > max_single_bytes:
                    continue
                old = self._entries.pop(key, None)
                if old is not None:
                    self._cur_bytes -= old.nbytes
                self._entries[key] = arr
                self._cur_bytes += nbytes
            while self._entries and (self._cur_bytes > self.max_bytes or len(self._entries) > self.max_entries):
                _, evicted = self._entries.popitem(last=False)
                self._cur_bytes -= evicted.nbytes


@dataclass(frozen=True)
class _PostProcessorSpec:
    """``post_processor`` 探测结果：描述 ``add_special_tokens=True`` 时的固定全局前后缀。

    设计原因与样例：
    为保证分段缓存可拼接，所有分段编码阶段均设 ``add_special_tokens=False``
    （否则 4 个分段会在中间被错误地插入 4 次 ``<bos>/<eos>``），最后再在整串首尾一次性补齐前后缀：

    - **常见固定模板（``supported=True``）**：
      如 Llama 的 ``TemplateProcessing(single="<bos> $A <eos>")``：
      - 探针 ``"hello"``：``full=[1, 15339, 2]``，``body=[15339]`` → 剥出 ``prefix=[1], suffix=[2]``；
      - 探针 ``"hello world"`` 与 ``"<|im_start|>hello"``：剥出的同样是 ``prefix=[1], suffix=[2]``；
      因此可直接缓存 ``prefix_ids=[1], suffix_ids=[2]``，后续多段拼接后只需前后拼上 ``[1]`` 与 ``[2]``。
    - **输入相关或改写正文的复杂模板（``supported=False``）**：
      若某自定义 ``post_processor`` 对 ``"hello"`` 加了 ``[1]`` 前缀，对 ``"<|im_start|>hello"`` 却不加前缀
      （或对正文序列做插值/重排），说明前后缀依赖整串上下文，无法静态拼接。此时置 ``supported=False``，
      ``add_special_tokens=True`` 的请求会自动返回 ``None`` 回退原生 HF ``encode``，保证 100% 正确。
    """

    prefix_ids: np.ndarray
    suffix_ids: np.ndarray
    supported: bool

    @property
    def has_affixes(self) -> bool:
        return len(self.prefix_ids) > 0 or len(self.suffix_ids) > 0

    def affixes(self, add_special_tokens: bool) -> Tuple[np.ndarray, np.ndarray]:
        if not add_special_tokens:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        return self.prefix_ids, self.suffix_ids

    @classmethod
    def probe(cls, backend: RustTokenizer, sample_added_tok: Optional[str]) -> "_PostProcessorSpec":
        """通过典型探针文本检测 ``post_processor`` 是否仅注入固定全局前后缀。"""
        empty = np.empty(0, dtype=np.int64)
        if backend.post_processor is None:
            return cls(prefix_ids=empty, suffix_ids=empty, supported=True)

        probe_texts = ["hello", "hello world"]
        if sample_added_tok is not None:
            probe_texts.append(f"{sample_added_tok}hello")

        ref_prefix: Optional[List[int]] = None
        ref_suffix: Optional[List[int]] = None
        for text in probe_texts:
            full = backend.encode(text, add_special_tokens=True).ids
            body = backend.encode(text, add_special_tokens=False).ids
            if not body:
                return cls(prefix_ids=empty, suffix_ids=empty, supported=False)

            n_body = len(body)
            found_idx = next((i for i in range(len(full) - n_body + 1) if full[i : i + n_body] == body), -1)
            if found_idx == -1:
                return cls(prefix_ids=empty, suffix_ids=empty, supported=False)

            prefix, suffix = full[:found_idx], full[found_idx + n_body :]
            if ref_prefix is None:
                ref_prefix, ref_suffix = prefix, suffix
            elif prefix != ref_prefix or suffix != ref_suffix:
                # 若不同输入产出的前后缀不一致（说明模板存在输入相关逻辑），禁用加速并回退原生处理
                return cls(prefix_ids=empty, suffix_ids=empty, supported=False)

        return cls(
            prefix_ids=np.asarray(ref_prefix or [], dtype=np.int64),
            suffix_ids=np.asarray(ref_suffix or [], dtype=np.int64),
            supported=True,
        )


def _is_plain_fast_tokenizer(tokenizer: Any) -> bool:
    """判断是否为未覆写 ``encode`` / ``_encode_plus`` 的原生 HuggingFace 快速分词器。

    除 ``PreTrainedTokenizerFast`` 外，还兼容 ``Qwen2TokenizerFast`` 等基于
    ``TokenizersBackend`` 的模型快速分词器子类；若子类或实例自定义覆写了编码方法，
    则返回 ``False`` 安全回退原生路径。
    """
    tok_cls = type(tokenizer)
    tok_dict = getattr(tokenizer, "__dict__", {})
    return (
        isinstance(tokenizer, _FastTokenizerBase)
        and "encode" not in tok_dict
        and "_encode_plus" not in tok_dict
        and tok_cls.encode is PreTrainedTokenizerBase.encode
        and tok_cls._encode_plus is _FastTokenizerBase._encode_plus
        and isinstance(getattr(tokenizer, "_tokenizer", None), RustTokenizer)
    )


def _unwrap_text_fast_tokenizer(tokenizer: Any) -> Optional[PreTrainedTokenizerFast]:
    """提取可直接加速纯文本编码的底层 ``PreTrainedTokenizerFast``。"""
    if _is_plain_fast_tokenizer(tokenizer=tokenizer):
        return tokenizer
    # 由各模型分词器包装类通过 fast_text_tokenizer 属性显式声明可透传的底层分词器，避免耦合模型目录
    inner = getattr(tokenizer, "fast_text_tokenizer", None)
    if inner is not None and _is_plain_fast_tokenizer(tokenizer=inner):
        return inner
    return None


def _concat_int64_parts(parts: List[np.ndarray]) -> np.ndarray:
    """将多个一维 ``np.int64`` 分段数组拼接为独立的连续 ``np.int64`` 数组。"""
    if not parts:
        return np.empty(0, dtype=np.int64)
    if len(parts) == 1:
        # 复制一份返回，避免调用方持有或原地修改缓存中保存的同一数组引用
        return parts[0].copy()
    out = np.empty(sum(len(part) for part in parts), dtype=np.int64)
    pos = 0
    for part in parts:
        plen = len(part)
        np.copyto(out[pos : pos + plen], part)
        pos += plen
    return out
