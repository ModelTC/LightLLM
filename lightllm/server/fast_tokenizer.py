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

整体类层次按“核心编排器 -> 各职责组件”自顶向下组织：
- ``FastTokenizerAccelerator``：总编排器与实例复用入口（``get_or_create``），串联切段、缓存、批量编码与前后缀拼接；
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
# 分段 LRU 缓存最大条目数（默认 16384，使 256MB 预算在 16K 字符分段下可充分用满）
_DEFAULT_CACHE_MAX_ENTRIES = int(os.getenv("LIGHTLLM_TOKENIZER_CACHE_MAX_ENTRIES", "16384"))
# 分段切分的最小字符长度（默认 16K 字符 ≈ 4K token），合并过短片段避免微碎段刷爆 LRU 条目
_MIN_SEGMENT_CHARS = max(1, int(os.getenv("LIGHTLLM_TOKENIZER_MIN_SEGMENT_CHARS", "16384")))
# 扫描正则允许包含的 added token 上限，防止极端词表构造超大正则拖慢扫描
_MAX_SCAN_ADDED_TOKENS = 2048
# 全局紧急开关：置为 1/TRUE/ON 时强制回退原生 tokenizer.encode
_DISABLE_ACCEL = os.getenv("LIGHTLLM_DISABLE_FAST_TOKENIZER_ACCEL", "0").upper() in ("1", "TRUE", "ON")


class FastTokenizerAccelerator:
    """多轮对话与重复前缀快速编码编排器。

    执行主流程（``encode_to_numpy``）：
    1. 前置安全性检查（padding/truncation/post_processor 不可加速时返回 ``None`` 兜底）；
    2. 由 ``AddedTokenSegmenter`` 按严格等价的安全 added/special token 切段；
    3. 向 ``_SegmentLRUCache`` 批量查询命中段，仅收集未命中段；
    4. 将全部未命中段打包调用 Rust ``encode_batch_fast``（多段并行编码）；
    5. 回填 LRU 缓存后，按 ``add_special_tokens`` 拼接全局前后缀并输出连续 ``np.int64`` 数组。

    端到端样例（以多轮长对话 + ``<bos>`` 前缀、每轮正文达到最小段长为例）：
    - 输入 ``prompt``：
      ``"<|im_start|>user\\n<长文本1><|im_end|>\\n<|im_start|>assistant\\n<长文本2><|im_end|>\\n..."``
    - ``AddedTokenSegmenter.split`` 按最小段长切分并自动合并 ``"<|im_end|>\\n"`` 微碎段：
      ``["<|im_start|>user\\n<长文本1>", "<|im_end|>\\n<|im_start|>assistant\\n<长文本2>", ...]``
    - 若前面历史段此前已编码过，``_SegmentLRUCache`` 直接命中，仅将末尾新增段送入 ``encode_batch_fast``；
    - ``_PostProcessorSpec`` 给出固定全局前后缀 ``prefix_ids=[<bos>]``、``suffix_ids=[]``；
    - 最终拼接：``[<bos>] + cache[历史段...] + new[末尾新段]``。
    """

    # 弱引用映射：随 tokenizer 对象生命周期自动回收对应加速器，避免热重载或单测内存泄漏
    _instances: "weakref.WeakKeyDictionary[Any, FastTokenizerAccelerator]" = weakref.WeakKeyDictionary()
    _instances_lock = threading.Lock()

    @classmethod
    def get_or_create(cls, tokenizer: Any) -> Optional["FastTokenizerAccelerator"]:
        """获取或延迟构建 ``tokenizer`` 对应的加速器实例。

        仅加速未覆写 ``encode`` 的最底层原生 ``PreTrainedTokenizerFast``，且要求未启用
        ``split_special_tokens=True``（该模式下 added token 可能被二次拆词，不满足切段独立性）。
        外层模型包装类在各自 ``encode`` 内对底层 ``self.tokenizer`` 调用 ``encode_to_numpy`` 即可复用加速。
        """
        if _DISABLE_ACCEL:
            return None
        if not cls.is_plain_fast_tokenizer(tokenizer=tokenizer) or getattr(tokenizer, "split_special_tokens", False):
            return None

        with cls._instances_lock:
            accel = cls._instances.get(tokenizer)
            if accel is None:
                accel = cls(tokenizer=tokenizer)
                cls._instances[tokenizer] = accel
            return accel

    def __init__(self, tokenizer: PreTrainedTokenizerFast):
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

    def encode_ids_only(self, prompt: str, add_special_tokens: bool) -> Optional[np.ndarray]:
        """Use the existing cache for long prompts. Short prompts need no offsets or cache entry."""
        if len(prompt) >= _MIN_SEGMENT_CHARS:
            return self.encode_to_numpy(prompt, add_special_tokens)
        if not self._can_accelerate(add_special_tokens):
            return None
        encoding = self.backend.encode_batch_fast([prompt], add_special_tokens=add_special_tokens)[0]
        ids = encoding.ids
        return np.fromiter(ids, dtype=np.int64, count=len(ids))

    def encode_to_numpy(self, prompt: str, add_special_tokens: bool = True) -> Optional[np.ndarray]:
        """执行加速编码并返回连续一维 ``np.int64`` 数组；不适用时返回 ``None`` 回退原路径。"""
        if not self._can_accelerate(add_special_tokens=add_special_tokens):
            return None

        # 短文本（含空文本）单核原生编码极快，直接回退原生路径，避免额外调度并防止一次性短请求污染 LRU 槽位
        if len(prompt) < _MIN_SEGMENT_CHARS:
            return None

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

        parts: List[np.ndarray] = []
        if add_special_tokens and self._post_spec.prefix_ids.size > 0:
            parts.append(self._post_spec.prefix_ids)
        for arr in cached_arrays:
            assert arr is not None
            if arr.size > 0:
                parts.append(arr)
        if add_special_tokens and self._post_spec.suffix_ids.size > 0:
            parts.append(self._post_spec.suffix_ids)
        return self._concat_int64_parts(parts=parts)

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
            seg_text = segments[seg_idx]
            # 仅缓存达到最小段长的稳定历史段；末尾过短的临时尾段下轮就会被追加改写，跳过写入避免污染 LRU
            if len(seg_text) >= _MIN_SEGMENT_CHARS:
                to_cache.append((seg_text, seg_arr))
        self.cache.put_many(items=to_cache)

    @staticmethod
    def is_plain_fast_tokenizer(tokenizer: Any) -> bool:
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

    @staticmethod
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


class AddedTokenSegmenter:
    """100% 严格等价的安全 added/special token 切段器。

    核心思想：
    将输入文本在安全 special/added token 的**起始位置之前**切开，例如：
    ``"hello<|im_start|>world<|im_end|>hello"``
    -> ``["hello", "<|im_start|>world", "<|im_end|>hello"]``。
    多轮对话续轮时历史轮次对应的段文本完全不变，可直接命中 LRU 缓存。

    为什么天然兼容 ``▁`` / ``Ġ`` 句首前缀补充（无需单独做前缀探测）：
    - ``Metaspace(prepend_scheme="first")``：HF 仅对整串第 0 槽文本补 ``▁``。切在 special token
      之前时，第 1..N 段均以 ``Special`` 节点占第 0 槽，其后正文处于第 1 槽，不会误补 ``▁``
      （反例：若把 ``<|im_start|>`` 单独拆出成 ``["hello", "<|im_start|>", "world"]``，则
      ``"world"`` 会误补 ``▁`` 变成 ``"▁world"``，破坏等价性）。
    - ``Metaspace(prepend_scheme="always")`` / ``ByteLevel(add_prefix_space=True)`` /
      ``Normalizer=Prepend("▁")``：HF 整串本就会在切出 special token 后对每个正文片段各自补前缀，
      因此切段前后行为完全一致。

    严格等价的 4 条保证（对齐 HF ``AddedVocabulary::extract_and_normalize``）：
    1. **全量 ``LeftmostLongest`` 消费扫描**：
       HF 底层先用包含全部 ``normalized=False`` token 的 Aho-Corasick（最左最长）扫描原文。
       本类把全部 ``normalized=False`` token（含短 token 及不安全 token）按长度降序编入同一个
       ``_scan_regex`` 同步消费；仅命中安全切分集合时落刀，其余消费跳过不切分。
       Demo：词表含 ``"<|"``（长 2）与 ``"|im|"``（长 4），原文 ``"<|im|>"`` 时 ``"<|"`` 先被消费，
       跳过 ``"|im|"`` 而不切碎，结果与 HF 整串 ``['<|', 'i', 'm', '|', '>']`` 完全一致。
    2. **安全切分 token 严格准入**：
       要求 ``lstrip=rstrip=single_word=normalized=False``、长度 ``>= 3``、且首字符既非空白又非词字符
       （如 ``<|im_start|>``、``[INST]``、``<s>`` 以 ``<`` / ``[`` 开头）。
       Demo：若词表含 ``single_word=True`` 的 ``"def"``，原文 ``"defabc"`` 中 ``'a'`` 为词字符会使
       ``"def"`` 匹配失败；但 ``"def<|im|>"`` 中 ``'<'`` 为非词字符，与切分后的串尾 EOF 语义等价。
    3. **排除与不安全 token 的任意重叠**：
       不仅排除包含关系，还排除首尾交错重叠（如 ``lstrip=True`` 的 ``"<|a"`` 与 ``"a|>"`` 在
       ``"  <|a|>"`` 上竞争），并防 ``single_word`` 拒匹配引发的连锁错位。
    4. **初始化等价性探针兜底**：
       对代表性切分 token 实测 3 组 ``encode(L + R) == encode(L) + encode(R)``，若遇任何非常规
       normalizer / pre-tokenizer 破坏可分性，直接关闭切段并回退原生单段编码。
    """

    def __init__(self, backend: RustTokenizer, min_segment_chars: Optional[int] = None):
        scan_regex, safe_split_tokens, sample_token = self._build_safe_matcher(backend=backend)
        # 全量 normalized=False added token 按长串优先编译的扫描正则（模拟 HF LeftmostLongest 消费）；None 表示禁用切段
        self._scan_regex: Optional[re.Pattern] = scan_regex
        # 允许落刀切分的安全 token 白名单；_scan_regex 命中但不在此集合内的短/不安全 token 仅消费跳过不切分
        self._safe_split_tokens: FrozenSet[str] = safe_split_tokens
        # 代表性安全切分 token（最长者），供外部 _PostProcessorSpec.probe 构造含 special token 的前后缀探针
        self.sample_token: Optional[str] = sample_token
        # 可选覆盖 _MIN_SEGMENT_CHARS 的最小段长；为 None 时读取环境变量默认阈值
        self._min_segment_chars: Optional[int] = min_segment_chars

    def split(self, text: str) -> List[str]:
        """将输入文本切分为多个可独立编码、且拼接结果与整串编码 100% 严格等价的子段。

        执行流程：
        1. 若文本长度小于最小段长阈值（默认 ``LIGHTLLM_TOKENIZER_MIN_SEGMENT_CHARS=16384``）或无安全切分正则，
           直接返回 ``[text]``，跳过正则扫描开销；
        2. 按 ``LeftmostLongest`` 顺序扫描全部 ``normalized=False`` added token：
           - 命中短 token 或不安全 token：消费跳过不落刀，防止切碎原有匹配；
           - 命中安全切分 token：仅当距上一落刀点满足 ``pos - last_cut >= min_chars`` 时在 ``pos`` 前切分。

        为什么贪心最小段长同时保证粒度与多轮缓存命中率：
        - 自动把 ``"<|im_end|>\\n"``（11 字符）等微碎段并入下一轮，防止密集特殊 token 刷爆 LRU 条目上限；
        - 落刀条件只依赖当前位置左侧的历史文本，因此多轮对话在末尾追加新 turn 时，前面所有历史段的切分
          边界严格保持不变，历史段 100% 命中 ``_SegmentLRUCache``。

        Demo（假设 ``min_chars = 16``）：
        - 输入：``"<|im_start|>user\\nhello world!<|im_end|>\\n<|im_start|>assistant\\nok"``
        - ``pos=0``（``<|im_start|>``）：``0 - 0 < 16`` 不切；
        - ``pos=28``（``<|im_end|>``）：``28 - 0 >= 16`` 落刀，``last_cut=28``；
        - ``pos=39``（``<|im_start|>``）：``39 - 28 = 11 < 16`` 不切，与 ``"<|im_end|>\\n"`` 合并；
        - 输出：``["<|im_start|>user\\nhello world!", "<|im_end|>\\n<|im_start|>assistant\\nok"]``。
        """
        min_chars = max(1, _MIN_SEGMENT_CHARS if self._min_segment_chars is None else self._min_segment_chars)
        if self._scan_regex is None or len(text) < min_chars:
            return [text]

        cut_positions = [0]
        last_cut = 0
        safe_tokens = self._safe_split_tokens
        for match in self._scan_regex.finditer(text):
            if match.group() not in safe_tokens:
                # 命中短 token 或不安全 added token：消费跳过但不切分，避免破坏其匹配完整性
                continue
            pos = match.start()
            if pos - last_cut >= min_chars:
                cut_positions.append(pos)
                last_cut = pos

        if len(cut_positions) == 1:
            return [text]
        cut_positions.append(len(text))
        return [text[cut_positions[i] : cut_positions[i + 1]] for i in range(len(cut_positions) - 1)]

    @classmethod
    def _build_safe_matcher(cls, backend: RustTokenizer) -> Tuple[Optional[re.Pattern], FrozenSet[str], Optional[str]]:
        """构建全量消费扫描正则与安全切分 token 集合；不满足安全条件时返回空配置禁用切段。"""
        all_raw_tokens, safe_candidates, unsafe_raw_tokens = cls._collect_raw_added_tokens(backend=backend)
        if not safe_candidates or len(all_raw_tokens) > _MAX_SCAN_ADDED_TOKENS:
            return None, frozenset(), None

        if unsafe_raw_tokens:
            # 排除与不安全 token 存在包含或任意首尾交错重叠的候选，防御 single_word 拒匹配等连锁边界效应
            safe_candidates = [
                cand
                for cand in safe_candidates
                if not any(cls._has_any_overlap(a=cand, b=unsafe) for unsafe in unsafe_raw_tokens)
            ]

        safe_split_list = sorted(set(safe_candidates), key=len, reverse=True)
        if not safe_split_list:
            return None, frozenset(), None

        sample_token = safe_split_list[0]
        if not cls._verify_split_equivalence(backend=backend, split_tok=sample_token):
            return None, frozenset(), None

        # 全量 normalized=False token 按长串优先编入扫描正则，严格复刻 Aho-Corasick LeftmostLongest 顺序
        scan_tokens = sorted(all_raw_tokens, key=len, reverse=True)
        scan_regex = re.compile("|".join(re.escape(tok) for tok in scan_tokens))
        return scan_regex, frozenset(safe_split_list), sample_token

    @classmethod
    def _collect_raw_added_tokens(cls, backend: RustTokenizer) -> Tuple[List[str], List[str], List[str]]:
        """遍历词表中全部 ``normalized=False`` added token，分类为全量集合、安全候选与不安全集合。"""
        decoder = backend.get_added_tokens_decoder()
        if not decoder:
            return [], [], []

        all_raw_tokens: List[str] = []
        safe_candidates: List[str] = []
        unsafe_raw_tokens: List[str] = []
        seen_raw = set()

        for added in decoder.values():
            content = added.content
            if not content or added.normalized:
                # normalized=True 的 token 在第一轮切分之后才于各子段内部独立匹配，不参与第一轮原文竞争
                continue
            if content not in seen_raw:
                seen_raw.add(content)
                all_raw_tokens.append(content)

            is_plain = not added.lstrip and not added.rstrip and not added.single_word
            if is_plain:
                # 首字符须既非空白又非词字符（如 '<'、'['），与切分后的串尾边界语义一致
                lead = content[0]
                if len(content) >= 3 and not lead.isspace() and not lead.isalnum() and lead != "_":
                    safe_candidates.append(content)
            else:
                unsafe_raw_tokens.append(content)

        return all_raw_tokens, safe_candidates, unsafe_raw_tokens

    @staticmethod
    def _verify_split_equivalence(backend: RustTokenizer, split_tok: str) -> bool:
        """用典型探针实测在 ``split_tok`` 前切断是否与整串编码逐 token 严格一致。"""
        probe_pairs = (
            ("hello", f"{split_tok}world"),
            ("hello ", f"{split_tok} world"),
            (f"{split_tok}hello", f"{split_tok}world"),
        )
        for left, right in probe_pairs:
            full_ids = backend.encode(left + right, add_special_tokens=False).ids
            left_ids = backend.encode(left, add_special_tokens=False).ids
            right_ids = backend.encode(right, add_special_tokens=False).ids
            if full_ids != left_ids + right_ids:
                return False
        return True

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


class _SegmentLRUCache:
    """线程安全的“字节容量 + 条数”双限文本分段 LRU 缓存。

    设计要点与样例：
    - **双维度淘汰**：同时受 ``max_bytes``（如 256MB）与 ``max_entries``（如 16384）约束，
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
