"""长文本与多轮对话快速分词加速器。

本模块面向 HuggingFace ``PreTrainedTokenizerFast``（底层为 Rust ``tokenizers.Tokenizer``），
在不改变任何分词结果（与原生 ``tokenizer.encode`` 保持逐 token 严格等价）的前提下，
针对推理服务中最耗时的两类高延迟场景进行加速：

1. **多轮对话 / Agent 续轮（Prefix Segment Reuse）**：
   Chat / Agent 请求每轮仅在历史消息末尾追加新 turn，前缀模板往往以 ``<|im_start|>`` 等
   added token 分隔。通过 ``AddedTokenSegmenter`` 在安全分隔符之前切段，并用线程安全
   ``_SegmentLRUCache`` 缓存各段 ``np.int64`` 数组，续轮只需编码新增的末尾 turn。

2. **超长纯文本 / 超长单段冷启动（Multi-Core Chunking）**：
   单次调用 ``tokenizer.encode`` 只能使用单核 CPU，1M token 冷编码通常耗时数秒；
   ``ParallelChunkSplitter`` 借助 ``pre_tokenizer`` 在局部窗口定位候选切分点，
   通过一次批量短窗验证严格满足 ``encode(L + R) == encode(L) + encode(R)`` 后，
   调用 Rust ``encode_batch_fast``（内部基于 Rayon 释放 GIL 多核并行）并行编码再拼接。

整体类层次按“外层入口 -> 核心编排器 -> 各职责组件 -> 底层工具”自顶向下组织：
- ``get_fast_tokenizer_accelerator``：统一入口与实例复用缓存；
- ``FastTokenizerAccelerator``：总编排器，串联分段、缓存读写、多核分块与前后缀拼接；
- ``AddedTokenSegmenter``：安全 added-token 正则构造与对话轮次切段；
- ``_SegmentLRUCache``：按字节总量与条数双重淘汰的线程安全分段 LRU 缓存；
- ``ParallelChunkSplitter``：pre-tokenizer 边界探测与批量等价性校验分块器；
- ``_PostProcessorSpec``：全局 BOS/EOS 前后缀探测结果封装，复杂模板自动回退原生路径。
"""

import os
import re
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
from tokenizers import Tokenizer as RustTokenizer
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

try:
    # Transformers 5.x 将 Rust fast backend 抽为 TokenizersBackend，Qwen2TokenizerFast 等子类直系继承自它
    from transformers import TokenizersBackend as _FastTokenizerBase
except ImportError:
    _FastTokenizerBase = PreTrainedTokenizerFast

# ---------------------------------------------------------------------------
# 运行期可调环境变量（默认兼顾多轮命中率与长文本多核吞吐）
# ---------------------------------------------------------------------------
# 分段 LRU 缓存总内存上限（MB），设为 0 可关闭缓存
_DEFAULT_CACHE_MB = int(os.getenv("LIGHTLLM_TOKENIZER_CACHE_MB", "256"))
# 分段 LRU 缓存最大条目数，避免大量短片段导致哈希表膨胀
_DEFAULT_CACHE_MAX_ENTRIES = int(os.getenv("LIGHTLLM_TOKENIZER_CACHE_MAX_ENTRIES", "4096"))
# 多核分块的单块最小字符数（单段至少达到 2 倍该值才触发切块，避免短文本切块探测开销）
_CHUNK_MIN_CHARS = max(1, int(os.getenv("LIGHTLLM_TOKENIZER_CHUNK_MIN_CHARS", "16384")))
# 单段最多切分的并行块数，默认按 CPU 核数在 [8, 64] 范围内自适应
_MAX_CHUNKS = max(1, int(os.getenv("LIGHTLLM_TOKENIZER_MAX_CHUNKS", str(min(64, max(8, os.cpu_count() or 8))))))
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
    """长文本与多轮对话快速编码编排器。

    执行主流程（``encode_to_numpy``）：
    1. 前置安全性检查（padding/truncation/post_processor 不可加速时返回 ``None`` 兜底）；
    2. 由 ``AddedTokenSegmenter`` 按安全 added-token 切段；
    3. 向 ``_SegmentLRUCache`` 批量查询命中段，仅收集未命中段；
    4. 对未命中段使用 ``ParallelChunkSplitter`` 切块，统一打包调用 Rust ``encode_batch_fast``；
    5. 回填 LRU 缓存后，按 ``add_special_tokens`` 拼接全局前后缀并输出连续 ``np.int64`` 数组。

    端到端样例（以 2 轮 Chat 对话 + ``<bos>`` 前缀为例）：
    - 输入 ``prompt``：
      ``"<|im_start|>user\\nHi<|im_end|>\\n<|im_start|>assistant\\nHello!<|im_end|>"``
    - ``AddedTokenSegmenter.split`` 切为 4 段：
      ``["<|im_start|>user\\n", "<|im_end|>\\n", "<|im_start|>assistant\\nHello!", "<|im_end|>"]``
    - 若第 1~3 段此前已编码过，``_SegmentLRUCache`` 直接命中，仅将第 4 段送入 ``encode_batch_fast``；
      若第 3 段是长达 100 万字的超长文本，则会再经 ``ParallelChunkSplitter`` 拆块后多核并行编码；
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
        self.chunk_splitter = ParallelChunkSplitter(backend=self.backend)
        self._post_spec = _PostProcessorSpec.probe(
            backend=self.backend,
            sample_added_tok=self.segmenter.sample_token,
        )

    def _can_accelerate(self, prompt: str, add_special_tokens: bool) -> bool:
        """检查当前编码选项是否满足与原生 ``encode`` 严格等价的前置条件。"""
        if _DISABLE_ACCEL:
            return False
        # 若开启了自动截断、填充或把特殊 token 当普通文本切分，跨段/跨块无法保证等价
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
        if not self._can_accelerate(prompt=prompt, add_special_tokens=add_special_tokens):
            return None

        if not prompt:
            # 空文本的 post_processor（例如是否仍补 BOS/EOS）交由 HF 原逻辑处理以保证完全一致
            if add_special_tokens and self._post_spec.has_affixes:
                return None
            return np.empty(0, dtype=np.int64)

        segments = self.segmenter.split(text=prompt)
        # 未触发多段切分、未启用缓存且达不到多核分块条件时，直接回退单次原调用避免额外调度
        if (
            len(segments) == 1
            and not self.cache.enabled
            and self.chunk_splitter.num_chunks_for(seg_len=len(prompt)) <= 1
        ):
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
        """批量分块编码所有缓存未命中段，并同步回填结果与缓存。"""
        all_chunks: List[str] = []
        seg_chunk_ranges: List[Tuple[int, int, int]] = []
        for seg_idx in miss_indices:
            chunks = self.chunk_splitter.split(segment=segments[seg_idx])
            start_chunk = len(all_chunks)
            all_chunks.extend(chunks)
            seg_chunk_ranges.append((seg_idx, start_chunk, len(all_chunks)))

        # 所有块已带有上下文安全前缀处理且最后统一拼 post_processor，这里统一设 add_special_tokens=False
        encodings = self.backend.encode_batch_fast(all_chunks, add_special_tokens=False)
        to_cache: List[Tuple[str, np.ndarray]] = []
        for seg_idx, start_chunk, end_chunk in seg_chunk_ranges:
            seg_arr = _encodings_to_int64(encodings=encodings, start_c=start_chunk, end_c=end_chunk)
            cached_arrays[seg_idx] = seg_arr
            to_cache.append((segments[seg_idx], seg_arr))
        self.cache.put_many(items=to_cache)


class AddedTokenSegmenter:
    """基于安全 added-token 的多轮文本切段器。

    原理说明：
    在 HuggingFace ``tokenizers`` 的 Trie/Aho-Corasick 匹配中，added token 在进入 pre-tokenizer
    之前先被切出；如果某个 added token 满足：
    - ``lstrip=False`` & ``rstrip=False``（不会吞掉左侧或右侧的空白字符）；
    - ``single_word=False``（匹配不依赖两侧字符是否为词边界）；
    - ``normalized=False``（原文直匹配，不受 normalizer 跨边界改写影响）；
    - 且不与任何不安全的 added token 存在子串重叠，
    则**在该 added token 起始位置之前切断**能保证前后两段在正则化、pre-tokenize 与 BPE 阶段完全互不干扰，
    从而实现与整体文本一次性编码 100% 字节级等价。

    样例对比：
    - 安全切分（``<|im_start|>`` 的 ``lstrip=rstrip=single_word=normalized=False``）：
      ``"abc\\n<|im_start|>user"`` -> 切为 ``["abc\\n", "<|im_start|>user"]``；
      ``"abc\\n"`` 与 ``"<|im_start|>user"`` 各自独立编码后拼接，结果与整串编码完全一致。
    - 不可切分示例（假设 ``<|pad|>`` 设置了 ``lstrip=True``）：
      ``"hello   <|pad|>world"`` 中 ``<|pad|>`` 会吞掉左侧空格；若强行在 ``<|pad|>`` 前切断，
      左侧 ``"hello   "`` 就会把空格单独编成 token，破坏等价性，因此构建正则时必须排除 ``<|pad|>``。
    """

    def __init__(self, backend: RustTokenizer):
        self._split_regex, self.sample_token = self._build_safe_regex(backend=backend)

    @staticmethod
    def _build_safe_regex(backend: RustTokenizer) -> Tuple[Optional[re.Pattern], Optional[str]]:
        decoder = backend.get_added_tokens_decoder()
        if not decoder:
            return None, None

        safe_contents: List[str] = []
        unsafe_contents: List[str] = []
        for added in decoder.values():
            content = added.content
            if not content:
                continue
            if not added.lstrip and not added.rstrip and not added.single_word and not added.normalized:
                safe_contents.append(content)
            else:
                unsafe_contents.append(content)

        if not safe_contents:
            return None, None
        if unsafe_contents:
            # 排除与不安全 token 存在包含关系的候选，防止破坏不安全规则的匹配完整性
            safe_contents = [s for s in safe_contents if not any((u in s or s in u) for u in unsafe_contents)]

        # 仅选用长度 >= 3 的分隔符（如 <|im_start|>、<|im_end|>），按长串优先构造正则，
        # 避免单字符或极短特殊 token 把一段普通代码/文本切得过碎。
        split_tokens = sorted((s for s in safe_contents if len(s) >= 3), key=len, reverse=True)
        if not split_tokens:
            return None, None

        return re.compile("|".join(re.escape(tok) for tok in split_tokens)), split_tokens[0]

    def split(self, text: str) -> List[str]:
        """在每个安全 added token 起始位置前切分文本；无切分点时直接返回 ``[text]``。"""
        if self._split_regex is None or not text:
            return [text]

        cuts = [0]
        last = 0
        for match in self._split_regex.finditer(text):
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


class ParallelChunkSplitter:
    """面向超长单段的无损并行分块切分器。

    核心挑战：
    不同词表（ByteLevel / BPE / SentencePiece / Metaspace）的预分词规则、正则化状态以及字节合并不尽相同，
    不能在任意字符位置硬切。例如在 ``"programming"`` 中间切断会变成 ``"progr" + "amming"``，导致 BPE merge 不同；
    又或在 ``"   hello"`` 的多字节汉字内部切断会直接破坏编码等价性。
    为此采用“两阶段探测 + 批量等价校验”机制：

    1. **首词前缀检测（``_detect_prepend_first``）**：
       如 ``Metaspace(prepend_scheme='first')`` 对整串首词补 ``▁``：
       ``"hello world"`` 会先变成 ``"▁hello" + "▁world"``。若在空格前切为 ``"hello"`` 与 ``" world"``，
       第二个块虽有空格能变成 ``"▁world"``，但校验左侧窗口时单独编 ``"...hello"`` 若没有前导 ``'x'`` 占位
       就会错误触发一次“句首补 ``▁``”；因此候选点只选空格处（``window[s] == ' '``），并在校验左半窗口时
       拼接 ``left_pad='x'`` 消除假的句首状态。
    2. **候选切分点筛选（``_select_candidates``）**：
       假设段长 100,000 字符分成 4 块（目标切点 25000, 50000, 75000），在每个目标点 ±64 字符窗口
       （如 ``segment[24936:25064]``）运行 ``pre_tokenizer``，挑出最靠近窗心的词边界作为候选点，
       完全跳过整串扫描开销。
    3. **批量严格等价校验（``_verify_cuts``）**：
       对每个候选点抓取前后 ±32 字符局部窗口（共 64 字符 ``lw = L + R``），一次打包传给 Rust
       ``encode_batch_fast`` 验证 ``encode(L + R) == encode(L) + encode(R)``。
       若验证通过则保留该切点，若某个特殊边界（如跨换行 ByteLevel regex 或 normalizer NFC 改写）未通过
       验证则跳过该点，宁可相邻两块合并也不产生任何 1 token 误差。
    """

    def __init__(self, backend: RustTokenizer):
        self.backend = backend
        self._prepend_first = self._detect_prepend_first()

    def _detect_prepend_first(self) -> bool:
        """探测预分词器是否在整串首字符处添加不同于中间位置的前缀（如 Metaspace first）。"""
        for probe in ("a", "hello"):
            no_prefix = self.backend.encode(probe, add_special_tokens=False).ids
            with_prefix = self.backend.encode("x" + probe, add_special_tokens=False).ids
            x_only = self.backend.encode("x", add_special_tokens=False).ids
            if len(no_prefix) == 1 and len(x_only) == 1 and len(with_prefix) == 2 and no_prefix[0] != with_prefix[1]:
                return True
        return False

    def num_chunks_for(self, seg_len: int) -> int:
        """按单块最小字符数与最大块数上限计算目标并行块数（至少为 1）。"""
        if self.backend.pre_tokenizer is None or _CHUNK_MIN_CHARS <= 0 or _MAX_CHUNKS <= 1:
            return 1
        return max(1, min(_MAX_CHUNKS, seg_len // _CHUNK_MIN_CHARS))

    def split(self, segment: str) -> List[str]:
        """将超长文本段切分为多个安全并行块；未达阈值或无可用切点时返回原段。"""
        seg_len = len(segment)
        num_chunks = self.num_chunks_for(seg_len=seg_len)
        if num_chunks <= 1:
            return [segment]

        candidates = self._select_candidates(segment=segment, pre_tok=self.backend.pre_tokenizer, num_chunks=num_chunks)
        if not candidates:
            return [segment]

        verified = self._verify_cuts(segment=segment, candidates=candidates)
        if not verified:
            return [segment]

        cuts = [0, *verified, seg_len]
        return [segment[cuts[i] : cuts[i + 1]] for i in range(len(cuts) - 1)]

    def _select_candidates(self, segment: str, pre_tok: Any, num_chunks: int) -> List[int]:
        """在等分点附近的局部窗口运行 ``pre_tokenizer``，挑选最靠近窗心的候选切分位置。"""
        seg_len = len(segment)
        step = seg_len // num_chunks
        candidates: List[int] = []
        last_cut = 0

        for i in range(1, num_chunks):
            target = i * step
            w_start = max(last_cut + 1, target - 64)
            w_end = min(seg_len, target + 64)
            if w_end - w_start < 32:
                continue

            window = segment[w_start:w_end]
            mid = len(window) // 2
            best_s: Optional[int] = None
            best_dist = 1 << 30
            for _, (s, _) in pre_tok.pre_tokenize_str(window):
                if 16 <= s <= len(window) - 16:
                    # prepend_first 模式下仅允许从空格处切开，保证右侧子块开头的空格正好映射出前缀 ▁
                    if self._prepend_first and window[s] != " ":
                        continue
                    dist = abs(s - mid)
                    if dist < best_dist:
                        best_dist = dist
                        best_s = s
            if best_s is not None:
                pos = w_start + best_s
                candidates.append(pos)
                last_cut = pos
        return candidates

    def _verify_cuts(self, segment: str, candidates: List[int]) -> List[int]:
        """对全部候选切分点做单次批量短窗编码校验，筛除不可拼接的边界。"""
        seg_len = len(segment)
        normalizer = self.backend.normalizer
        left_pad = "x" if self._prepend_first else ""
        verify_inputs: List[str] = []
        valid_candidates: List[int] = []

        for pos in candidates:
            l_start = max(0, pos - 32)
            lw = segment[l_start : min(seg_len, pos + 32)]
            rel = pos - l_start
            if normalizer is not None and normalizer.normalize_str(lw) != lw:
                if normalizer.normalize_str(lw) != normalizer.normalize_str(lw[:rel]) + normalizer.normalize_str(
                    lw[rel:]
                ):
                    continue
            valid_candidates.append(pos)
            verify_inputs.extend((left_pad + lw, left_pad + lw[:rel], lw[rel:]))

        if not valid_candidates:
            return []

        verify_encs = self.backend.encode_batch_fast(verify_inputs, add_special_tokens=False)
        return [
            pos
            for idx, pos in enumerate(valid_candidates)
            if verify_encs[idx * 3].ids == verify_encs[idx * 3 + 1].ids + verify_encs[idx * 3 + 2].ids
        ]


@dataclass(frozen=True)
class _PostProcessorSpec:
    """``post_processor`` 探测结果：描述 ``add_special_tokens=True`` 时的固定全局前后缀。

    设计原因与样例：
    为保证分段缓存与多核分块可拼接，所有分段/分块编码阶段均设 ``add_special_tokens=False``
    （否则 4 个分块会在中间被错误地插入 4 次 ``<bos>/<eos>``），最后再在整串首尾一次性补齐前后缀：

    - **常见固定模板（``supported=True``）**：
      如 Llama 的 ``TemplateProcessing(single="<bos> $A <eos>")``：
      - 探针 ``"hello"``：``full=[1, 15339, 2]``，``body=[15339]`` → 剥出 ``prefix=[1], suffix=[2]``；
      - 探针 ``"hello world"`` 与 ``"<|im_start|>hello"``：剥出的同样是 ``prefix=[1], suffix=[2]``；
      因此可直接缓存 ``prefix_ids=[1], suffix_ids=[2]``，后续百万长文拼接后只需前后拼上 ``[1]`` 与 ``[2]``。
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


def _encodings_to_int64(encodings: Any, start_c: int, end_c: int) -> np.ndarray:
    """将 Rust ``encode_batch_fast`` 返回的连续区间 Encoding 合并为一维 ``np.int64`` 数组。"""
    if end_c - start_c == 1:
        ids = encodings[start_c].ids
        return np.fromiter(ids, dtype=np.int64, count=len(ids))
    total_len = sum(len(encodings[c]) for c in range(start_c, end_c))
    out = np.empty(total_len, dtype=np.int64)
    pos = 0
    for c in range(start_c, end_c):
        chunk_ids = encodings[c].ids
        clen = len(chunk_ids)
        out[pos : pos + clen] = chunk_ids
        pos += clen
    return out
