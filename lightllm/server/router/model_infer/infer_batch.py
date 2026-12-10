import enum
import torch
import collections
import pickle

from sortedcontainers import SortedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Dict, Tuple, Optional, Callable, Any, Union, Sequence
from lightllm.common.req_manager import ReqManager
from lightllm.common.attention_state import AttentionStateManager
from lightllm.utils.infer_utils import mark_start, mark_end
from lightllm.server.core.objs import Req, SamplingParams, FinishStatus, ShmReqManager
from lightllm.server.router.dynamic_prompt.radix_cache import RadixCache, TreeNode
from lightllm.server.router.dynamic_prompt.hybrid_att_radix_cache import (
    HybridAttPagedRadixCache,
    HybridAttPagedTreeNode,
)
from lightllm.utils.log_utils import init_logger
from lightllm.server.multimodal_params import MultimodalParams
from lightllm.utils.envs_utils import get_env_start_args, enable_thinking_budget
from lightllm.utils.multimodal_chunk_utils import adjust_mm_chunk_end, clamp_mm_cache_len, get_mm_input_spans
from lightllm.server.pd_io_struct import PDDecodeNodeInfo
from lightllm.server.embed_cache.embed_cache_client import CpuEmbedCacheClient
from lightllm.server.multi_level_kv_cache import CachePlacementController, CacheTier
from lightllm.server.router.model_infer.infer_req_ext import FinalTokenMetadataExt, PromptSelectedLogprobsExt
from lightllm.server.router.model_infer.req_token_index import create_req_token_index
from lightllm.server.router.model_infer.structured_output.state import ConstraintState

if TYPE_CHECKING:
    from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend
    from lightllm.server.router.model_infer.structured_output.state_factory import OutputConstraintStateFactory

logger = init_logger(__name__)


def get_req_hybrid_block_hashs(req_obj: Any) -> List[int]:
    """Return cached hybrid block hashes for real InferReq objects, with duck-typed fallback for mocks."""
    getter = getattr(req_obj, "get_hybrid_block_hashs", None)
    if callable(getter):
        return getter()
    return req_obj.shm_req.hybrid_token_hash_list.get_all()


def get_yoco_decoder_tail_window() -> int:
    """Return the minimum final-chunk token count required to populate YoCo decoder SWA without replay."""
    backend = getattr(g_infer_context, "backend", None)
    model = getattr(backend, "model", None) if backend is not None else None
    return max(0, int(getattr(model, "yoco_decoder_tail_window", 0) or 0))


@dataclass
class InferenceContext:
    backend: Optional["ModeBackend"] = None
    req_manager: ReqManager = None  # gpu 请求管理
    att_state_manager: AttentionStateManager = None
    radix_cache: Union[HybridAttPagedRadixCache, RadixCache] = None
    shm_req_manager: ShmReqManager = None  # 共享内存请求对象管理
    requests_mapping: Dict[int, "InferReq"] = None
    infer_req_ids = None
    vocab_size = None
    cpu_embed_cache_client: Optional[CpuEmbedCacheClient] = None
    cache_placement_controller: Optional[CachePlacementController] = None
    output_constraint_state_factory: Optional["OutputConstraintStateFactory"] = None
    token_lookback_depth: int = 0

    overlap_stream: torch.cuda.Stream = None  # 一些情况下推理进程进行异步折叠操作的异步流对象。
    is_hybrid_att_model: bool = False  # 使用大小页 checkpoint 的混合 attention 模型。

    def register(
        self,
        backend: "ModeBackend",
        req_manager: ReqManager,
        radix_cache: Union[HybridAttPagedRadixCache, RadixCache],
        shm_req_manager: ShmReqManager,
        vocab_size: int,
        cache_placement_controller: Optional[CachePlacementController] = None,
        token_lookback_depth: int = 0,
    ):
        self.args = get_env_start_args()
        self.backend: ModeBackend = backend
        self.req_manager = req_manager
        self.att_state_manager = backend.model.att_state_manager
        self.req_sampling_manager = self.req_manager.req_sampling_params_manager
        self.radix_cache = radix_cache
        self.shm_req_manager = shm_req_manager
        self.cache_placement_controller = cache_placement_controller
        self.token_lookback_depth = token_lookback_depth

        self.requests_mapping = {}
        self.infer_req_ids = []
        self.radix_cache_insert_epoch = 0

        self.vocab_size = vocab_size

        self.is_hybrid_att_model = backend.is_hybrid_att_model
        self.output_constraint_state_factory = self._init_output_constraint_state_factory()

        return

    def _init_output_constraint_state_factory(self) -> Optional["OutputConstraintStateFactory"]:
        use_xgrammar = self.args.output_constraint_mode == "xgrammar"
        if not use_xgrammar and not enable_thinking_budget():
            return None

        from lightllm.server.router.model_infer.structured_output.state_factory import OutputConstraintStateFactory

        tokenizer = None
        if use_xgrammar:
            from lightllm.server.tokenizer import get_tokenizer

            # HTTP workers already compiled the grammar. Inference needs only the
            # shared tokenizer information to deserialize their artifacts.
            tokenizer = get_tokenizer(
                self.args.model_dir, self.args.tokenizer_mode, trust_remote_code=self.args.trust_remote_code
            )
        return OutputConstraintStateFactory(
            tokenizer=tokenizer,
            vocab_size=self.vocab_size,
            eos_ids=self.args.eos_id,
        )

    def init_cpu_embed_cache_client(self):
        self.cpu_embed_cache_client = CpuEmbedCacheClient(create_meta_data=False, init_shm_data=False)
        return

    def get_overlap_stream(self) -> torch.cuda.Stream:
        if self.overlap_stream is None:
            self.overlap_stream = torch.cuda.Stream()
        return self.overlap_stream

    def add_reqs(self, requests: List[Tuple[int, int, Any, int]], init_prefix_cache: bool = True) -> List["InferReq"]:
        req_objs: List["InferReq"] = []
        request_ids: List[int] = []
        try:
            for r in requests:
                r_id, r_index, multimodal_params, dp_rank_in_node = r
                assert r_id not in self.requests_mapping.keys()
                req_idx = self.req_manager.alloc()
                if req_idx is None:
                    raise RuntimeError(f"req_manager exhausted while admitting req_id={r_id}")
                try:
                    r_obj = InferReq(
                        req_id=r_id,
                        req_idx=req_idx,
                        shm_index=r_index,
                        dp_rank_in_node=dp_rank_in_node,
                        multimodal_params=multimodal_params,
                        vocab_size=self.vocab_size,
                        init_prefix_cache=init_prefix_cache,
                    )
                except BaseException:
                    self.req_manager.free([req_idx])
                    raise
                self.requests_mapping[r_id] = r_obj
                request_ids.append(r_id)
                req_objs.append(r_obj)
        except BaseException:
            # Roll back any earlier requests admitted in this batch so partial failure
            # neither leaks req_idx / KV / radix / SHM slots nor leaves unreachable
            # entries in requests_mapping (without marking SHM finish_status).
            free_token_index: List = []
            free_req_idxs: List[int] = []
            for r_id, r_obj in zip(request_ids, req_objs):
                self.requests_mapping.pop(r_id, None)
                try:
                    self._free_req_mem_without_radix_insert(free_token_index=free_token_index, req=r_obj)
                except Exception as cleanup_exc:
                    logger.warning("Cleanup failed while rolling back admitted req_id=%s: %r", r_id, cleanup_exc)
                free_req_idxs.append(r_obj.req_idx)
                if getattr(r_obj, "shm_req", None) is not None:
                    try:
                        self.shm_req_manager.put_back_req_obj(r_obj.shm_req)
                    except Exception as cleanup_exc:
                        logger.warning(
                            "SHM put_back failed while rolling back admitted req_id=%s: %r", r_id, cleanup_exc
                        )
                    r_obj.shm_req = None
            non_empty = [t for t in free_token_index if t.numel() > 0]
            if non_empty and getattr(self, "att_state_manager", None) is not None:
                self.att_state_manager.full_att_allocator.free(torch.cat(non_empty))
            if free_req_idxs:
                self.req_manager.free(free_req_idxs)
            raise

        self.infer_req_ids.extend(request_ids)

        # diverse mode 下，建立一组请求间的主从关系
        if get_env_start_args().diverse_mode:
            group_reqs: Dict[int, InferReq] = collections.defaultdict(lambda: [None, list()])
            for r_id in request_ids:
                req: InferReq = g_infer_context.requests_mapping[r_id]
                group_req_id = req.shm_req.group_req_id
                if req.req_id == group_req_id:
                    group_reqs[group_req_id][0] = req
                else:
                    group_reqs[group_req_id][1].append(req)

            for group_req_id, (master_req, slave_reqs) in group_reqs.items():
                master_req: InferReq = master_req
                master_req.slave_reqs.extend(slave_reqs)
                for slave_req in slave_reqs:
                    slave_req: InferReq = slave_req
                    slave_req.related_master_req = master_req

        return req_objs

    def probe_hybrid_prefix_len(self, shm_req, total_len: int, image_block_spans) -> int:
        """Read-only probe of the longest resumable hybrid radix prefix length (no refcount mutation)."""
        cache = self.radix_cache
        if cache is None or shm_req.sample_params.disable_prompt_cache:
            return 0
        hash_page_size = self.args.linear_att_hash_page_size
        block_hashs = shm_req.hybrid_token_hash_list.get_all()
        yoco_tail_window = get_yoco_decoder_tail_window()
        max_match_cap = max(0, total_len - yoco_tail_window) if yoco_tail_window > 0 else (total_len - 1)
        match_tokens = min(len(block_hashs) * hash_page_size, max_match_cap)
        match_tokens = max(0, match_tokens) // hash_page_size * hash_page_size
        block_hashs = block_hashs[: match_tokens // hash_page_size]
        if match_tokens <= 1 or not block_hashs:
            return 0
        probe_fn = getattr(cache, "probe_prefix_len_by_hashes", None)
        if callable(probe_fn):
            big_page_token_num = hash_page_size * self.args.linear_att_page_block_num
            max_req_total_len = getattr(self.args, "max_req_total_len", None)
            big_page_is_disable = max_req_total_len is not None and big_page_token_num > max_req_total_len
            can_alloc_fn = getattr(self, "get_can_alloc_token_num", None)
            can_alloc = (
                can_alloc_fn()
                if (
                    getattr(self, "att_state_manager", None) is not None
                    and callable(can_alloc_fn)
                    and not big_page_is_disable
                )
                else None
            )
            return int(
                probe_fn(
                    block_hashs=block_hashs,
                    mm_input_spans=image_block_spans,
                    big_page_is_disable=big_page_is_disable,
                    can_alloc_token_num=can_alloc,
                )
            )
        key = torch.as_tensor(shm_req.shm_prompt_ids.arr[:match_tokens], dtype=torch.int64, device="cpu")
        while block_hashs:
            node, matched_len, _ = cache.match_prefix(
                key,
                block_hashs=block_hashs,
                update_refs=False,
                return_mem_indexes=False,
                mm_input_spans=image_block_spans,
            )
            if node is None:
                return 0
            for image_start, image_end in image_block_spans:
                if image_start < matched_len < image_end:
                    limit = image_start // hash_page_size * hash_page_size
                    key, block_hashs = key[:limit], block_hashs[: limit // hash_page_size]
                    break
            else:
                return int(matched_len)
        return 0

    def is_shm_req_cross_dp_fetch_eligible(self, shm_req) -> bool:
        """Exclude requests whose per-token captures or cache flags cannot be skipped via KV transfer."""
        args = getattr(self, "args", None) or getattr(getattr(self, "backend", None), "args", None)
        if getattr(args, "enable_return_routed_experts", False):
            return False
        if getattr(args, "enable_prompt_logprobs", False):
            return False
        from lightllm.common.basemodel.logprobs_manager import PromptLogprobsCaptureManager

        try:
            prompt_logprobs_mgr = PromptLogprobsCaptureManager.get_instance()
        except KeyError:
            prompt_logprobs_mgr = PromptLogprobsCaptureManager._instance
        if prompt_logprobs_mgr is not None and prompt_logprobs_mgr.is_buffer_initialized():
            return False
        sample_params = shm_req.sample_params
        if sample_params.disable_prompt_cache:
            return False
        if getattr(sample_params, "prompt_logprobs", -1) >= 0:
            return False
        if getattr(sample_params, "return_routed_experts", False):
            return False
        return True

    def probe_hybrid_prefix_len_fast(self, shm_index: int, multimodal_params: Any) -> Tuple[int, bool]:
        """Zero-alloc read-only foreign request probe for two-phase cross-DP KV fetch.

        Returns ``(probed_usable_len, fetch_eligible)``. Pure-text requests never open or mmap
        ``shm_prompt_ids`` or ``shm_logprobs``.
        """
        cache = self.radix_cache
        if cache is None:
            return 0, False
        shm_req = self.shm_req_manager.get_req_obj_by_index(shm_index)
        try:
            if not self.is_shm_req_cross_dp_fetch_eligible(shm_req):
                return 0, False
            total_len = int(shm_req.input_len)
            hash_page_size = self.args.linear_att_hash_page_size
            hash_size = int(shm_req.hybrid_token_hash_list.size)
            yoco_tail_window = get_yoco_decoder_tail_window()
            max_match_cap = max(0, total_len - yoco_tail_window) if yoco_tail_window > 0 else (total_len - 1)
            match_tokens = min(hash_size * hash_page_size, max_match_cap)
            match_tokens = max(0, match_tokens) // hash_page_size * hash_page_size
            if match_tokens <= 1:
                return 0, True

            mm_input_spans: Sequence[Tuple[int, int]] = ()
            if self.args.disable_chunked_mm_input and multimodal_params is not None:
                mm_dict = multimodal_params.to_dict() if hasattr(multimodal_params, "to_dict") else multimodal_params
                if mm_dict and (mm_dict.get("images") or mm_dict.get("audios")):
                    shm_req.link_prompt_ids_shm_array()
                    mm_input_spans = get_mm_input_spans(shm_req.shm_prompt_ids.arr[:total_len], mm_dict)

            match_block_num = match_tokens // hash_page_size
            block_hashs = shm_req.hybrid_token_hash_list.get_all()[:match_block_num]
            if not block_hashs:
                return 0, True
            big_page_token_num = hash_page_size * self.args.linear_att_page_block_num
            max_req_total_len = getattr(self.args, "max_req_total_len", None)
            big_page_is_disable = max_req_total_len is not None and big_page_token_num > max_req_total_len
            can_alloc_fn = getattr(self, "get_can_alloc_token_num", None)
            can_alloc = (
                can_alloc_fn()
                if (
                    getattr(self, "att_state_manager", None) is not None
                    and callable(can_alloc_fn)
                    and not big_page_is_disable
                )
                else None
            )
            probed = int(
                cache.probe_prefix_len_by_hashes(
                    block_hashs=block_hashs,
                    mm_input_spans=mm_input_spans,
                    big_page_is_disable=big_page_is_disable,
                    can_alloc_token_num=can_alloc,
                )
            )
            return probed, True
        finally:
            self.shm_req_manager.put_back_req_obj(shm_req)

    def release_unstarted_prefix_cache(self, req: "InferReq") -> None:
        """Release initial radix-cache state of an unstarted request before upgrading to a longer prefix."""
        free_token_index: List = []
        self._free_req_mem_without_radix_insert(free_token_index=free_token_index, req=req)
        non_empty = [t for t in free_token_index if t.numel() > 0]
        if non_empty:
            self.att_state_manager.full_att_allocator.free(torch.cat(non_empty))
        req.token_lookback_taken = False
        req.cur_kv_len = 0
        req.hold_kv_len = 0
        req.token_index.reset()
        req.shm_req.shm_cur_kv_len = 0
        req.shm_req.prompt_cache_len = 0

    def try_rematch_unstarted_req(self, req: "InferReq") -> bool:
        """Upgrade an unstarted request's radix match if a newly completed leader published a longer prefix."""
        epoch = getattr(self, "radix_cache_insert_epoch", 0)
        if (
            self.radix_cache is None
            or req.sampling_param.disable_prompt_cache
            or getattr(req, "skip_radix_cache", False)
        ):
            req._radix_match_epoch = epoch
            return False
        upgraded = False
        if self.is_hybrid_att_model:
            new_len = self.probe_hybrid_prefix_len(req.shm_req, req.get_cur_total_len(), req.mm_input_spans)
            if new_len > req.cur_kv_len:
                prev_prompt_cache_len = int(getattr(req.shm_req, "prompt_cache_len", 0) or 0)
                if (
                    req.cur_kv_len > 0
                    or req.hold_kv_len > 0
                    or req.shared_kv_node is not None
                    or req.tail_small_page_buffer_id is not None
                    or req.hybrid_len_to_big_page_id
                ):
                    self.release_unstarted_prefix_cache(req)
                req._hybrid_match_radix_cache()
                if prev_prompt_cache_len > int(getattr(req.shm_req, "prompt_cache_len", 0) or 0):
                    req.shm_req.prompt_cache_len = prev_prompt_cache_len
                if hasattr(req, "uncached_prefill_tokens"):
                    delattr(req, "uncached_prefill_tokens")
                upgraded = True
        elif req.cur_kv_len == 0 and req.shared_kv_node is None:
            req._match_radix_cache()
            if req.cur_kv_len > 0:
                if hasattr(req, "uncached_prefill_tokens"):
                    delattr(req, "uncached_prefill_tokens")
                upgraded = True
        req._radix_match_epoch = epoch
        return upgraded

    def _get_req_l2_spill_bounds(self, req: "InferReq") -> Tuple[bool, Optional[int]]:
        """Return ``(l2_eligible, l2_max_prefix_len)`` for HostPrefixL2 spilling.

        For pure-text requests ``>= min_tokens``, returns ``(True, None)``.
        For multimodal requests, validates the earliest image/audio token start (failing closed
        to ``(False, 0)`` if metadata is incomplete) and allows ONLY strictly pre-media pure-text
        big pages ``[0, page_end)`` with ``page_end <= earliest_media_start`` when that pre-media
        prefix meets ``min_tokens`` and ``big_page_tokens``.
        """
        backend = getattr(self, "backend", None)
        host_l2 = getattr(backend, "host_prefix_l2", None) if backend is not None else None
        if host_l2 is None:
            return False, None
        if req.shm_req.input_len < host_l2.config.min_tokens:
            return False, None
        if CacheTier.GPU not in getattr(req, "cache_tiers", (CacheTier.GPU,)) or getattr(req, "skip_radix_cache", False):
            return False, None
        if req.sampling_param.disable_prompt_cache:
            return False, None
        pre_media_limit = host_l2.get_pre_media_text_limit(req)
        if pre_media_limit is None:
            return True, None
        aligned_limit = (pre_media_limit // host_l2.big_page_tokens) * host_l2.big_page_tokens
        if aligned_limit < host_l2.config.min_tokens or aligned_limit < host_l2.big_page_tokens:
            return False, 0
        return True, aligned_limit

    def _is_req_l2_eligible(self, req: "InferReq") -> bool:
        eligible, _ = InferenceContext._get_req_l2_spill_bounds(self, req)
        return eligible

    def progressive_publish_hybrid_prefix(self, req: "InferReq", publish_interval_tokens: int = 16384) -> int:
        """Progressively publish completed big-page prefixes of an in-flight hybrid prefill request.

        Transfers ownership of newly completed [shared_kv_len, publish_len) big pages and their KV
        mem indices into ``HybridAttPagedRadixCache``, immediately pinning the deeper shared node
        before releasing the ancestor refcount. If another leader already published the same next
        big page, skips safely (leaving final deduplication to ``_hybrid_att_free_req``) so no
        active request's GPU token indices are ever freed or mutated mid-prefill.
        """
        if (
            not self.is_hybrid_att_model
            or self.radix_cache is None
            or CacheTier.GPU not in getattr(req, "cache_tiers", (CacheTier.GPU,))
            or getattr(req, "skip_radix_cache", False)
            or req.sampling_param.disable_prompt_cache
            or req.filter_mark
            or req.infer_aborted
            or req.finish_status.is_finished()
            or req.wait_pause
            or req.paused
            or req.is_slave_req()
            or not req.cpu_cache_load_task_status.is_not_started()
            or not req.cpu_cache_offload_task_status.is_not_started()
        ):
            return 0

        if req.cur_kv_len >= req.shm_req.input_len:
            return 0
        if req.hybrid_cache_len is None or not req.hybrid_len_to_big_page_id:
            return 0
        if req.shared_kv_node is not None and not req.shared_kv_node.is_big_page_node():
            return 0

        hash_page_size = self.args.linear_att_hash_page_size
        big_page_num = self.args.linear_att_page_block_num
        big_page_tokens = hash_page_size * big_page_num
        if big_page_tokens <= 0:
            return 0

        interval = max(big_page_tokens, (max(big_page_tokens, int(publish_interval_tokens)) // big_page_tokens) * big_page_tokens)
        shared_kv_len = 0 if req.shared_kv_node is None else req.shared_kv_node.node_prefix_total_len
        raw_publish_len = min(req.cur_kv_len, req.hybrid_cache_len) // big_page_tokens * big_page_tokens
        publish_len = (
            clamp_mm_cache_len(raw_publish_len, req.mm_input_spans) // big_page_tokens * big_page_tokens
        )
        if publish_len < shared_kv_len + interval:
            return 0

        needed_ends = range(shared_kv_len + big_page_tokens, publish_len + 1, big_page_tokens)
        for page_end in needed_ends:
            if page_end not in req.hybrid_len_to_big_page_id:
                return 0

        cur_page_num = publish_len // hash_page_size
        all_block_hashs = get_req_hybrid_block_hashs(req)
        if len(all_block_hashs) < cur_page_num:
            return 0
        block_hashs = all_block_hashs[:cur_page_num]

        # Pre-check collision on the first newly-published big page: if another leader already
        # inserted this prefix, skip mid-prefill publish so we never mutate or free GPU KV mem
        # indices while this request may still be read on overlap_stream.
        base_node = req.shared_kv_node if req.shared_kv_node is not None else self.radix_cache.root_node
        first_new_big_hash = block_hashs[(shared_kv_len // hash_page_size) + big_page_num - 1]
        if first_new_big_hash in base_node.children:
            req._progressive_publish_blocked = True
            return 0

        sub_big_pages = SortedDict()
        for page_end in needed_ends:
            sub_big_pages[page_end] = req.hybrid_len_to_big_page_id.pop(page_end)

        input_token_ids = req.get_input_token_ids()
        key = torch.as_tensor(input_token_ids[0:publish_len], dtype=torch.int64, device="cpu")
        value = req.token_index.get_cpu_token_indexes(0, publish_len)
        state_idxs = [None for _ in range(cur_page_num)]
        l2_eligible, l2_max_prefix_len = self._get_req_l2_spill_bounds(req)
        # F1: avoid O(N^2) re-enqueuing already-published [0, shared_kv_len] ancestor big pages
        # on every progressive publish; enqueue ONLY newly published (shared_kv_len, publish_len] nodes.
        enqueue_in_insert = l2_eligible and shared_kv_len == 0
        prefix_len, new_shared_node = self.radix_cache.insert(
            key,
            value,
            block_hashs=block_hashs,
            block_state_idxs=state_idxs,
            len_to_big_page_id=sub_big_pages,
            l2_eligible=enqueue_in_insert,
            l2_max_prefix_len=l2_max_prefix_len if enqueue_in_insert else None,
        )
        assert prefix_len == shared_kv_len, (
            f"progressive_publish_hybrid_prefix expected prefix_len={shared_kv_len}, got {prefix_len}"
        )
        assert new_shared_node is not None and new_shared_node.node_prefix_total_len == publish_len
        if l2_eligible and not enqueue_in_insert:
            new_big_nodes = []
            cur = new_shared_node
            while cur is not None and cur is not base_node and cur.node_prefix_total_len > shared_kv_len:
                if cur.is_big_page_node() and (
                    l2_max_prefix_len is None or cur.node_prefix_total_len <= l2_max_prefix_len
                ):
                    new_big_nodes.append(cur)
                cur = cur.parent
            for node in reversed(new_big_nodes):
                self.radix_cache.enqueue_l2_spill_candidate(node)
        # Pin the deeper shared node BEFORE decrementing the old ancestor so refcounts never dip to 0.
        self.radix_cache.add_node_ref_counter(new_shared_node)
        if req.shared_kv_node is not None:
            self.radix_cache.dec_node_ref_counter(req.shared_kv_node)
        req.shared_kv_node = new_shared_node
        req._progressive_publish_blocked = False
        self.radix_cache_insert_epoch = getattr(self, "radix_cache_insert_epoch", 0) + 1
        return publish_len - shared_kv_len
    def free_a_req_mem(self, free_token_index: List, req: "InferReq"):
        if self.radix_cache is None:
            free_token_index.append(req.token_index.get_free_token_indexes(0, req.hold_kv_len))
        elif CacheTier.GPU not in req.cache_tiers or getattr(req, "skip_radix_cache", False):
            self._free_req_mem_without_radix_insert(free_token_index=free_token_index, req=req)
        else:
            if not self.is_hybrid_att_model:
                self._full_att_free_req(free_token_index=free_token_index, req=req)
            else:
                self._hybrid_att_free_req(free_token_index=free_token_index, req=req)
                assert len(req.hybrid_len_to_big_page_id) == 0
        # A later cache match starts a new KV binding and must collect its own prefix tail.
        req.token_lookback_taken = False
        req.cur_kv_len = 0
        req.hold_kv_len = 0
        # 待释放列表已持有 CPU 快照或 GPU 行视图；reset 清理扩展状态，不改写 GPU 表。
        req.token_index.reset()
        is_local_dp_owner = (
            getattr(self, "backend", None) is None
            or req.dp_rank_in_node == getattr(self.backend, "dp_rank_in_node", req.dp_rank_in_node)
        )
        if is_local_dp_owner:
            req.shm_req.shm_cur_kv_len = req.cur_kv_len
        return

    def _free_req_mem_without_radix_insert(self, free_token_index: List, req: "InferReq"):
        shared_kv_len = 0 if req.shared_kv_node is None else req.shared_kv_node.node_prefix_total_len
        free_token_index.append(req.token_index.get_free_token_indexes(shared_kv_len, req.hold_kv_len))

        if self.is_hybrid_att_model:
            # 释放请求尾部尚未移交给 radix cache 的 hybrid attention 小页状态。
            if req.tail_small_page_buffer_id is not None:
                self.att_state_manager.bounded_att_small_page_allocator.free([req.tail_small_page_buffer_id])
                req.tail_small_page_buffer_id = None
            # 释放请求执行期间申请、但不再插入 radix cache 的大页状态。
            if req.hybrid_len_to_big_page_id:
                self.att_state_manager.bounded_att_big_page_allocator.free(list(req.hybrid_len_to_big_page_id.values()))
                req.hybrid_len_to_big_page_id.clear()

        # 解除请求对已命中 GPU radix cache 前缀节点的引用。
        if req.shared_kv_node is not None:
            self.radix_cache.dec_node_ref_counter(req.shared_kv_node)
            req.shared_kv_node = None
        return

    def _full_att_free_req(self, free_token_index: List, req: "InferReq"):
        page_size = self.args.page_size
        cache_kv_len = req.cur_kv_len // page_size * page_size
        # radix cache 只保存完整页，因此不足一页的有效 KV 和页内预留空间都不会参与插入。
        # 先释放截断后的 [cache_kv_len, hold_kv_len) 区间，再处理可缓存前缀的插入和去重。
        free_token_index.append(req.token_index.get_free_token_indexes(cache_kv_len, req.hold_kv_len))
        input_token_ids = req.get_input_token_ids()
        key = torch.tensor(input_token_ids[0:cache_kv_len], dtype=torch.int64, device="cpu")
        # 请求槽位随后会复用，缓存值使用独立的 CPU 页索引展开结果。
        value = req.token_index.get_cpu_token_indexes(0, cache_kv_len)

        prefix_len, _ = self.radix_cache.insert(key, value)
        self.radix_cache_insert_epoch = getattr(self, "radix_cache_insert_epoch", 0) + 1
        old_prefix_len = 0 if req.shared_kv_node is None else req.shared_kv_node.node_prefix_total_len
        free_token_index.append(req.token_index.get_free_token_indexes(old_prefix_len, prefix_len))
        if req.shared_kv_node is not None:
            assert req.shared_kv_node.node_prefix_total_len <= prefix_len
            self.radix_cache.dec_node_ref_counter(req.shared_kv_node)
            req.shared_kv_node = None
        return

    def _hybrid_att_free_req(self, free_token_index: List, req: "InferReq"):
        assert g_infer_context.is_hybrid_att_model is True
        args = get_env_start_args()
        hash_page_size = args.linear_att_hash_page_size
        big_page_num = args.linear_att_page_block_num
        shared_kv_len = 0 if req.shared_kv_node is None else req.shared_kv_node.node_prefix_total_len
        tail_big_page_token_num = (
            req.hybrid_cache_len // (hash_page_size * big_page_num) * (hash_page_size * big_page_num)
        )
        page_num = req.hybrid_cache_len // hash_page_size
        assert req.hybrid_cache_len >= shared_kv_len
        if req.tail_small_page_buffer_id is not None:
            assert req.hybrid_cache_len <= req.cur_kv_len

        if req.cur_kv_len == 0 and req.hold_kv_len == 0:
            return

        if req.hybrid_cache_len <= req.cur_kv_len and req.tail_small_page_buffer_id is not None:
            # 只有小页可以有 tail_small_page_buffer_id，然后进行小页插入。
            assert page_num % big_page_num != 0
            free_token_index.append(req.token_index.get_free_token_indexes(req.hybrid_cache_len, req.hold_kv_len))
            req.cur_kv_len = req.hybrid_cache_len
            input_token_ids = req.get_input_token_ids()
            key = torch.as_tensor(input_token_ids[0 : req.cur_kv_len], dtype=torch.int64, device="cpu")
            value = req.token_index.get_cpu_token_indexes(0, req.cur_kv_len)
            block_hashs = get_req_hybrid_block_hashs(req)[:page_num]
            state_idxs = [None for _ in range(page_num)]
            state_idxs[-1] = req.tail_small_page_buffer_id
            req.tail_small_page_buffer_id = None
            l2_eligible, l2_max_prefix_len = self._get_req_l2_spill_bounds(req)
            prefix_len, _ = self.radix_cache.insert(
                key,
                value,
                block_hashs=block_hashs,
                block_state_idxs=state_idxs,
                len_to_big_page_id=req.hybrid_len_to_big_page_id,
                l2_eligible=l2_eligible,
                l2_max_prefix_len=l2_max_prefix_len,
            )
            self.radix_cache_insert_epoch = getattr(self, "radix_cache_insert_epoch", 0) + 1
            old_prefix_len = 0 if req.shared_kv_node is None else req.shared_kv_node.node_prefix_total_len
            free_token_index.append(req.token_index.get_free_token_indexes(old_prefix_len, prefix_len))
            if req.shared_kv_node is not None:
                assert req.shared_kv_node.node_prefix_total_len <= prefix_len
                self.radix_cache.dec_node_ref_counter(req.shared_kv_node)
                req.shared_kv_node = None
            return

        if shared_kv_len < tail_big_page_token_num <= req.cur_kv_len:
            free_token_index.append(req.token_index.get_free_token_indexes(tail_big_page_token_num, req.hold_kv_len))
            req.cur_kv_len = tail_big_page_token_num

            assert req.tail_small_page_buffer_id is None
            input_token_ids = req.get_input_token_ids()
            key = torch.as_tensor(input_token_ids[0 : req.cur_kv_len], dtype=torch.int64, device="cpu")
            value = req.token_index.get_cpu_token_indexes(0, req.cur_kv_len)
            cur_page_num = tail_big_page_token_num // hash_page_size
            assert tail_big_page_token_num % hash_page_size == 0
            block_hashs = get_req_hybrid_block_hashs(req)[:cur_page_num]
            state_idxs = [None for _ in range(cur_page_num)]
            l2_eligible, l2_max_prefix_len = self._get_req_l2_spill_bounds(req)
            prefix_len, _ = self.radix_cache.insert(
                key,
                value,
                block_hashs=block_hashs,
                block_state_idxs=state_idxs,
                len_to_big_page_id=req.hybrid_len_to_big_page_id,
                l2_eligible=l2_eligible,
                l2_max_prefix_len=l2_max_prefix_len,
            )
            self.radix_cache_insert_epoch = getattr(self, "radix_cache_insert_epoch", 0) + 1
            old_prefix_len = 0 if req.shared_kv_node is None else req.shared_kv_node.node_prefix_total_len
            free_token_index.append(req.token_index.get_free_token_indexes(old_prefix_len, prefix_len))
            if req.shared_kv_node is not None:
                assert req.shared_kv_node.node_prefix_total_len <= prefix_len
                self.radix_cache.dec_node_ref_counter(req.shared_kv_node)
                req.shared_kv_node = None
            return

        if shared_kv_len <= req.cur_kv_len:
            free_token_index.append(req.token_index.get_free_token_indexes(shared_kv_len, req.hold_kv_len))
            # 该分支不会把 prefill 阶段累积的 big page id 插入 radix cache（典型为 pause/abort
            # 在 prefill 跨过 big page 边界后、到达末尾前触发），需在此显式释放，避免泄漏。

            # 释放本请求 prefill 阶段在 big page 边界上申请、但尚未插入 radix cache 的 big page
            # state buffer。仅当请求未走 insert 分支(小页/大页插入)就被释放时才会有残留，典型场景：
            # big page 模式下请求在 prefill 跨过 big page 边界后、到达末尾前被 pause / abort。
            # 若不释放，会泄漏 big page state slot，并触发 free_a_req_mem 中 dict 为空的断言。
            if req.hybrid_len_to_big_page_id:
                self.att_state_manager.bounded_att_big_page_allocator.free(list(req.hybrid_len_to_big_page_id.values()))
                req.hybrid_len_to_big_page_id.clear()

            req.cur_kv_len = shared_kv_len
            assert req.tail_small_page_buffer_id is None
            if req.shared_kv_node is not None:
                assert req.shared_kv_node.node_prefix_total_len == req.cur_kv_len
                self.radix_cache.dec_node_ref_counter(req.shared_kv_node)
                req.shared_kv_node = None
            return

        assert False, f"error state: cur_kv_len: {req.cur_kv_len}"

    @torch.no_grad()
    def _filter(self, finished_request_ids: List[int], modify_shm_finish_state: bool = True):
        if len(finished_request_ids) == 0:
            return

        should_modify_shm = modify_shm_finish_state and self.backend.is_master_in_dp

        free_req_index = []
        free_token_index = []
        for request_id in finished_request_ids:
            req: InferReq = self.requests_mapping.pop(request_id)
            if self.args.diverse_mode:
                req.clear_master_slave_state()

            if should_modify_shm:
                req.final_token_metadata.dump()

            self.free_a_req_mem(free_token_index, req)

            free_req_index.append(req.req_idx)
            # logger.info(f"infer release req id {req.shm_req.request_id}")
            if should_modify_shm:
                # 释放前兜底：已正常 finished 则 no-op；否则补 finish token 并标 ABORTED。
                req.mark_shm_aborted_finished()
                req.shm_req.shm_infer_released = True
            self.shm_req_manager.put_back_req_obj(req.shm_req)

        if free_token_index:
            self.att_state_manager.full_att_allocator.free(torch.cat(free_token_index))
        self.req_manager.free(free_req_index)

        finished_req_ids_set = set(finished_request_ids)
        self.infer_req_ids = [_id for _id in self.infer_req_ids if _id not in finished_req_ids_set]

    def filter_reqs(self, finished_reqs: List["InferReq"]):
        if finished_reqs:
            self._filter([req.req_id for req in finished_reqs])
        return

    @torch.no_grad()
    def pause_reqs(self, pause_reqs: List["InferReq"], is_master_in_dp: bool):
        if pause_reqs:
            free_token_index = []
            for req in pause_reqs:
                # Never free physical KV pages while PD RDMA transfer tasks are still in flight.
                if req.pd_task_num > (req.pd_task_failed_num + req.pd_task_success_num):
                    continue
                if self.args.diverse_mode:
                    # 发生暂停的时候，需要清除 diverse 模式下的主从关系
                    req.clear_master_slave_state()
                self.free_a_req_mem(free_token_index, req)
                assert req.wait_pause is True
                req.wait_pause = False
                req.paused = True
                if is_master_in_dp:
                    req.shm_req.is_paused = True

            if free_token_index:
                self.att_state_manager.full_att_allocator.free(torch.cat(free_token_index))
        return self

    def recover_paused_reqs(self, paused_reqs: List["InferReq"], is_master_in_dp: bool):
        if paused_reqs:
            # pause_reqs 可能刚刚释放了 KV，因此恢复前重新读取实时可用容量。
            can_alloc_token_num = self.get_can_alloc_token_num()

            for req in paused_reqs:
                # 暂停恢复保持原有的保守语义：只有当前完整序列所需的 KV 页面都有足够空间时才恢复，
                # 才允许执行 radix cache 匹配，避免在容量不足时提前改变引用或重建 hybrid cache 状态。
                alloc_token_num = req.kv_cache_alloc_need(req.get_cur_total_len())
                if alloc_token_num > can_alloc_token_num:
                    break

                prev_prompt_cache_len = int(getattr(req.shm_req, "prompt_cache_len", 0) or 0)
                if getattr(req, "skip_radix_cache", False):
                    req._init_without_prefix_cache(record_prompt_cache_len=False)
                elif g_infer_context.is_hybrid_att_model:
                    req._hybrid_match_radix_cache(record_prompt_cache_len=False)
                else:
                    req._match_radix_cache(record_prompt_cache_len=False)

                if (
                    is_master_in_dp
                    and not getattr(req, "skip_radix_cache", False)
                    and not getattr(req, "_prefill_started", False)
                ):
                    prompt_len = int(getattr(req.shm_req, "input_len", req.cur_kv_len) or 0)
                    cur_total_len = req.get_cur_total_len()
                    if prompt_len <= 0 or cur_total_len <= prompt_len:
                        matched_prompt_len = min(int(req.cur_kv_len), prompt_len) if prompt_len > 0 else int(req.cur_kv_len)
                        if matched_prompt_len > prev_prompt_cache_len:
                            req.shm_req.prompt_cache_len = matched_prompt_len

                assert req.paused is True
                req.paused = False
                if is_master_in_dp:
                    req.shm_req.is_paused = False
                can_alloc_token_num -= alloc_token_num
        return

    def get_can_alloc_token_num(self):
        radix_cache_unref_token_num = 0
        if self.radix_cache is not None:
            radix_cache_unref_token_num = (
                self.radix_cache.get_tree_total_tokens_num() - self.radix_cache.get_refed_tokens_num()
            )
        return self.att_state_manager.full_att_allocator.can_use_mem_size + radix_cache_unref_token_num

    def save_hybrid_state_to_cache(self, b_req_idx: torch.Tensor, reqs: List["InferReq"]):
        """Snapshot request-level attention state at big/small-page boundaries."""
        if not self.is_hybrid_att_model:
            return

        # Request-state snapshot at a big-page boundary.
        big_page_token_num = self.args.linear_att_hash_page_size * self.args.linear_att_page_block_num
        big_page_buffer_ids = []
        for req in reqs:
            # 保存时尚未更新 req.cur_kv_len；它是本轮 chunk 起点，cur_input_len 是终点。
            cur_input_len = req.get_chuncked_input_token_len()
            first_page_end = (req.cur_kv_len // big_page_token_num + 1) * big_page_token_num
            state_buffer_id = -1
            last_page_end = min(cur_input_len, req.hybrid_cache_len)
            # 完整图片可能跨过多个大页结束点，例如页长 256、chunk [128, 768) 覆盖 256/512/768。
            # 这些页的 KV 都有效，仍需为 radix 插入和 CPU offload 分配对应槽位。
            for page_end in range(first_page_end, last_page_end + 1, big_page_token_num):
                slots = self.att_state_manager.bounded_att_big_page_allocator.alloc(1)
                assert slots is not None
                big_page_id = slots[0]
                assert page_end not in req.hybrid_len_to_big_page_id
                req.hybrid_len_to_big_page_id[page_end] = big_page_id
                # 当前运行态只对应 chunk 终点；图片内部页尾不保存 state，匹配时也不能在此恢复。
                if page_end == cur_input_len:
                    state_buffer_id = big_page_id
            big_page_buffer_ids.append(state_buffer_id)

        assert len(b_req_idx) == len(big_page_buffer_ids)
        if any(buffer_id != -1 for buffer_id in big_page_buffer_ids):
            selected = [(req, slot) for req, slot in zip(reqs, big_page_buffer_ids) if slot != -1]
            self.att_state_manager.save_bounded_att_runtime_to_pages(
                req_indices=[req.req_idx for req, _ in selected],
                state_token_lens=[req.get_chuncked_input_token_len() for req, _ in selected],
                page_kind="big",
                page_slot_ids=[slot for _, slot in selected],
            )

        assert not self.args.disable_chunked_prefill, "chunked prefill must be enabled for hybrid attention models"

        # Request-state snapshot at the final small-page boundary.
        for req in reqs:
            # 判断本次prefill 完以后 kv 的长度是否到达 hybrid checkpoint 的存储边界。
            if req.get_chuncked_input_token_len() == req.hybrid_cache_len:
                assert req.tail_small_page_buffer_id is None
                if req.hybrid_cache_len % big_page_token_num != 0:
                    self.radix_cache.free_one_small_page_buffer()
                    allocator = self.att_state_manager.bounded_att_small_page_allocator
                    slots = allocator.alloc(1) if allocator is not None else None
                    req.tail_small_page_buffer_id = slots[0] if slots else None
                    if req.tail_small_page_buffer_id is not None:
                        dst_buffer_idx = req.tail_small_page_buffer_id
                        self.att_state_manager.save_bounded_att_runtime_to_pages(
                            req_indices=[req.req_idx],
                            state_token_lens=[req.hybrid_cache_len],
                            page_kind="small",
                            page_slot_ids=[dst_buffer_idx],
                        )
        return


g_infer_context = InferenceContext()


class InferSamplingParams:
    def __init__(
        self,
        shm_req: Req,
        vocab_size: int,
    ) -> None:
        self.shm_param = shm_req.sample_params
        self.disable_prompt_cache = self.shm_param.disable_prompt_cache
        if self.shm_param.top_k == -1:
            self.shm_param.top_k = vocab_size

        # if provided, invalid_token_ids are masked to -inf during sampling (see generic_post_process.sample)
        self.invalid_token_ids = self.shm_param.invalid_token_ids.to_list()

        if len(self.invalid_token_ids) > 0:
            if not all(e < vocab_size for e in self.invalid_token_ids):
                logger.error("invalid_token_ids contain tokenid >= vobsize, we remove these token ids")
                self.invalid_token_ids = [e for e in self.invalid_token_ids if e < vocab_size]

        # pd decode node information
        if self.shm_param.pd_kv_trans_params.data_len > 0:
            self.pd_decode_node: PDDecodeNodeInfo = pickle.loads(self.shm_param.pd_kv_trans_params.get())
        else:
            self.pd_decode_node: PDDecodeNodeInfo = None

        # only pd mode used.
        self.pd_master_node_id: int = self.shm_param.pd_master_node_id.get()
        return


class InferReq:
    prefill_chunk_end: Optional[int] = None
    pd_resume_processed_tokens: Optional[int] = None

    class _CpuCacheTaskStatus(enum.Enum):
        NOT_STARTED = 0
        RUNNING = 1
        FINISHED = 2

        def is_not_started(self):
            return self == self.NOT_STARTED

        def is_running(self):
            return self == self.RUNNING

        def is_finished(self):
            return self == self.FINISHED

    def __init__(
        self,
        req_id: int,
        req_idx: int,
        shm_index: int,
        dp_rank_in_node: int,
        multimodal_params: MultimodalParams,
        vocab_size: int = -1,
        init_prefix_cache: bool = True,
    ):
        self.args = get_env_start_args()
        self.req_manager = g_infer_context.req_manager
        self.req_id = req_id
        self.req_idx = req_idx
        self.shm_index = shm_index
        # 请求归属的节点内 DP 组编号，用于区分本组生成请求与跨 DP 缓存共享的临时请求。
        # 其他 DP 组的临时请求只参与 KV cache 复用，无需初始化输出约束状态机。
        self.dp_rank_in_node = dp_rank_in_node
        self.multimodal_params = multimodal_params
        self.vocab_size = vocab_size
        # cur_kv_len is the logical length already written; hold_kv_len is the
        # page-aligned physical capacity owned by this request.
        self.hold_kv_len = 0

        # 请求需要被暂停
        self.wait_pause = False
        # 请求已经被暂停
        self.paused = False

        self.infer_aborted = False
        self.filter_mark = False
        self.need_out_token_id_statistics = True
        self.out_token_id_count: Dict[int, int] = None

        # diverse mode 下，用于标记请求组之间的依赖关系
        self.slave_reqs: List[InferReq] = []
        self.related_master_req: InferReq = None

        # pd 分离模式使用的变量, 普通模式下这些变量没有具体用途
        self.pd_trans_kv_start_index: int = 0
        self.pd_task_num: int = 0
        self.pd_task_success_num: int = 0
        self.pd_task_failed_num: int = 0
        self.pd_trans_device_id: int = -1
        self.pd_pending_post_handle_count: int = 0
        self.prefill_chunk_end: Optional[int] = None
        self.pd_resume_processed_tokens: Optional[int] = None

        # hybrid checkpoint 槽位：prefill 到达边界后保存运行态，供请求释放时插入 radix cache。
        # 方便被后续的请求使用，因为这种资源是有限的，也可能不存在的情况，申请不到时, 为None，则这种小块对应长度的 kv 无法
        # 在后续被插入到radix cache中. 这个id 是对应radix cache中的small page的buffer.
        # 对应请求最尾巴上那一个块，对应的 small page buffer id
        self.tail_small_page_buffer_id: Optional[int] = None
        # 本请求预计可缓存的 checkpoint 尾部位置。
        self.hybrid_cache_len: Optional[int] = None
        # 存储对应长度位置的大页buffer_id
        self.hybrid_len_to_big_page_id: Optional[SortedDict] = None

        # 在开启 enable_cpu_cache 的情况下，请求命中 CPU cache 时把 KV 拉回 GPU，
        # 请求结束后再把 KV 卸载回 CPU cache。两个标志分别标记 load 和 offload 任务状态。
        self.cpu_cache_load_task_status: "InferReq._CpuCacheTaskStatus" = InferReq._CpuCacheTaskStatus.NOT_STARTED
        # CPU load 完成后的一次性续接；未发起拷贝时也会调用，执行前先清空绑定。
        self.cpu_cache_load_finished_callback: Optional[Callable[["InferReq"], None]] = None
        self.cpu_cache_offload_task_status: "InferReq._CpuCacheTaskStatus" = InferReq._CpuCacheTaskStatus.NOT_STARTED
        # 元组记录请求完成后的缓存放置路径，其内容和顺序由缓存放置控制器保证合法。
        # 初始值为 GPU，可直接兼容 pause 等尚未经过控制器分配的提前释放路径。
        # 自适应策略在分界点建立前使用兼容放置，之后选择 GPU 或低层缓存路径；
        # Disk 需要 CPU 中转，因此表示为 (CPU, Disk)。
        # 兼容策略可以同时包含 GPU、CPU 和 Disk 多层。
        self.cache_tiers: Tuple[CacheTier, ...] = (CacheTier.GPU,)

        # mtp_step 用来记录一个请求 draft模型每步需要生成的token数量
        # 正常模式下，这个值为0，在 mtp 模式下，这个值为 draft 模型每步需要生成的token数量
        self.mtp_step: int = get_env_start_args().mtp_step

        if g_infer_context.is_hybrid_att_model:
            self.get_chuncked_input_token_len = self.get_chuncked_input_token_len_for_hybrid_att
            self.get_chuncked_input_token_ids = self.get_chuncked_input_token_ids_for_hybrid_att

        self.shm_req = None
        self.shared_kv_node = None
        self.token_index = None
        self._cached_hybrid_block_hashs: Optional[List[int]] = None
        self._cached_hybrid_block_hashs_size: int = -1
        try:
            self._init_all_state()
            self.token_index = create_req_token_index(self, index_stream=torch.cuda.current_stream())

            self.generator = None
            if self.sampling_param.shm_param.seed != -1:
                self.generator = torch.Generator(device="cuda")
                self.generator.manual_seed(self.sampling_param.shm_param.seed)

            self.skip_radix_cache: bool = not init_prefix_cache
            if init_prefix_cache:
                if g_infer_context.is_hybrid_att_model:
                    self._hybrid_match_radix_cache()
                else:
                    self._match_radix_cache()
            else:
                self._init_without_prefix_cache()
        except BaseException:
            if self.token_index is not None:
                try:
                    free_token_index: List = []
                    g_infer_context._free_req_mem_without_radix_insert(free_token_index=free_token_index, req=self)
                    non_empty = [t for t in free_token_index if t.numel() > 0]
                    if non_empty:
                        g_infer_context.att_state_manager.full_att_allocator.free(torch.cat(non_empty))
                except Exception as cleanup_exc:
                    logger.warning("Cleanup failed in InferReq.__init__ for req_id=%s: %r", req_id, cleanup_exc)
            if self.shm_req is not None:
                try:
                    g_infer_context.shm_req_manager.put_back_req_obj(self.shm_req)
                except Exception as cleanup_exc:
                    logger.warning("SHM put_back failed in InferReq.__init__ for req_id=%s: %r", req_id, cleanup_exc)
                self.shm_req = None
            raise
        self._prefill_started: bool = False
        self._coalesce_start_time: Optional[float] = None
        self._radix_match_epoch: int = getattr(g_infer_context, "radix_cache_insert_epoch", 0)
        self._cross_dp_rematch_epoch: int = 0
        self._progressive_publish_blocked: bool = False
        return

    def _init_all_state(self):
        self.shm_req = g_infer_context.shm_req_manager.get_req_obj_by_index(self.shm_index)
        self.shm_req.link_prompt_ids_shm_array()
        self.shm_req.link_logprobs_shm_array()
        self.sampling_param: InferSamplingParams = InferSamplingParams(self.shm_req, self.vocab_size)
        self.output_constraint: Optional[ConstraintState] = None
        self._output_constraint_future = None
        self._grammar_sync_pending = False
        state_factory = g_infer_context.output_constraint_state_factory
        # 只为归属当前 DP 组的生成请求创建约束状态；跨 DP 缓存共享的临时请求保持 None。
        if state_factory is not None and self.dp_rank_in_node == g_infer_context.backend.dp_rank_in_node:
            self.output_constraint, self._output_constraint_future = state_factory.submit_create_state(
                self.shm_req, self.sampling_param
            )
            dp_world_size = int(getattr(g_infer_context.backend, "dp_world_size", 1) or 1)
            if (
                dp_world_size > 1
                and getattr(state_factory, "_async_init_enabled", False)
                and self.sampling_param.shm_param.constraint_out_params.has_grammar_constraint()
            ):
                # Require lockstep readiness agreement across all TP/CP ranks in this DP replica
                # even when one rank hits the local digest LRU cache while a peer deserializes async.
                self._grammar_sync_pending = True

        # 更新 pd 分离模式下， prefill 节点需要开始传输的起始位置
        if self.sampling_param.pd_decode_node is not None:
            self.pd_trans_kv_start_index = self.sampling_param.pd_decode_node.ready_kv_len

        self.token_lookback_taken = False
        self.cur_kv_len = 0
        self.cur_output_len = 0
        self.prompt_selected_logprobs = PromptSelectedLogprobsExt(self)
        self.final_token_metadata = FinalTokenMetadataExt(self)

        g_infer_context.req_manager.req_sampling_params_manager.init_req_sampling_params(self)

        # 仅载入调用方显式指定的 token ID 序列；字符串由 detokenization / HTTP 匹配。
        self.stop_sequences = self.sampling_param.shm_param.stop_sequences.to_token_ids_list()
        self.multimodal_params = self.multimodal_params.to_dict()
        self.mm_input_spans = (
            get_mm_input_spans(self.shm_req.shm_prompt_ids.arr[: self.shm_req.input_len], self.multimodal_params)
            if self.args.disable_chunked_mm_input
            else []
        )
        self.shared_kv_node: Union[TreeNode, HybridAttPagedTreeNode] = None

        self.finish_status = FinishStatus()

        # 申请 hybrid attention 模型使用的缓存资源
        if g_infer_context.is_hybrid_att_model:
            block_num = self.shm_req.hybrid_token_hash_list.size
            hash_page_size = self.args.linear_att_hash_page_size
            raw_hybrid_cache_len = block_num * hash_page_size
            yoco_tail_window = get_yoco_decoder_tail_window()
            if yoco_tail_window > 0:
                # Clamp hybrid_cache_len so local checkpointing, radix matching, and Host L2 restore
                # all stop >= yoco_tail_window tokens before prompt end (preserving full decoder SWA).
                max_cache_len = max(0, self.shm_req.input_len - yoco_tail_window)
                max_cache_len = (max_cache_len // hash_page_size) * hash_page_size
                self.hybrid_cache_len = min(raw_hybrid_cache_len, max_cache_len)
            else:
                self.hybrid_cache_len = raw_hybrid_cache_len
            self.hybrid_len_to_big_page_id = SortedDict()

        return

    def is_output_constraint_ready(self) -> bool:
        """Non-blocking poll for async XGrammar deserialization; attaches ConstraintState once done."""
        fut = getattr(self, "_output_constraint_future", None)
        if fut is None:
            return True
        if not fut.done():
            return False
        self._output_constraint_future = None
        try:
            self.output_constraint = fut.result()
        except Exception as exc:
            logger.exception("Failed to initialize output grammar asynchronously")
            self.output_constraint = ConstraintState(matcher=None, in_reasoning=False, error=str(exc))
        return True

    def _init_without_prefix_cache(self, record_prompt_cache_len: bool = True):
        """Initialize request KV/state invariants for full-prefix receive without radix matching."""
        self.cur_kv_len = 0
        self.hold_kv_len = 0
        self.shared_kv_node = None
        is_local_dp_owner = (
            getattr(g_infer_context, "backend", None) is None
            or self.dp_rank_in_node == getattr(g_infer_context.backend, "dp_rank_in_node", self.dp_rank_in_node)
        )
        if is_local_dp_owner:
            if record_prompt_cache_len:
                self.shm_req.prompt_cache_len = 0
            self.shm_req.shm_cur_kv_len = 0
        if g_infer_context.is_hybrid_att_model:
            g_infer_context.att_state_manager.reset_bounded_att_state([self.req_idx])
        return

    def _match_radix_cache(self, record_prompt_cache_len: bool = True):
        assert (
            g_infer_context.is_hybrid_att_model is False
        ), "current _match_radix_cache does not support hybrid attention models, to do..."
        enable_prompt_cache = (not self.sampling_param.disable_prompt_cache) and g_infer_context.radix_cache is not None
        is_local_dp_owner = (
            getattr(g_infer_context, "backend", None) is None
            or self.dp_rank_in_node == getattr(g_infer_context.backend, "dp_rank_in_node", self.dp_rank_in_node)
        )
        if enable_prompt_cache and self.get_cur_total_len() > 1 and self.cur_kv_len == 0:
            input_token_ids = self.shm_req.shm_prompt_ids.arr[0 : self.get_cur_total_len()]
            key = torch.tensor(input_token_ids, dtype=torch.int64, device="cpu")
            key = key[0 : len(key) - 1]  # 最后一个不需要，因为需要一个额外的token，让其在prefill的时候输出下一个token的值
            share_node, kv_len, value_tensor = g_infer_context.radix_cache.match_prefix(
                key, update_refs=True, mm_input_spans=self.mm_input_spans
            )
            if share_node is not None:
                self.shared_kv_node = share_node
                ready_cache_len = share_node.node_prefix_total_len
                self.token_index.reset()
                self.token_index.append_token_indexes(value_tensor[:ready_cache_len])
                self.cur_kv_len = int(ready_cache_len)  # 序列化问题, 该对象可能为numpy.int64，用 int(*)转换
                self.hold_kv_len = self.cur_kv_len
                assert self.hold_kv_len % self.args.page_size == 0
                if is_local_dp_owner and record_prompt_cache_len:
                    self.shm_req.prompt_cache_len = self.cur_kv_len  # 记录 prompt cache 的命中长度

        if is_local_dp_owner:
            self.shm_req.shm_cur_kv_len = self.cur_kv_len
        return

    def _restore_attention_page(self, node, page_kind):
        resources = g_infer_context.att_state_manager
        slot = node.big_page_buffer_idx if page_kind == "big" else node.small_page_buffer_idx
        resources.restore_bounded_att_runtime_from_pages(
            req_indices=[self.req_idx],
            state_token_lens=[node.node_prefix_total_len],
            page_kind=page_kind,
            page_slot_ids=[slot],
        )

    def get_hybrid_block_hashs(self) -> List[int]:
        """Return immutable hybrid block hashes cached on this InferReq (O(1) on repeat calls)."""
        hash_list = self.shm_req.hybrid_token_hash_list
        cur_size = int(getattr(hash_list, "size", -1))
        cached = getattr(self, "_cached_hybrid_block_hashs", None)
        if cached is not None and (cur_size < 0 or getattr(self, "_cached_hybrid_block_hashs_size", -1) == cur_size):
            return cached
        hashes = hash_list.get_all()
        self._cached_hybrid_block_hashs = hashes
        self._cached_hybrid_block_hashs_size = cur_size if cur_size >= 0 else len(hashes)
        return hashes

    def _hybrid_match_radix_cache(self, record_prompt_cache_len: bool = True):
        assert (
            g_infer_context.is_hybrid_att_model is True
        ), "current _hybrid_match_radix_cache only supports hybrid attention models, to do..."
        enable_prompt_cache = (not self.sampling_param.disable_prompt_cache) and g_infer_context.radix_cache is not None
        block_hashs = self.get_hybrid_block_hashs()
        hash_page_size = self.args.linear_att_hash_page_size
        yoco_tail_window = get_yoco_decoder_tail_window()
        total_len = self.get_cur_total_len()
        max_match_cap = max(0, total_len - yoco_tail_window) if yoco_tail_window > 0 else (total_len - 1)
        match_tokens = min(len(block_hashs) * hash_page_size, max_match_cap)
        match_tokens = max(0, match_tokens)
        match_tokens = (match_tokens // hash_page_size) * hash_page_size
        match_block_num = match_tokens // hash_page_size
        assert len(block_hashs) == self.shm_req.hybrid_token_hash_list.size
        block_hashs = block_hashs[:match_block_num]
        big_page_token_num = hash_page_size * self.args.linear_att_page_block_num
        big_page_is_disable = big_page_token_num > self.args.max_req_total_len
        is_local_dp_owner = (
            getattr(g_infer_context, "backend", None) is None
            or self.dp_rank_in_node == getattr(g_infer_context.backend, "dp_rank_in_node", self.dp_rank_in_node)
        )
        if enable_prompt_cache and match_tokens > 1 and len(block_hashs) > 0 and self.cur_kv_len == 0:
            input_token_ids = self.shm_req.shm_prompt_ids.arr[0 : self.get_cur_total_len()]
            key = torch.as_tensor(input_token_ids[0:match_tokens], dtype=torch.int64, device="cpu")
            assert len(key) == len(block_hashs) * hash_page_size
            share_node, kv_len, value_tensor = g_infer_context.radix_cache.match_prefix(
                key, block_hashs=block_hashs, update_refs=True, mm_input_spans=self.mm_input_spans
            )
            if share_node is not None:
                pending_share_node = share_node
                pending_tail_mems = None
                try:
                    assert self.tail_small_page_buffer_id is None
                    if share_node.is_big_page_node():
                        # 大页匹配
                        ready_cache_len = share_node.node_prefix_total_len
                        self.token_index.reset()
                        self.token_index.append_token_indexes(value_tensor[:ready_cache_len])
                        assert self.tail_small_page_buffer_id is None
                        # 恢复 hybrid checkpoint
                        self._restore_attention_page(share_node, "big")
                        self.shared_kv_node = share_node
                        pending_share_node = None
                        self.cur_kv_len = int(ready_cache_len)  # 序列化问题, 该对象可能为numpy.int64，用 int(*)转换
                        self.hold_kv_len = self.cur_kv_len
                        if is_local_dp_owner and record_prompt_cache_len:
                            self.shm_req.prompt_cache_len = self.cur_kv_len  # 记录 prompt cache 的命中长度
                    else:
                        # 小页匹配
                        if big_page_is_disable:
                            # 如果 大页本质是被禁用的，可以直接使用小页的匹配结果
                            ready_cache_len = share_node.node_prefix_total_len
                            self.token_index.reset()
                            self.token_index.append_token_indexes(value_tensor[:ready_cache_len])
                            assert self.tail_small_page_buffer_id is None
                            # 恢复 hybrid checkpoint
                            self._restore_attention_page(share_node, "small")
                            self.shared_kv_node = share_node
                            pending_share_node = None
                            self.cur_kv_len = int(ready_cache_len)  # 序列化问题, 该对象可能为numpy.int64，用 int(*)转换
                            self.hold_kv_len = self.cur_kv_len
                            if is_local_dp_owner and record_prompt_cache_len:
                                self.shm_req.prompt_cache_len = self.cur_kv_len  # 记录 prompt cache 的命中长度
                        else:
                            # 如果 大页本质是被启用的，则需要使用小页的匹配结果, 将小页的kv 复制到的新申请的kv位置，同时释放
                            # 对应的小页对应的节点，递归找到对应最近的大叶节点进行返回,然后赋值到req.shared_node 对象上
                            shared_kv_len = share_node.node_prefix_total_len
                            cur_big_page_tokens = (shared_kv_len // big_page_token_num) * big_page_token_num
                            need_tokens = shared_kv_len - cur_big_page_tokens
                            radix_cache = g_infer_context.radix_cache
                            if g_infer_context.get_can_alloc_token_num() > need_tokens:
                                # 有充足的token 容量时
                                assert need_tokens % self.args.page_size == 0
                                radix_cache.free_radix_cache_to_get_enough_token(need_token_num=need_tokens)
                                tail_mems = g_infer_context.att_state_manager.full_att_allocator.alloc(need_tokens)
                                if tail_mems is None:
                                    raise RuntimeError(
                                        f"full_att_allocator exhausted during small-page tail copy (need={need_tokens})"
                                    )
                                pending_tail_mems = tail_mems
                                self.token_index.reset()
                                self.token_index.append_token_indexes(value_tensor[0:cur_big_page_tokens])
                                self.token_index.append_token_indexes(tail_mems)

                                # 将 对应的 value_tensors 中的 kv 数据 拷贝到 tail_mems 中对应的数据去
                                g_infer_context.att_state_manager.copy_full_att_tokens(
                                    value_tensor[cur_big_page_tokens:shared_kv_len].to(device="cuda", non_blocking=True),
                                    tail_mems.to(device="cuda", non_blocking=True),
                                )
                                # 尾部 KV 换到新 mem 后，同步拷贝已捕获的 top-k prompt logprobs。
                                self.prompt_selected_logprobs.copy_capture_slots_if_needed(
                                    source_indexes=value_tensor[cur_big_page_tokens:shared_kv_len],
                                    destination_indexes=tail_mems,
                                )

                                self._restore_attention_page(share_node, "small")

                                big_page_shared_node = radix_cache.deref_to_first_big_page_node(node=share_node)
                                pending_share_node = None
                                self.shared_kv_node = big_page_shared_node
                                self.cur_kv_len = int(shared_kv_len)  # 序列化问题, 该对象可能为numpy.int64，用 int(*)转换
                                self.hold_kv_len = self.cur_kv_len
                                pending_tail_mems = None
                                if is_local_dp_owner and record_prompt_cache_len:
                                    self.shm_req.prompt_cache_len = self.cur_kv_len  # 记录 prompt cache 的命中长度
                            else:
                                # 没有充足的token 容量时， 直接找到最接近的大页，进行大页恢复
                                share_node = radix_cache.deref_to_first_big_page_node(
                                    node=share_node, mm_input_spans=self.mm_input_spans
                                )
                                pending_share_node = share_node
                                if share_node is not None:
                                    assert share_node.is_big_page_node()
                                    # 大页匹配
                                    ready_cache_len = share_node.node_prefix_total_len
                                    self.token_index.reset()
                                    self.token_index.append_token_indexes(value_tensor[0:ready_cache_len])
                                    assert self.tail_small_page_buffer_id is None
                                    # 恢复 hybrid checkpoint
                                    self._restore_attention_page(share_node, "big")
                                    self.shared_kv_node = share_node
                                    pending_share_node = None
                                    self.cur_kv_len = int(ready_cache_len)  # 序列化问题, 该对象可能为numpy.int64，用 int(*)转换
                                    self.hold_kv_len = self.cur_kv_len
                                    if is_local_dp_owner and record_prompt_cache_len:
                                        self.shm_req.prompt_cache_len = self.cur_kv_len  # 记录 prompt cache 的命中长度
                except BaseException:
                    if pending_tail_mems is not None:
                        g_infer_context.att_state_manager.full_att_allocator.free(pending_tail_mems)
                    if pending_share_node is not None:
                        g_infer_context.radix_cache.dec_node_ref_counter(pending_share_node)
                    self.token_index.reset()
                    self.cur_kv_len = 0
                    self.hold_kv_len = 0
                    raise

        if is_local_dp_owner:
            self.shm_req.shm_cur_kv_len = self.cur_kv_len

        # hybrid radix cache 使用自己的 hash page；启动检查保证它是模型
        # page_size 的整数倍，因此命中前缀和尾部重建后的持有长度均可直接
        # 作为请求分页预留边界。
        self.hold_kv_len = self.cur_kv_len
        assert self.hold_kv_len % self.args.page_size == 0

        if self.cur_kv_len == 0:
            # 说明没有任何命中
            g_infer_context.att_state_manager.reset_bounded_att_state([self.req_idx])
        return

    def is_master_req(self):
        """
        diverse 模式下，判断当前请求是否为独立主请求，其进行prefill后，将
        kv 通过 radix cache 共享给其他 slave 请求， 共享后 slave 请求也
        会升级为 master 请求，具有独立推理，暂停的特性。
        """
        return self.related_master_req is None

    def is_slave_req(self):
        return self.related_master_req is not None

    def clear_master_slave_state(self):
        if self.is_slave_req():
            self.remove_master_req()
        elif self.is_master_req():
            # 数组需要 copy 后遍历。
            for slave_req in self.slave_reqs.copy():
                slave_req.remove_master_req()

    def remove_master_req(self):
        """
        一个处于 slave 状态的请求，解除与 master 请求的依赖关系后，自己会升级为
        master_req 的状态，具有独立推理，暂停的特性。
        """
        master_req = self.related_master_req
        if master_req is not None:
            master_req.slave_reqs.remove(self)
            self.related_master_req = None
        else:
            logger.warning(f"try to remove master req, but related_master_req is None, req id {self.req_id}")

    def get_radix_cache_shared_len(self):
        return 0 if self.shared_kv_node is None else self.shared_kv_node.node_prefix_total_len

    def get_output_len(self):
        return self.cur_output_len

    def get_cur_total_len(self):
        return self.shm_req.input_len + self.cur_output_len

    def get_input_token_ids(self):
        return self.shm_req.shm_prompt_ids.arr[0 : self.get_cur_total_len()]

    def take_token_lookback(self) -> Sequence[tuple[int, int, int]]:
        """Consume the cached prefix tail when preparing the first forward for this KV binding."""
        depth = g_infer_context.token_lookback_depth
        if not depth or self.token_lookback_taken:
            return ()
        # The first forward will record its own tokens even when the cached prefix is empty.
        self.token_lookback_taken = True
        if not self.cur_kv_len:
            return ()
        start = max(0, self.cur_kv_len - depth)
        token_ids = self.get_input_token_ids()[start : self.cur_kv_len].tolist()
        return [(self.req_idx, position, token_id) for position, token_id in enumerate(token_ids, start)]

    def get_prefill_input_start(self, end):
        """Replay a cached encoder window when this extend cannot fill the decoder tail."""
        backend = getattr(g_infer_context, "backend", None)
        model = getattr(backend, "model", None)
        window = getattr(model, "prefill_replay_window", 0)
        start = self.cur_kv_len
        if window and end - start < window:
            start = clamp_mm_cache_len(max(0, start - window), self.mm_input_spans)
        return start

    def _adjust_yoco_chunk_end(self, chunked_start: int, end: int, total_end: int) -> int:
        """Keep YoCo non-final chunks at least yoco_decoder_tail_window tokens before prompt end.

        This avoids leaving a final chunk shorter than the 128-token decoder SWA window, so both
        encoder SWA and decoder SWA stay exact without replaying cached tokens through encoder layers.
        """
        yoco_tail_window = get_yoco_decoder_tail_window()
        if yoco_tail_window > 0 and end < total_end and (total_end - end) < yoco_tail_window:
            clamped = total_end - yoco_tail_window
            if clamped > chunked_start:
                clamped = adjust_mm_chunk_end(chunked_start, clamped, self.mm_input_spans)
                if chunked_start < clamped < end:
                    return clamped
        return end

    def get_chuncked_input_token_ids(self):
        return self.shm_req.shm_prompt_ids.arr[: self.get_chuncked_input_token_len()]

    def get_chuncked_input_token_ids_for_hybrid_att(self):
        return self.shm_req.shm_prompt_ids.arr[: self.get_chuncked_input_token_len_for_hybrid_att()]

    def get_chuncked_input_token_len(self, chunk_size: Optional[int] = None):
        chunked_start = self.cur_kv_len
        total_end = self.get_cur_total_len()
        if self.prefill_chunk_end is not None:
            return self._adjust_yoco_chunk_end(chunked_start, self.prefill_chunk_end, total_end)
        chunk_size = self.args.chunked_prefill_size if chunk_size is None else chunk_size
        chunked_end = min(total_end, chunked_start + chunk_size)
        end = adjust_mm_chunk_end(chunked_start, chunked_end, self.mm_input_spans)
        return self._adjust_yoco_chunk_end(chunked_start, end, total_end)

    def get_chuncked_input_token_len_for_hybrid_att(self, chunk_size: Optional[int] = None):
        chunked_start = self.cur_kv_len
        total_end = self.get_cur_total_len()
        if self.prefill_chunk_end is not None:
            return self._adjust_yoco_chunk_end(chunked_start, self.prefill_chunk_end, total_end)
        chunk_size = self.args.chunked_prefill_size if chunk_size is None else chunk_size
        big_page_token_num = self.args.linear_att_hash_page_size * self.args.linear_att_page_block_num
        chunked_end = chunked_start + chunk_size
        big_page_end = ((chunked_start // big_page_token_num) + 1) * big_page_token_num
        yoco_tail_window = get_yoco_decoder_tail_window()
        tail_cutoff = total_end - yoco_tail_window if yoco_tail_window > 0 else total_end
        if yoco_tail_window > 0 and big_page_end > tail_cutoff:
            # Never split inside the final decoder SWA tail for a big-page boundary beyond hybrid_cache_len.
            end = min(total_end, chunked_end)
        else:
            end = min(total_end, chunked_end, big_page_end)
        if (
            self.hybrid_cache_len is not None
            and chunked_start < self.hybrid_cache_len < end
            and not (yoco_tail_window > 0 and self.hybrid_cache_len > tail_cutoff)
            and not any(start < self.hybrid_cache_len < stop for start, stop in self.mm_input_spans)
        ):
            end = self.hybrid_cache_len
        end = adjust_mm_chunk_end(chunked_start, end, self.mm_input_spans)
        return self._adjust_yoco_chunk_end(chunked_start, end, total_end)

    def set_next_gen_token_id(self, next_token_id: int, logprob: float, output_len: int, rank: int = -1):
        index = self.shm_req.input_len + output_len
        self.shm_req.shm_prompt_ids.arr[index - 1] = next_token_id
        # structured dtype 整行赋值比分字段 arr["logprob"][i] / arr["rank"][i] 更快
        # （少两次 field view 查找；bench 约 196ns vs 327ns/次）
        self.shm_req.shm_logprobs.arr[index - 1] = (logprob, rank)
        return

    def update_mtp_accepted_token_num(self, accept_token_num: int):
        # 用于统计 mtp 的接受率
        self.shm_req.mtp_accepted_token_num += accept_token_num

    def update_mtp_verify_token_num(self, verify_token_num: int):
        self.shm_req.mtp_verify_token_num += verify_token_num

    def update_mtp_verify_step_num(self, verify_step_num: int):
        self.shm_req.mtp_verify_step_num += verify_step_num

    def get_last_gen_token(self):
        return self.shm_req.shm_prompt_ids.arr[self.shm_req.input_len + self.cur_output_len - 1]

    def mark_shm_aborted_finished(self):
        """仅写 shm：abort 释放前保证 finish token / finish_status 可用。

        以本地 ``finish_status`` 为准：已正常结束则不覆盖；否则委托
        ``Req.mark_simulated_finished``（在已有输出末尾追加 EOS）。不回写本地
        ``cur_output_len`` / ``finish_status``（本 InferReq 即将释放）。
        """
        # 请求本身已由 stop / eos / length / error 等状态结束时，
        # 请求自身的结束原因优先，不能被后续的容量不足标记覆盖。
        if self.finish_status.is_finished():
            return

        # 仅在请求本身尚未结束时，才将 finished_by_pd_decode_capacity
        # 转换为 PD 内部分段状态，补模拟结束 token 并交给 PD Master 续跑。
        if getattr(self, "finished_by_pd_decode_capacity", False):
            finish_status = FinishStatus.FINISHED_PD_DECODE_CAPACITY
        else:
            finish_status = FinishStatus.FINISHED_ABORTED

        self.shm_req.mark_simulated_finished(
            finish_status,
            output_len=self.cur_output_len,
        )
        return

    def update_finish_status(self, eos_ids, output_len: int):
        if self._stop_sequences_matched(output_len=output_len):
            self.finish_status.set_status(FinishStatus.FINISHED_STOP)
        elif (
            output_len > 0
            and self.shm_req.shm_prompt_ids.arr[self.shm_req.input_len + output_len - 1] in eos_ids
            and self.sampling_param.shm_param.ignore_eos is False
        ):
            self.finish_status.set_status(FinishStatus.FINISHED_STOP)
        elif output_len >= self.sampling_param.shm_param.max_new_tokens:
            self.finish_status.set_status(FinishStatus.FINISHED_LENGTH)
        return

    def _stop_sequences_matched(self, output_len: int):
        # 显式 token ID stop 始终生效，包括 reasoning 阶段；stop_str_match_mode 只控制字符串。
        if not self.stop_sequences:
            return False
        for stop_token_ids in self.stop_sequences:
            stop_len = len(stop_token_ids)
            if stop_len > 0:
                if output_len >= stop_len:
                    input_token_ids = self.shm_req.shm_prompt_ids.arr[0 : (self.shm_req.input_len + output_len)]
                    if all(input_token_ids[i] == stop_token_ids[i] for i in range(-1, -(stop_len + 1), -1)):
                        return True
        return False

    def prefill_need_token_num(self, is_chuncked_prefill: bool) -> Tuple[int, int]:
        """返回 (本轮需要计算的 token 数, 需要额外分配的 KV token 容量)。

        第一个值为目标 KV 长度减去已计算的 cur_kv_len，用于限制 batch 的计算量。
        第二个值先将目标 KV 长度按 page_size 向上对齐，再扣除已持有的 hold_kv_len，
        用于检查和分配 KV 空间。已有页的剩余容量足够时，即使仍需计算 token，第二个值也可以为 0。
        """
        if is_chuncked_prefill:
            target_kv_len = self.get_chuncked_input_token_len()
        else:
            target_kv_len = self.get_cur_total_len()
        token_num = target_kv_len - self.get_prefill_input_start(target_kv_len)
        alloc_token_num = self.kv_cache_alloc_need(target_kv_len)
        return token_num, alloc_token_num

    def fit_prefill_chunk(self, token_budget: int, kv_budget: int) -> Optional[Tuple[int, int, int]]:
        end = self.get_chuncked_input_token_len(chunk_size=min(token_budget, self.args.chunked_prefill_size))
        total_end = self.get_cur_total_len()
        yoco_tail_window = get_yoco_decoder_tail_window()
        if (
            yoco_tail_window > 0
            and self.args.chunked_prefill_size >= yoco_tail_window
            and end < total_end
            and (total_end - end) < yoco_tail_window
        ):
            # Refuse to split inside the final decoder SWA tail; wait for a step with enough budget
            # to process the full <= 128-token tail atomically.
            return None
        tokens = end - self.get_prefill_input_start(end)
        if end <= self.cur_kv_len or tokens > token_budget:
            return None
        alloc = self.kv_cache_alloc_need(end)
        return (end, tokens, alloc) if alloc <= kv_budget else None

    def decode_need_token_num(self) -> Tuple[int, int]:
        """返回 (decode 需要的 token 数, 需要额外分配的 KV token 容量)。

        第一个值沿用分页分配前的需求估算：普通 decode 为 1，MTP 为 2 * (mtp_step + 1)，
        其中 MTP 的两倍系数包含原有的预留窗口，并非本轮实际接受的输出 token 数。
        第二个值将 cur_kv_len 加上上述需求后按 page_size 向上对齐，再扣除已持有的 hold_kv_len，
        用于检查和分配 KV 空间。已有页的剩余容量足够时，第二个值为 0，仍可继续 decode。
        """
        decode_token_num = 1 if self.mtp_step == 0 else 2 * (1 + self.mtp_step)
        alloc_token_num = self.kv_cache_alloc_need(self.cur_kv_len + decode_token_num)
        return decode_token_num, alloc_token_num

    def kv_cache_alloc_need(self, target_kv_len: int) -> int:
        page_size = self.args.page_size
        target_hold_len = (target_kv_len + page_size - 1) // page_size * page_size
        alloc_token_num = max(target_hold_len - self.hold_kv_len, 0)
        assert alloc_token_num % page_size == 0
        return alloc_token_num

    def alloc_kv_mem(self, alloc_token_num: int) -> Optional[torch.Tensor]:
        """按完整页追加 KV 容量，更新请求索引和持有长度；零申请返回 None。"""
        if alloc_token_num == 0:
            return None

        assert alloc_token_num > 0 and alloc_token_num % self.args.page_size == 0
        if g_infer_context.radix_cache is not None:
            g_infer_context.radix_cache.free_radix_cache_to_get_enough_token(alloc_token_num)

        mem_indexes = g_infer_context.att_state_manager.full_att_allocator.alloc(alloc_token_num)
        if mem_indexes is None:
            raise RuntimeError(f"full_att_allocator exhausted in alloc_kv_mem (need={alloc_token_num})")
        prev_len = self.token_index.token_index_len
        prev_sub = self.token_index.gpu_index_submitted_len
        try:
            self.token_index.append_token_indexes(mem_indexes)
        except BaseException:
            self.token_index.token_index_len = prev_len
            self.token_index.gpu_index_submitted_len = prev_sub
            g_infer_context.att_state_manager.full_att_allocator.free(mem_indexes)
            raise
        self.hold_kv_len += alloc_token_num
        return mem_indexes


class InferReqUpdatePack:
    """
    用于延迟InferReq的请求更新,主要是为了方便更高效的overlap机制实现。解耦
    原有post_handle 中，部分不需要确认输出，部分需要确认输出的部分，通过该
    类绑定相关处理参数，实现解耦和延迟处理。
    """

    def __init__(self, req_obj: InferReq, output_len: int):
        self.req_obj = req_obj
        self.output_len = output_len

    def handle(
        self,
        next_token_id: int,
        next_token_logprob: float,
        next_token_rank: int,
        eos_ids: List[int],
        is_master_in_dp: bool,
        extra_post_req_handle_func: Optional[Callable[[InferReq, int, float], None]] = None,
        pd_prefill_chunked_handle_func: Optional[Callable[[InferReq, int, float, int], None]] = None,
        output_top_logprobs=None,
    ):
        # pd_prefill_chunked_handle_func 主要是为了处理 pd prefill 模式下
        # 分块 prefill 后，形成对应的pd 分块传输处理。
        if pd_prefill_chunked_handle_func is not None:
            try:
                pd_prefill_chunked_handle_func(self.req_obj, next_token_id, next_token_logprob, self.output_len)
            finally:
                pending_post = getattr(self.req_obj, "pd_pending_post_handle_count", 0)
                if pending_post > 0:
                    self.req_obj.pd_pending_post_handle_count = pending_post - 1
            if self.req_obj.finish_status.is_error_finished():
                # PD transfer failure already latched FINISHED_ERROR and wrote the terminal EOS slot;
                # skip writing the sampled token so detokenizer never observes an overwritten EOS slot.
                return
        else:
            pending_post = getattr(self.req_obj, "pd_pending_post_handle_count", 0)
            if pending_post > 0:
                self.req_obj.pd_pending_post_handle_count = pending_post - 1

        if self.output_len <= 0:
            return

        req_obj = self.req_obj
        shm_req = req_obj.shm_req
        finish_status = req_obj.finish_status
        req_obj.set_next_gen_token_id(
            next_token_id,
            next_token_logprob,
            self.output_len,
            rank=next_token_rank,
        )

        # 这里提前判定的主要作用是：
        # 在 mtp mode 下，可以存在同一个 req 对象的多次处理，
        # 在这种情况下， 如果前一步接收的mtp token 已经导致了请求
        # 达到了finished 状态，后续的请求就不再进行后续的复杂流程
        # 判断和处理，但是，因为 mtp 多请求还是导致了kv 的使用，所以
        # 还是需要更新对应的 input_tokens 和 cur_kv_len 信息，否则
        # 在 filter req 的时候，容易导致kv 管理的泄露和插入radix cache
        # 的信息不完整等问题。
        if finish_status.is_finished():
            return

        # 更新判断请求的 finished 状态
        req_obj.update_finish_status(eos_ids=eos_ids, output_len=self.output_len)

        constraint = req_obj.output_constraint
        if constraint is not None:
            # Commit local output and PD's first token before the next sampling step.
            # MTP commits only accepted tokens; speculative mask traversal is rolled back.
            constraint.commit(next_token_id)
            if constraint.error is not None:
                finish_status.set_status(FinishStatus.FINISHED_ERROR)
            elif constraint.is_terminated():
                finish_status.set_status(FinishStatus.FINISHED_STOP)

        if extra_post_req_handle_func is not None:
            extra_post_req_handle_func(req_obj, next_token_id, next_token_logprob)

        if is_master_in_dp:
            if output_top_logprobs is not None:
                shm_req.output_topk_logprobs_row(output_index=self.output_len - 1)[:] = output_top_logprobs
            # shm_cur_kv_len shm_cur_output_len 是 router 调度进程需要读的信息
            # finish_token_index finish_status candetoken_out_len 是
            # detokenization 进程需要的信息，注意这些变量的写入顺序避免异步协同问题。
            shm_req.shm_cur_output_len = self.output_len

            if finish_status.is_finished():
                shm_req.finish_token_index = shm_req.input_len + self.output_len - 1
                shm_req.finish_status = req_obj.finish_status

            shm_req.candetoken_out_len = self.output_len
        return
