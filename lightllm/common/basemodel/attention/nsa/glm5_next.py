import dataclasses
import weakref

import torch

from ..base_att import AttControl, BaseAttBackend, BasePrefillAttState, BaseDecodeAttState


class Glm5NextSparseAttBackend(BaseAttBackend):
    def create_att_prefill_state(self, infer_state):
        return Glm5NextSparsePrefillState(backend=self, _infer_state_weak_ref=weakref.ref(infer_state))

    def create_att_decode_state(self, infer_state):
        return Glm5NextSparseDecodeState(backend=self, _infer_state_weak_ref=weakref.ref(infer_state))


@dataclasses.dataclass
class Glm5NextSparsePrefillState(BasePrefillAttState):
    q_kv_seq_len: torch.Tensor = None
    q_req_idx: torch.Tensor = None
    q_kv_start_loc: torch.Tensor = None

    def init_state(self):
        from lightllm.models.glm5_next.triton_kernel.kpool import prefill_nsa_params

        infer_state = self.infer_state
        self.q_kv_seq_len, self.q_req_idx, self.q_kv_start_loc = prefill_nsa_params(
            infer_state.position_ids, infer_state.b_req_idx, infer_state.b1_cu_q_seq_len, infer_state.b1_cu_kv_seq_len
        )

    def prefill_att(self, q, k, v, att_control=AttControl(), alloc_func=torch.empty):
        assert att_control.nsa_prefill and att_control.nsa_prefill_dict is not None
        return self._nsa_prefill_att(q, k, att_control)

    def _nsa_prefill_att(self, q, kv, att_control):
        from sgl_kernel.flash_mla import flash_mla_sparse_fwd

        q_token_num, q_head_num, head_dim = q.shape
        # FlashMLA uses 64-head tiles.
        padded_q_head_num = ((q_head_num + 63) // 64) * 64
        padded_q = q
        if padded_q_head_num != q_head_num:
            padded_q = q.new_zeros((q_token_num, padded_q_head_num, head_dim))
            padded_q[:, :q_head_num] = q
        nsa_prefill_dict = att_control.nsa_prefill_dict
        output, _, _ = flash_mla_sparse_fwd(
            q=padded_q,
            kv=kv,
            indices=nsa_prefill_dict["topk_mem_indices"].unsqueeze(1),
            sm_scale=nsa_prefill_dict["softmax_scale"],
            d_v=nsa_prefill_dict["kv_lora_rank"],
        )
        return output[:, :q_head_num]


def _selected_lengths(lengths, config):
    # Only closed pools participate in selection. The incomplete tail is
    # always included, even when the closed pools already fill index_topk.
    pool = config["index_kpool"]
    return ((lengths // pool * pool).clamp_max(config["index_topk"]) + lengths % pool).int()


def _prefer_projected_kv(rows, visible, batch, heads, config, workspace_elements):
    """Compare projection work with a lower bound on the attention work saved.

    With T queries, V visible keys and latent width L, expanding K and V
    costs (V-T)*2*D*L extra MACs per head. It saves 2*(L-D) per causal
    pair. Even ignoring the prefix, sum(q*(q+1)/2) >= T*(T/batch+1)/2.
    Use host metadata only: there is no device sync in the decision.
    """
    dim = config.get("qk_nope_head_dim")
    if not dim or dim != config.get("v_head_dim") or dim > 256 or dim % 8:
        return False  # The standard FA3 path requires supported Q/K/V widths.
    # Very short sequences underfill the FA3 query tile and cannot amortize
    # the extra per-head K/V writes. Keep the absorbed path through 32 rows
    # per sequence, the measured crossover on Hopper.
    if batch < 1 or rows <= 32 * batch:
        return False
    latent = config["kv_lora_rank"]
    extra = (visible - rows) * 2 * dim * latent
    saved = rows * (rows + batch) * (latent - dim)
    # The front of the workspace holds the unpacked prefix and current KV.
    staged = visible * latent if visible > rows else 0
    required = staged + 2 * visible * heads * dim
    return rows > 0 and saved > extra * batch and required <= workspace_elements


@dataclasses.dataclass
class Glm5NextPackedPrefillState(Glm5NextSparsePrefillState):
    """Attention on a single request-ordered BF16 region, for either KV format."""

    topk_kv_starts: torch.Tensor = None
    sparse_lengths: torch.Tensor = None
    project_dense_kv: bool = False

    def _plan_packed_prefill(self):
        infer = self.infer_state
        model = self.backend.model
        config = model.config
        heads = config["num_attention_heads"] // model.tp_world_size_
        region = self.backend._prefill_workspaces[infer.microbatch_index]["gathered_kv"]
        rows = infer.position_ids.numel()
        if heads > 64 or (infer.max_cache_len and infer.total_token_num > region.size(0)):
            return
        self.topk_kv_starts = self.q_kv_start_loc
        if infer.max_kv_seq_len <= config["index_topk"]:
            self.project_dense_kv = _prefer_projected_kv(
                rows, infer.total_token_num, infer.b_req_idx.numel(), heads, config, region.numel()
            )
        elif heads < 64 or infer.max_cache_len == 0:
            self.sparse_lengths = _selected_lengths(self.q_kv_seq_len, config)

    def projection_buffers(self, tokens, heads, dim):
        """The lifetime of this scratch ends with attention in the same microbatch."""
        infer = self.infer_state
        region = self.backend._prefill_workspaces[infer.microbatch_index]["gathered_kv"]
        offset = tokens if infer.max_cache_len else 0
        buffers = region[offset:].view(-1)[: 2 * tokens * heads * dim]
        return buffers.view(2, tokens, heads, dim).unbind(0)

    def prefill_values(self, packed, current):
        raise NotImplementedError

    def _packed_prefill(self, q, kv, params):
        from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

        infer = self.infer_state
        workspace = self.backend._prefill_workspaces[infer.microbatch_index]
        values = self.prefill_values(kv, params["prefill_cache_kv"])
        if params["topk_indices"] is None:
            return flash_attn_varlen_func(
                q=q[..., :64],
                k=values[..., :64],
                v=values,
                qv=q,
                cu_seqlens_q=infer.b1_cu_q_seq_len,
                cu_seqlens_k=infer.b1_cu_kv_seq_len,
                max_seqlen_q=infer.max_q_seq_len,
                max_seqlen_k=infer.max_kv_seq_len,
                softmax_scale=params["softmax_scale"],
                causal=True,
                only_qv=True,
            )
        if self.sparse_lengths is None:
            # Cached sparse prefill with a full 64-head tile can use FlashMLA directly.
            from sgl_kernel.flash_mla import flash_mla_sparse_fwd

            return flash_mla_sparse_fwd(q, values, params["topk_indices"].unsqueeze(1), params["softmax_scale"], 512)[0]
        pages = values.unsqueeze(1)
        return flash_attn_with_kvcache(
            q=q[..., :64],
            k_cache=pages[..., :64],
            v_cache=pages,
            qv=q,
            page_table=params["topk_indices"],
            cache_seqlens=self.sparse_lengths,
            cu_seqlens_q=workspace["cu_seqlens_q"][: q.shape[0] + 1],
            max_seqlen_q=1,
            softmax_scale=params["softmax_scale"],
            only_qv=True,
            num_splits=1,
        )


@dataclasses.dataclass
class Glm5NextSparseDecodeState(BaseDecodeAttState):
    q_kv_seq_len: torch.Tensor = None
    q_req_idx: torch.Tensor = None
    nsa_cache_seqlens: torch.Tensor = None
    nsa_cu_seqlens_k_new: torch.Tensor = None
    # The 11 sparse GLM layers share these per-forward Decode quantities.
    # They are tensors, so BaseDecodeAttState copies fresh values into a
    # captured CUDA graph before replay.
    indexer_q_pool_seq_len: torch.Tensor = None
    indexer_mqa_logits_metadata: torch.Tensor = None

    def _init_sparse_lengths(self):
        self.q_kv_seq_len = self.infer_state.b_seq_len
        self.q_req_idx = self.infer_state.b_req_idx
        self.nsa_cache_seqlens = _selected_lengths(self.q_kv_seq_len, self.backend.model.config)
        # CPU-only state tests do not load DeepGEMM. Short-circuit before
        # accessing graph/max-KV fields, which lightweight CPU mocks omit.
        if not self.q_kv_seq_len.is_cuda:
            return

        # FP4 and the base state share this entry point; FP4 bypasses this
        # class's init_state() and calls the helper directly.
        from lightllm.common.basemodel.infer_struct import GraphMode

        max_kv_seq_len = getattr(self.infer_state, "max_kv_seq_len", None)
        if max_kv_seq_len is None:
            return
        needs_sparse_indexer = max_kv_seq_len > self.backend.model.config["index_topk"]
        if not needs_sparse_indexer and getattr(self.infer_state, "graph_mode", GraphMode.EAGER) is GraphMode.EAGER:
            return

        import deep_gemm

        self.indexer_q_pool_seq_len = (self.q_kv_seq_len // 4).view(-1, 1)
        self.indexer_mqa_logits_metadata = deep_gemm.get_paged_mqa_logits_metadata(
            self.indexer_q_pool_seq_len, 64, deep_gemm.get_num_sms()
        )

    def init_state(self):
        self._init_sparse_lengths()
        self.nsa_cu_seqlens_k_new = torch.nn.functional.pad(self.nsa_cache_seqlens.cumsum(0, dtype=torch.int32), (1, 0))

    def decode_att(self, q, k, v, att_control=AttControl(), alloc_func=torch.empty):
        assert att_control.nsa_decode and att_control.nsa_decode_dict is not None
        return self._nsa_decode_att(q, k, att_control)

    def _nsa_decode_att(self, q, kv, att_control):
        from sgl_kernel.flash_attn import flash_attn_with_kvcache

        nsa_decode_dict = att_control.nsa_decode_dict
        q_nope, _ = q
        kv_nope = kv.view(-1, 1, 1, nsa_decode_dict["kv_lora_rank"])
        # NoPE has no RoPE Q/K tensors; only_qv uses q_nope and kv_nope directly.
        return flash_attn_with_kvcache(
            q=None,
            qv=q_nope,
            k_cache=None,
            v_cache=kv_nope,
            page_table=nsa_decode_dict["topk_mem_indices"],
            cache_seqlens=self.nsa_cache_seqlens,
            cu_seqlens_q=self.infer_state.b1_cu_q_seq_len,
            cu_seqlens_k_new=self.nsa_cu_seqlens_k_new,
            max_seqlen_q=self.infer_state.max_q_seq_len,
            softmax_scale=nsa_decode_dict["softmax_scale"],
            causal=False,
            only_qv=True,
        )
