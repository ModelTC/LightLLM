from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import torch

from transformers import PreTrainedTokenizerFast

from lightllm.distributed.communication_op import dist_group_manager
from lightllm.utils.log_utils import init_logger
from lightllm.models.deepseek_v4.config import create_swa_config, resolve_dsv41_kv_layouts
from lightllm.common.basemodel.batch_objs import ModelMtpOutputCollector
from lightllm.common.basemodel.hidden_collector import LayerHiddenCollector
from lightllm.common.basemodel.triton_kernel.mhc import hc_contract, hc_post
from lightllm.models.deepseek_v4.model import DeepseekV4LayerHiddenCollector, DeepseekV4TpPartModel
from lightllm.models.deepseek_v4.layer_weights.pre_and_post_layer_weight import DeepseekV4EmbeddingAndHeadWeight
from lightllm.models.deepseek_v4.workspace import DeepseekV4Workspace
from .config import create_compressed_configs, create_compressor_configs
from .engram import EngramHasher, get_engram_prefill_prefetch_max_rows
from .infer_struct import DeepseekV41InferStateInfo
from .layer_infer.post_layer_infer import DeepseekV41PostLayerInfer
from .layer_infer.transformer_layer_infer import DeepseekV41TransformerLayerInfer
from .layer_weights.transformer_layer_weight import DeepseekV41TransformerLayerWeight
from .prefill_cp import is_deepseek_v41_prefill_cp_enabled, is_prefill_cp_requested

if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.common.attention_state.bounded_att.base_state import BoundedAttentionState
    from lightllm.common.attention_state.full_att.base_state import FullAttentionState
    from lightllm.server.core.objs.start_args_type import StartArgs


logger = init_logger(__name__)


def compute_yoco_decoder_tail_window(
    model_config: dict[str, object],
    *,
    layers_num: int | None = None,
) -> int:
    """Return the exact causal SWA light-cone width needed at ``decoder_start_layer``.

    Every decoder layer (``decoder_start_layer .. n_layer - 1``, count ``L_dec``)
    computes and caches its own per-layer SWA KV with sliding window ``W``. Keeping
    ``W + (L_dec - 1) * (W - 1)`` encoder tokens at ``decoder_start_layer`` ensures:
      1. The final prompt token's logits after the last decoder layer are exact.
      2. The last ``W`` positions' SWA KV in every decoder layer are exact, so all
         subsequent decode steps match full un-sliced prefill exactly.
    """
    sliding_window = int(model_config["sliding_window"])
    if sliding_window <= 0:
        return 0
    kv_source_layer_ids = model_config.get("kv_source_layer_ids")
    total_layers = None
    if model_config.get("n_layer") is not None:
        total_layers = int(model_config["n_layer"])
    elif model_config.get("num_hidden_layers") is not None:
        total_layers = int(model_config["num_hidden_layers"])
    elif model_config.get("compress_ratios") is not None:
        total_layers = len(model_config["compress_ratios"])
    elif layers_num is not None:
        total_layers = int(layers_num)
    if kv_source_layer_ids and total_layers is not None:
        decoder_start = max(int(layer_id) for layer_id in kv_source_layer_ids)
        num_decoder_layers = max(1, total_layers - decoder_start)
    else:
        num_decoder_layers = 1
    raw_keep = os.getenv("LIGHTLLM_YOCO_PREFILL_KEEP_TOKENS", "").strip()
    if raw_keep:
        keep_tokens = int(raw_keep)
        if keep_tokens > 0:
            return max(sliding_window, keep_tokens)
    return sliding_window + (num_decoder_layers - 1) * (sliding_window - 1)


class DeepseekV41LayerHiddenCollector(DeepseekV4LayerHiddenCollector):
    """V4.1 DSpark consumes the residual streams entering each selected layer."""

    def _load_layer_ids(self):
        layer_ids = super()._load_layer_ids()
        assert min(layer_ids) > 0, "V4.1 DSpark target layers must follow a transformer layer"
        return frozenset(layer - 1 for layer in layer_ids)

    def add(self, layer_index, hidden):
        if layer_index not in self.layer_ids:
            return
        # A layer's completed streams are the next layer's input; ignore the shifted pre-mix.
        if isinstance(hidden, tuple) and len(hidden) == 5:
            streams = hc_post(*hidden[:4], streams=self.model.config["hc_mult"])
        else:
            streams = hidden[0] if isinstance(hidden, tuple) else hidden
        LayerHiddenCollector.add(self, layer_index, hc_contract(streams, self.model.config["hc_mult"]))

    def finish_output(self, infer_state):
        if infer_state.is_prefill and (
            getattr(infer_state, "skip_decoder", False) or getattr(infer_state, "decoder_is_dummy", False)
        ):
            total_dim = len(self.layer_ids) * self.model.config["hidden_size"]
            if self.layer_hiddens:
                empty = self.layer_hiddens[0].new_empty((0, total_dim))
            else:
                empty = infer_state.b_req_idx.new_empty((0, total_dim), dtype=self.model.data_type)
            self.layer_hiddens.clear()
            return ModelMtpOutputCollector(spec_hidden=empty)
        decoder = getattr(infer_state, "decoder_state", None)
        active_state = decoder if decoder is not None else infer_state
        active_cp_plan = getattr(active_state, "cp_plan", None) if infer_state.is_prefill else None
        if decoder is not None:
            decoder_start = max(self.model.config["kv_source_layer_ids"])
            # Configurations may select an encoder layer as well as decoder layers.
            if active_cp_plan is not None:
                self.layer_hiddens = [
                    (
                        active_cp_plan.slice_parent_local_activations(hidden, pad_value=0)
                        if active_cp_plan.parent_local_indices is not None
                        else hidden
                    )
                    if layer < decoder_start
                    else hidden
                    for layer, hidden in zip(sorted(self.layer_ids), self.layer_hiddens)
                ]
            else:
                self.layer_hiddens = [
                    hidden[infer_state.decoder_token_indices] if layer < decoder_start else hidden
                    for layer, hidden in zip(sorted(self.layer_ids), self.layer_hiddens)
                ]
        if active_cp_plan is not None and self.layer_hiddens:
            self.layer_hiddens = [
                active_cp_plan.gather_to_global(hidden, active_state.dist_group) for hidden in self.layer_hiddens
            ]
        output = super().finish_output(active_state)
        if decoder is not None:
            output.spec_hidden_prefill_ready_cache_len = decoder.b_ready_cache_len
            cp_global_ids = getattr(decoder, "cp_global_input_ids", None)
            output.spec_hidden_prefill_input_ids = decoder.input_ids if cp_global_ids is None else cp_global_ids
            output.spec_hidden_prefill_start_loc = decoder.b_q_start_loc
            dec_max_q = getattr(decoder, "max_q_seq_len", None)
            if dec_max_q is not None:
                output.spec_hidden_prefill_max_q_seq_len = int(dec_max_q)
        return output


class DeepseekV41TpPartModel(DeepseekV4TpPartModel):
    # The last FFN supplies the head mixing coefficients.
    pre_and_post_weight_class = DeepseekV4EmbeddingAndHeadWeight
    transformer_weight_class = DeepseekV41TransformerLayerWeight
    transformer_layer_infer_class = DeepseekV41TransformerLayerInfer
    post_layer_infer_class = DeepseekV41PostLayerInfer
    infer_state_class = DeepseekV41InferStateInfo

    def autotune_layers(self):
        # Engram, shared KV sources and decoder selection are absent from layer 0.
        return self.layers_num

    @classmethod
    def normalize_model_config(cls, model_config):
        config = super().normalize_model_config(model_config)
        config.update({key: value for key, value in model_config.items() if key != "text_config"})
        config["num_hash_layers"] = 0
        config["vision_n_layers"] = (config.get("vision_config") or {}).get("num_hidden_layers", 0)
        config.setdefault("expert_dtype", config.get("quantization_config", {}).get("expert_dtype"))
        return config

    @classmethod
    def create_full_att_states(
        cls,
        model_config: dict[str, object],
        args: StartArgs | EasyDict,
        model_logical_layer_ids: tuple[int, ...],
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> list[FullAttentionState]:
        from lightllm.common.attention_state.full_att.compressed_att.create_compressed_att_state import (
            create_compressed_att_state,
        )

        assert args.llm_kv_type in ("None", "fp8kv_dsa", "fp4kv_dsa"), f"unsupported V4.1 KV encoding: {args.llm_kv_type}"
        _, compressed_layout = resolve_dsv41_kv_layouts(args.llm_kv_type)
        return [
            create_compressed_att_state(config=config, page_size=args.page_size, device="meta")
            for config in create_compressed_configs(
                model_config, model_logical_layer_ids, tp_rank, tp_world_size, kv_layout=compressed_layout
            )
        ]

    @classmethod
    def create_bounded_att_states(
        cls,
        model_config: dict[str, object],
        args: StartArgs | EasyDict,
        model_logical_layer_ids: tuple[int, ...],
        request_capacity: int = 1,
        tp_rank: int = 0,
        tp_world_size: int = 1,
        device: str = "meta",
    ) -> list[BoundedAttentionState]:
        from lightllm.common.attention_state.bounded_att import (
            create_sliding_window_state,
            create_window_compressor_state,
        )
        from lightllm.utils.envs_utils import is_yoco_encoder_only_swa_checkpoint_enabled

        checkpoint_layer_count = None
        kv_source_layer_ids = model_config.get("kv_source_layer_ids")
        if (
            kv_source_layer_ids
            and 0 in model_logical_layer_ids
            and not getattr(args, "enable_prompt_logprobs", False)
            and is_yoco_encoder_only_swa_checkpoint_enabled()
        ):
            required_decoder_tail = compute_yoco_decoder_tail_window(
                model_config,
                layers_num=len(model_logical_layer_ids),
            )
            chunked_size = int(getattr(args, "chunked_prefill_size", 0) or 0)
            chunked_enabled = not bool(getattr(args, "disable_chunked_prefill", False))
            if required_decoder_tail > 0 and chunked_enabled and 0 < chunked_size < required_decoder_tail:
                logger.warning(
                    f"chunked_prefill_size={chunked_size} < yoco_decoder_tail_window={required_decoder_tail}; "
                    f"disabling encoder-only SWA checkpoints so all decoder layers remain checkpointed"
                )
            else:
                checkpoint_layer_count = max(kv_source_layer_ids)
        swa_layout, _ = resolve_dsv41_kv_layouts(args.llm_kv_type)
        swa_config = create_swa_config(
            model_config,
            model_logical_layer_ids,
            tp_rank,
            tp_world_size,
            checkpoint_layer_count=checkpoint_layer_count,
            kv_layout=swa_layout,
        )
        compressor_configs = create_compressor_configs(model_config, model_logical_layer_ids, tp_rank, tp_world_size)
        states = [
            create_sliding_window_state(
                config=swa_config, request_capacity=request_capacity, mtp_step=args.mtp_step, device=device
            )
        ]
        for config in compressor_configs:
            states.append(
                create_window_compressor_state(
                    config=config, request_capacity=request_capacity, mtp_step=args.mtp_step, device=device
                )
            )
        return states

    def _filter_hf_weight_keys(self, keys):
        if not self.args.enable_ep_moe or self.is_mtp_draft_model:
            return keys
        owners = {
            layer.experts.weight_prefix: set(layer.experts.get_hf_expert_ids())
            for layer in self.trans_layers_weight
        }
        local_keys = []
        for key in keys:
            prefix, separator, remainder = key.partition(".experts.")
            owned = owners.get(prefix + ".experts") if separator else None
            expert = remainder.partition(".")[0]
            if owned is None or not expert.isdigit() or int(expert) in owned:
                local_keys.append(key)
        return local_keys

    def _verify_params(self):
        super()._verify_params()
        cp_requested = is_prefill_cp_requested(self.args)
        self.enable_prefill_cp = (not self.is_mtp_draft_model) and is_deepseek_v41_prefill_cp_enabled(
            self.args, self.tp_world_size_
        )
        self.cp_rank_ = self.tp_rank_ if self.enable_prefill_cp else 0
        self.cp_size_ = self.tp_world_size_ if self.enable_prefill_cp else 1
        if cp_requested:
            if getattr(self.args, "run_mode", None) != "prefill":
                raise ValueError("DeepSeek-V4.1 --enable_prefill_cp requires --run_mode prefill")
            if not self.is_mtp_draft_model and self.tp_world_size_ <= 1:
                raise ValueError(
                    "DeepSeek-V4.1 --enable_prefill_cp requires tp > dp (cp_size = tp // dp > 1)"
                )
        if self.enable_prefill_cp:
            if not self.args.enable_ep_moe:
                raise ValueError("DeepSeek-V4.1 prefill CP requires --enable_ep_moe")
            if self.return_all_prompt_logics:
                raise ValueError("DeepSeek-V4.1 prefill CP does not support --return_all_prompt_logics")
        if self.args.mtp_mode not in (None, "dspark"):
            raise ValueError("DeepSeek-V4.1 supports only DSpark speculative decoding")
        if (
            self.enable_tpsp_mix_mode
            or self.args.enable_prefill_microbatch_overlap
            or self.args.enable_decode_microbatch_overlap
        ):
            raise ValueError("DeepSeek-V4.1 does not support TP-SP or microbatch overlap")
        if self.args.enable_prefill_cudagraph:
            raise ValueError("DeepSeek-V4.1 requires eager prefill")
        assert self.config["candidate_block_size"] == 8, "the V4.1 indexer selects blocks of eight keys"

    def _init_custom(self):
        from lightllm.utils.envs_utils import (
            is_yoco_encoder_only_swa_checkpoint_enabled,
            is_yoco_skip_intermediate_decoder_enabled,
        )

        self._init_to_get_rotary()
        self._decoder_sync_tensor = torch.zeros(1, dtype=torch.int32, device="cpu")
        self._decoder_sync_np = np.zeros(1, dtype=np.int64)
        self._shm_dp_control = None
        self._prefetched_prefill_global_has_decoder = None
        required_decoder_tail = (
            0
            if self.is_mtp_draft_model
            else compute_yoco_decoder_tail_window(
                self.config,
                layers_num=getattr(self, "layers_num", None),
            )
        )
        self.prefill_decoder_window = required_decoder_tail
        args = getattr(self, "args", None)
        chunked_size = int(getattr(args, "chunked_prefill_size", 0) or 0) if args is not None else 0
        chunked_enabled = not bool(getattr(args, "disable_chunked_prefill", False)) if args is not None else False
        self._yoco_chunk_too_small = bool(
            required_decoder_tail > 0 and chunked_enabled and 0 < chunked_size < required_decoder_tail
        )
        if self._yoco_chunk_too_small and (
            is_yoco_skip_intermediate_decoder_enabled() or is_yoco_encoder_only_swa_checkpoint_enabled()
        ):
            logger.warning(
                f"chunked_prefill_size={chunked_size} < yoco_decoder_tail_window={required_decoder_tail}; "
                f"disabling YoCo intermediate decoder skip so all decoder SWA layers stay exact"
            )
        self.yoco_decoder_tail_window = (
            0
            if (
                self.is_mtp_draft_model
                or getattr(self, "return_all_prompt_logics", False)
                or self._yoco_chunk_too_small
                or not (
                    is_yoco_skip_intermediate_decoder_enabled() or is_yoco_encoder_only_swa_checkpoint_enabled()
                )
            )
            else required_decoder_tail
        )
        # V4.1 uses this workspace for FlashMLA Q. Its C1/C2 compressors need neither V4 scratch buffer.
        self.dsv4_workspace = DeepseekV4Workspace(self)
        dist_group_manager.new_deepep_group(
            n_routed_experts=self.config["n_routed_experts"],
            hidden_size=self.config["hidden_size"],
            expert_quant_method_names=dist_group_manager.get_moe_quant_methods(self.trans_layers_weight),
            num_experts_per_tok=self.config["num_experts_per_tok"],
            moe_intermediate_size=self.config["moe_intermediate_size"],
        )

    def _init_hidden_collector(self):
        if not self.is_mtp_draft_model and self.args.mtp_mode == "dspark":
            self.hidden_collector_prototype = DeepseekV41LayerHiddenCollector(self)
        else:
            super()._init_hidden_collector()
        # Materialize FFN streams on any layer captured by the hidden collector so hc_post is never run twice.
        for layer_idx in getattr(self.hidden_collector_prototype, "layer_ids", ()):
            if 0 <= layer_idx < len(self.layers_infer):
                self.layers_infer[layer_idx]._can_defer_ffn_post = False

    def init_runtime(self):
        if self.is_mtp_draft_model:
            return super().init_runtime()
        if self.enable_prefill_cp and os.getenv("LIGHTLLM_CP_DENSE_INDEXER") in ("1", "paged"):
            # Ordinary startup batches miss the large mixed-request path. Compile
            # in the serving process so the JIT build flags match the first replay.
            from flashinfer.topk import TopKTieBreak, top_k_ragged_transform

            lengths = torch.full((4,), 1024, dtype=torch.int32, device="cuda")
            top_k_ragged_transform(
                torch.zeros((4, 1024), dtype=torch.float32, device="cuda"),
                torch.zeros_like(lengths),
                lengths,
                512,
                deterministic=True,
                tie_break=TopKTieBreak.SMALL,
            )
            torch.cuda.current_stream().synchronize()
            logger.info("CP deterministic indexer ready")
        # History uses the same physical token slots as full attention, including the HOLD page.
        allocator = self.att_state_manager.full_att_allocator
        tokenizer = PreTrainedTokenizerFast.from_pretrained(self.weight_dir_)
        self.engram_hasher = EngramHasher(
            self.config, tokenizer, num_kv_token_slots=allocator.size + allocator.page_size
        )
        self.token_lookback_depth = self.engram_hasher.max_ngram_size - 1
        order = sorted(enumerate(self.config["engram_layer_ids"]), key=lambda item: item[1])
        self.engram_stream = torch.cuda.Stream() if order else None
        self.first_engram = None
        if order:
            index, first = order[0]
            self.first_engram = (self.trans_layers_weight[first], index)
            for (_, current), (index, following) in zip(order, order[1:]):
                self.layers_infer[current].next_engram = (self.trans_layers_weight[following], index)
        super().init_runtime()

    def _sync_prefill_has_decoder(self, local_has_decoder: bool) -> bool:
        if self.args.dp > 1 and self.args.enable_ep_moe:
            shm_coll = getattr(self, "_shm_dp_control", None)
            if shm_coll is not None:
                buf = getattr(self, "_decoder_sync_np", None)
                if buf is None:
                    buf = np.zeros(1, dtype=np.int64)
                    self._decoder_sync_np = buf
                buf[0] = int(local_has_decoder)
                shm_coll.all_reduce_int64(buf, op="max", out=buf)
                return bool(buf[0])
            group = dist_group_manager.dp_control_group
            if group is None:
                return True
            flag = getattr(self, "_decoder_sync_tensor", None)
            if flag is None:
                flag = torch.zeros(1, dtype=torch.int32, device="cpu")
                self._decoder_sync_tensor = flag
            flag[0] = int(local_has_decoder)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX, group=group)
            return bool(flag.item())
        return local_has_decoder

    def _create_inferstate(self, model_input, microbatch_index=0):
        from lightllm.common.triton_utils.autotuner import AutotuneKernelType, Autotuner
        from lightllm.utils.envs_utils import (
            is_yoco_encoder_only_swa_checkpoint_enabled,
            is_yoco_skip_intermediate_decoder_enabled,
        )

        infer_state = super()._create_inferstate(model_input, microbatch_index)
        if infer_state.is_prefill and not self.is_mtp_draft_model:
            infer_state.prefill_q_len_mod4_aligned = getattr(model_input, "prefill_q_len_mod4_aligned", None)
            infer_state.prefill_active_q_len_mod4_aligned = getattr(
                model_input, "prefill_active_q_len_mod4_aligned", None
            )
            infer_state.prefill_decoder_window = getattr(self, "prefill_decoder_window", None)
            infer_state.yoco_encoder_only_swa_bound = False
        if (
            infer_state.is_prefill
            and not self.is_mtp_draft_model
            and not getattr(self, "_yoco_chunk_too_small", False)
            and is_yoco_skip_intermediate_decoder_enabled()
        ):
            if Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL):
                infer_state.yoco_decoder_tail_slice = False
                infer_state.skip_decoder = False
                infer_state.decoder_is_dummy = False
                self._last_prefill_skip_decoder = False
                return infer_state
            infer_state.prefill_tail_token_num = getattr(model_input, "prefill_tail_token_num", None)
            infer_state.prefill_active_max_kv_seq_len = getattr(model_input, "prefill_active_max_kv_seq_len", None)
            infer_state.prefill_active_total_token_num = getattr(model_input, "prefill_active_total_token_num", None)
            infer_state.b_prefill_has_output_cpu = model_input.b_prefill_has_output_cpu
            infer_state.yoco_decoder_tail_slice = not self.return_all_prompt_logics
            has_output = model_input.b_prefill_has_output_cpu
            local_has_decoder = self.return_all_prompt_logics or has_output is None or any(has_output)
            prefetched = getattr(self, "_prefetched_prefill_global_has_decoder", None)
            if prefetched is not None:
                self._prefetched_prefill_global_has_decoder = None
                global_has_decoder = bool(prefetched[1]) if isinstance(prefetched, tuple) else bool(prefetched)
            else:
                global_has_decoder = self._sync_prefill_has_decoder(local_has_decoder)
            infer_state.skip_decoder = not global_has_decoder
            infer_state.decoder_is_dummy = (not local_has_decoder) and global_has_decoder
            self._last_prefill_skip_decoder = bool(infer_state.skip_decoder)
        elif infer_state.is_prefill and not self.is_mtp_draft_model:
            infer_state.yoco_decoder_tail_slice = False
            self._last_prefill_skip_decoder = False
            if (
                not getattr(self, "_yoco_chunk_too_small", False)
                and not self.return_all_prompt_logics
                and is_yoco_encoder_only_swa_checkpoint_enabled()
                and not Autotuner.is_kernel_autotune_warmup(AutotuneKernelType.GENERAL)
                and int(getattr(infer_state, "max_cache_len", 0) or 0) > 0
            ):
                infer_state.yoco_encoder_only_swa_bound = True
        return infer_state

    def _context_forward(self, infer_state):
        if (
            not self.is_mtp_draft_model
            and self.first_engram is not None
            and infer_state.input_ids.shape[0] <= get_engram_prefill_prefetch_max_rows()
        ):
            infer_state.engram_stream = self.engram_stream
            infer_state.prefetch_engram(*self.first_engram)
        return super()._context_forward(infer_state)

    def _token_forward(self, infer_state):
        if not self.is_mtp_draft_model and self.first_engram is not None:
            infer_state.engram_stream = self.engram_stream
            infer_state.prefetch_engram(*self.first_engram)
        return super()._token_forward(infer_state)

    def forward(self, model_input):
        if not self.is_mtp_draft_model and model_input.token_lookback:
            self.engram_hasher.restore_token_history(model_input.token_lookback, self.req_manager.req_to_token_indexs)
        return super().forward(model_input)


class DeepseekV41VisionTpPartModel(DeepseekV41TpPartModel):
    has_vision = True
