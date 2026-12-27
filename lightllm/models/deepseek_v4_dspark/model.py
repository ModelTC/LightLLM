import gc
import os
from typing import List

import torch
from safetensors import safe_open
from tqdm import tqdm

import lightllm.utils.petrel_helper as utils
from lightllm.distributed.communication_op import dist_group_manager
from lightllm.common.basemodel import TpPartBaseModel
from lightllm.common.basemodel.batch_objs import ModelInput, ModelOutput
from lightllm.common.basemodel.layer_weights.meta_weights import ROWMMWeight
from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel
from lightllm.models.deepseek_v4_dspark.infer_struct import (
    DeepseekV4DSparkInferStateInfo,
)
from lightllm.models.deepseek_v4_dspark.layer_infer.post_layer_infer import (
    DeepseekV4DSparkPostLayerInfer,
)
from lightllm.models.deepseek_v4_dspark.layer_infer.pre_layer_infer import (
    DeepseekV4DSparkPreLayerInfer,
)
from lightllm.models.deepseek_v4_dspark.layer_infer.transformer_layer_infer import (
    DeepseekV4DSparkTransformerLayerInfer,
)
from lightllm.models.deepseek_v4_dspark.layer_weights.pre_and_post_layer_weight import (
    DeepseekV4DSparkPreAndPostLayerWeight,
)
from lightllm.models.deepseek_v4_dspark.layer_weights.transformer_layer_weight import (
    DeepseekV4DSparkTransformerLayerWeight,
)
from lightllm.utils.log_utils import init_logger


logger = init_logger(__name__)


class DeepseekV4DSparkModel(DeepseekV4TpPartModel):
    """Three-stage DSpark draft model backed by target-owned DeepSeek-V4 cache layers."""

    is_mtp_draft_model = True

    pre_and_post_weight_class = DeepseekV4DSparkPreAndPostLayerWeight
    transformer_weight_class = DeepseekV4DSparkTransformerLayerWeight
    pre_layer_infer_class = DeepseekV4DSparkPreLayerInfer
    post_layer_infer_class = DeepseekV4DSparkPostLayerInfer
    transformer_layer_infer_class = DeepseekV4DSparkTransformerLayerInfer
    infer_state_class = DeepseekV4DSparkInferStateInfo

    def __init__(self, kvargs: dict):
        self.main_model: TpPartBaseModel = kvargs.pop("main_model")
        self.mtp_previous_draft_models: List[TpPartBaseModel] = kvargs.pop("mtp_previous_draft_models")
        assert not self.mtp_previous_draft_models, "DeepSeek-V4 DSpark uses one parallel draft model"
        super().__init__(kvargs)

    def _init_config(self):
        super()._init_config()
        draft_layer_num = len(self.config["compress_ratios"]) - self.config["n_layer"]
        assert draft_layer_num > 0
        assert self.config["compress_ratios"][-draft_layer_num:] == [0] * draft_layer_num
        assert len(self.config["dspark_target_layer_ids"]) == draft_layer_num
        self.config["dspark_layer_num"] = draft_layer_num
        self.config["n_routed_experts"] = self.config.get("dspark_n_routed_experts") or self.config["n_routed_experts"]
        self.config["num_experts_per_tok"] = (
            self.config.get("dspark_num_experts_per_tok") or self.config["num_experts_per_tok"]
        )

        # Aliases consumed by the shared block/Markov implementation.
        self.config["block_size"] = int(self.config["dspark_block_size"])
        self.config["mask_token_id"] = int(self.config["dspark_noise_token_id"])
        self.config["markov_rank"] = int(self.config["dspark_markov_rank"])
        self.config["markov_head_type"] = "vanilla"
        self.config["enable_confidence_head"] = True
        self.config["confidence_head_with_markov"] = True

    def _verify_params(self):
        super()._verify_params()
        assert not self.enable_tpsp_mix_mode, "DeepSeek-V4 DSpark draft model does not support TP-SP"
        checkpoint_block_size = int(self.config["dspark_block_size"])
        assert 0 < self.args.mtp_step <= checkpoint_block_size, (
            f"DeepSeek-V4 DSpark requires --mtp_step in [1, {checkpoint_block_size}], " f"got {self.args.mtp_step}"
        )
        # The checkpoint block size is its maximum supported width. Runtime
        # allocation, indexing, and Markov decoding follow --mtp_step.
        self.config["block_size"] = self.args.mtp_step

    def _init_quant(self):
        super()._init_quant()
        expert_quant_type = self.quant_cfg.get_quant_type(self.config["n_layer"] - 1, "fused_moe")
        for layer_idx in range(self.config["n_layer"], len(self.config["compress_ratios"])):
            self.quant_cfg.quant_cfg[layer_idx]["fused_moe"] = expert_quant_type

    def _init_weights(self, start_layer_index=None):
        self.pre_post_weight = self.pre_and_post_weight_class(
            self.data_type,
            network_config=self.config,
            quant_cfg=self.quant_cfg,
        )
        self.pre_post_weight.wte_weight_ = self.main_model.pre_post_weight.wte_weight_
        self.pre_post_weight.lm_head_weight_ = self.main_model.pre_post_weight.lm_head_weight_
        first_layer = self.config["n_layer"]
        self.trans_layers_weight = [
            self.transformer_weight_class(
                first_layer + stage_id,
                self.data_type,
                network_config=self.config,
                quant_cfg=self.quant_cfg,
            )
            for stage_id in range(self.config["dspark_layer_num"])
        ]
        self.context_wkv_weight = ROWMMWeight(
            in_dim=self.config["hidden_size"],
            out_dims=[layer.head_dim for layer in self.trans_layers_weight],
            weight_names=[layer.wq_a_wkv_.weight_names[1] for layer in self.trans_layers_weight],
            data_type=self.data_type,
            quant_method=self.trans_layers_weight[0].get_quant_method("wq_a"),
            tp_rank=0,
            tp_world_size=1,
        )

    def _init_req_manager(self):
        self.req_manager = self.main_model.req_manager

    def _init_mem_manager(self):
        self.mem_manager = self.main_model.mem_manager

    def _create_padded_decode_model_input(self, model_input: ModelInput, new_batch_size: int):
        # A DSpark logical request always occupies one complete physical block.
        # Keep the generic HOLD padding semantics, but make its requested size
        # valid even for an empty eager-mode DP rank (0 -> one HOLD block).
        assert model_input.batch_size <= new_batch_size
        assert model_input.batch_size % self.block_size == 0
        new_batch_size = max(new_batch_size, self.block_size)
        new_batch_size = ((new_batch_size + self.block_size - 1) // self.block_size) * self.block_size

        return super()._create_padded_decode_model_input(model_input, new_batch_size)

    def _init_infer_layer(self, start_layer_index=None):
        self.pre_infer = self.pre_layer_infer_class(network_config=self.config)
        self.post_infer = self.post_layer_infer_class(network_config=self.config)
        first_layer = self.config["n_layer"]
        self.layers_infer = [
            self.transformer_layer_infer_class(first_layer + stage_id, network_config=self.config)
            for stage_id in range(self.config["dspark_layer_num"])
        ]

    def _init_some_value(self):
        super()._init_some_value()
        self.layers_num = self.config["dspark_layer_num"]

    def _init_custom(self):
        dist_group_manager.new_draft_mega_moe_buffer(
            self.config["n_routed_experts"], self.config["num_experts_per_tok"]
        )
        self._freqs_cis_sliding = self.main_model._freqs_cis_sliding
        self._freqs_cis_compress = self.main_model._freqs_cis_compress
        self._cos_cached_sliding = self.main_model._cos_cached_sliding
        self._sin_cached_sliding = self.main_model._sin_cached_sliding
        self._cos_cached_compress = self.main_model._cos_cached_compress
        self._sin_cached_compress = self.main_model._sin_cached_compress
        self.dsv4_workspace = self.main_model.dsv4_workspace
        self.moe_shared_stream = self.main_model.moe_shared_stream
        self.block_size = int(self.config["block_size"])
        self.mask_token_id = self.config["dspark_noise_token_id"]
        for layer in self.layers_infer:
            layer.moe_shared_stream = self.moe_shared_stream
            layer.freqs_cis = self._freqs_cis_sliding
            layer.cos_compress_table = self._cos_cached_compress
            layer.sin_compress_table = self._sin_cached_compress
        self.layers_infer[0].context_wkv_weight = self.context_wkv_weight

    def _prefill(self, model_input: ModelInput) -> ModelOutput:
        if model_input.mtp_draft_input_hiddens is None:
            return super()._prefill(model_input)
        return self._commit_kv(model_input)

    def _decode(self, model_input: ModelInput) -> ModelOutput:
        if model_input.mtp_draft_input_hiddens is None:
            return super()._decode(model_input)
        return self._commit_kv(model_input)

    def _commit_kv(self, model_input: ModelInput) -> ModelOutput:
        # KV-only commits have no collectives. Empty DP ranks only participate
        # in the subsequent full draft proposal, through the ordinary padding.
        # Bypass the ordinary prefill tail: its DeepEP cleanup can race with
        # other ranks already entering the next target decode.
        if model_input.input_ids.numel() == 0:
            return ModelOutput(logits=model_input.mtp_draft_input_hiddens.new_empty((0, 1)))

        assert model_input.mtp_draft_input_hiddens.shape[0] == model_input.input_ids.numel()
        infer_state = self._create_inferstate(model_input)
        infer_state.init_kv_commit_state(self)

        hidden = self.pre_infer.context_forward(None, infer_state, self.pre_post_weight)
        for layer, layer_weight in zip(self.layers_infer, self.trans_layers_weight):
            hidden = layer.context_forward(hidden, infer_state, layer_weight)
        return ModelOutput(logits=hidden.new_empty((model_input.batch_size, 1)))

    def _gen_special_model_input(self, token_num: int):
        assert token_num % self.block_size == 0
        return {
            "mtp_draft_input_hiddens": None,
        }

    def _init_cudagraph(self):
        super()._init_cudagraph()
        self.kv_commit_infer_cost_ms_by_batch_size = {}
        target_graph = self.main_model.graph
        if not self.args.mtp_dynamic_verify or target_graph is None:
            return

        # Commit is eager and has no MoE/attention collectives. Measure the
        # actual entry point at target verify sizes, independently of proposal.
        for batch_size in sorted(target_graph.infer_cost_ms_by_batch_size):
            zeros = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
            model_input = ModelInput(
                batch_size=batch_size,
                total_token_num=batch_size * 2,
                max_q_seq_len=1,
                max_kv_seq_len=target_graph.graph_max_len_in_batch,
                input_ids=torch.ones(batch_size, dtype=torch.int64, device="cuda"),
                b_req_idx=torch.full_like(zeros, self.req_manager.HOLD_REQUEST_ID),
                b_seq_len=torch.full_like(zeros, 2),
                b_mtp_index=zeros,
                b_position_delta=zeros,
                b_shared_seq_len=zeros,
                b_shared_radix_node_id=torch.full((batch_size,), -1, dtype=torch.int64, device="cuda"),
                multimodal_params=[{"images": [], "audios": []} for _ in range(batch_size)],
                mtp_draft_input_hiddens=torch.zeros(
                    (batch_size, self.pre_post_weight.main_proj_weight_.in_dim), dtype=self.data_type, device="cuda"
                ),
            )
            default_replays = "5" if os.getenv("LIGHTLLM_DSPARK_COST_SMOOTH", "0") == "1" else "1"
            num_replays = max(1, int(os.getenv("LIGHTLLM_CUDA_GRAPH_COST_REPLAYS", default_replays)))
            self._commit_kv(model_input)
            torch.distributed.barrier()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            samples = []
            for _ in range(num_replays):
                start.record()
                self._commit_kv(model_input)
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
            samples.sort()
            cost = torch.tensor([samples[len(samples) // 2]], dtype=torch.float32, device="cuda")
            # Preserve the existing graph cost aggregation policy.
            torch.distributed.all_reduce(cost, op=torch.distributed.ReduceOp.MIN)
            self.kv_commit_infer_cost_ms_by_batch_size[batch_size] = float(cost.item())
        logger.info("DSpark KV-only commit costs (ms): %s", self.kv_commit_infer_cost_ms_by_batch_size)

    def get_mtp_kv_commit_infer_costs(self):
        return self.kv_commit_infer_cost_ms_by_batch_size

    def _token_forward(self, infer_state):
        output = super()._token_forward(infer_state)
        if self.args.enable_ep_moe and self.config["n_routed_experts"] != self.main_model.config["n_routed_experts"]:
            # The shared DeepEP signaling layout depends on expert count.
            # Restore the target layout before its next dispatch, including in CUDA graphs.
            dist_group_manager.clear_deepep_buffer()
        return output

    def _autotune_warmup(self):
        return

    @torch.no_grad()
    def _kernel_warmup(self):
        if self.args.run_mode != "prefill":
            return
        # On GIN-only P nodes no draft proposal is dispatched, but KV-only commits
        # still run main_proj_weight_ and context_wkv_weight across all prefill lengths.
        if getattr(dist_group_manager, "fi_gin", None) is None:
            super()._kernel_warmup()
        else:
            kv_commit_weights = [
                getattr(self.pre_post_weight, "main_proj_weight_", None),
                getattr(self, "context_wkv_weight", None),
            ]
            max_m = getattr(self.main_model, "batch_max_tokens", getattr(self, "batch_max_tokens", 0))
            if max_m > 0:
                self._warm_sm90_fp8_weights(kv_commit_weights, max_m)
        torch.distributed.barrier()
        lengths = self.main_model.autotune_lengths()
        for input_len in lengths:
            page_size = self.mem_manager.page_size
            mem_indexes = self.mem_manager.alloc((input_len + page_size - 1) // page_size * page_size)
            req_index = self.req_manager.alloc()
            try:
                self.req_manager.req_to_token_indexs[req_index, : len(mem_indexes)] = mem_indexes.cuda()
                zeros = torch.zeros(1, dtype=torch.int32, device="cuda")
                model_input = ModelInput(
                    batch_size=1,
                    total_token_num=input_len,
                    max_q_seq_len=input_len,
                    max_kv_seq_len=input_len,
                    max_cache_len=0,
                    input_ids=torch.ones(input_len, dtype=torch.int64, device="cuda"),
                    b_req_idx=torch.tensor([req_index], dtype=torch.int32, device="cuda"),
                    b_seq_len=torch.full_like(zeros, input_len),
                    b_mtp_index=zeros,
                    b_is_decode_req=torch.zeros(1, dtype=torch.bool, device="cuda"),
                    is_prefill=True,
                    b_ready_cache_len=zeros,
                    b_prefill_start_loc=zeros,
                    b_prefill_has_output_cpu=[False],
                    multimodal_params=[{"images": [], "audios": []}],
                    mtp_draft_input_hiddens=torch.zeros(
                        (input_len, self.pre_post_weight.main_proj_weight_.in_dim),
                        dtype=self.data_type,
                        device="cuda",
                    ),
                )
                self._commit_kv(model_input)
                torch.cuda.synchronize()
                del model_input
            finally:
                # Draft shares target pools; release only this temporary request and its pages.
                self.req_manager.free([req_index], mem_indexes)
        torch.distributed.barrier()
        logger.info("Warmed DSpark prefill KV-only commits at lengths: %s", lengths)

    def _init_padded_req(self):
        return

    def _init_prefill_cuda_graph(self):
        self.prefill_graph = None

    def load_weights(self, weight_dict: dict):
        if weight_dict:
            super().load_weights(weight_dict)
            self._load_context_wkv_weights()
            return

        index_file = os.path.join(self.weight_dir_, "model.safetensors.index.json")
        weight_map = utils.PetrelHelper.load_json(index_file)["weight_map"]
        candidate_files = sorted({file_ for key, file_ in weight_map.items() if key.startswith("mtp.")})

        loaded_key_count = 0
        desc = f"pid {os.getpid()} Loading DeepSeek-V4 DSpark weights"
        for file_ in tqdm(candidate_files, total=len(candidate_files), desc=desc):
            weights = {}
            with safe_open(os.path.join(self.weight_dir_, file_), "pt", "cpu") as f:
                for key in f.keys():
                    if key.startswith("mtp."):
                        weights[key] = f.get_tensor(key)

            loaded_key_count += len(weights)
            self.pre_post_weight.load_hf_weights(weights)
            for layer in self.trans_layers_weight:
                layer.load_hf_weights(weights)
            del weights
            gc.collect()

        self.pre_post_weight.verify_load()
        for weight in self.trans_layers_weight:
            weight.verify_load()
        self._load_context_wkv_weights()
        logger.info("loaded DeepSeek-V4 DSpark weights: %d tensors", loaded_key_count)

    def _load_context_wkv_weights(self):
        for layer, dest in zip(self.trans_layers_weight, self.context_wkv_weight.mm_param_list):
            source = layer.wq_a_wkv_.mm_param_list[1]
            for name in ("weight", "weight_scale", "weight_zero_point"):
                dest_tensor = getattr(dest, name)
                if dest_tensor is not None:
                    dest_tensor.copy_(getattr(source, name))
            dest.load_ok[:] = source.load_ok
        assert self.context_wkv_weight.verify_load(), "Loading DSpark context WKV projection failed"

    def named_weights(self):
        return {**super().named_weights(), "context_wkv": self.context_wkv_weight}

    def _finalize_resident_weights(self):
        super()._finalize_resident_weights()
        assert self.context_wkv_weight.verify_load(), "Resident DSpark context WKV projection is incomplete"
