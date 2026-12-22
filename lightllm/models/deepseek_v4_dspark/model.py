import bisect
import gc
import os
from typing import Dict, List, Optional, Tuple

import torch
from safetensors import safe_open
from tqdm import tqdm

import lightllm.utils.petrel_helper as utils
from lightllm.common.basemodel import TpPartBaseModel
from lightllm.common.basemodel.batch_objs import ModelInput, ModelOutput
from lightllm.common.basemodel.layer_weights.meta_weights import ROWMMWeight
from lightllm.common.basemodel.triton_kernel.dynamic_mtp_utils import copy_and_pad_kv_commit_meta
from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel
from lightllm.models.deepseek_v4_dspark.infer_struct import (
    DeepseekV4DSparkInferStateInfo,
)
from lightllm.models.deepseek_v4_dspark.runtime_utils import DecodePerfCache, allow_cuda_sync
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

    @classmethod
    def normalize_model_config(cls, model_config: dict[str, object]) -> dict[str, object]:
        config = super().normalize_model_config(model_config)
        # draft 接在 main 的逻辑层之后；实际 checkpoint 权重使用 mtp.{stage_id} 前缀。
        config.setdefault("draft_layer_start_id", config["num_hidden_layers"])
        draft_layer_num = len(config["compress_ratios"]) - config["draft_layer_start_id"]
        assert draft_layer_num > 0
        assert config["compress_ratios"][-draft_layer_num:] == [0] * draft_layer_num
        assert len(config["dspark_target_layer_ids"]) == draft_layer_num
        config.update(num_hidden_layers=draft_layer_num, n_layer=draft_layer_num)

        # Aliases consumed by the shared block/Markov implementation.
        config["block_size"] = int(config["dspark_block_size"])
        config["mask_token_id"] = int(config["dspark_noise_token_id"])
        config["markov_rank"] = int(config["dspark_markov_rank"])
        config["markov_head_type"] = "vanilla"
        config["enable_confidence_head"] = True
        config["confidence_head_with_markov"] = True
        return config

    def _verify_params(self):
        super()._verify_params()
        assert not self.enable_tpsp_mix_mode, "DeepSeek-V4 DSpark draft model does not support TP-SP"
        checkpoint_block_size = int(self.config["dspark_block_size"])
        max_block = 15 if os.getenv("LIGHTLLM_DSPARK_ALLOW_EXTRAPOLATE_BLOCK", "0") == "1" else checkpoint_block_size
        assert 0 < self.args.mtp_step <= max_block, (
            f"DeepSeek-V4 DSpark requires --mtp_step in [1, {max_block}], " f"got {self.args.mtp_step}"
        )
        # The checkpoint block size is its maximum supported width. Runtime
        # allocation, indexing, and Markov decoding follow --mtp_step.
        self.config["block_size"] = self.args.mtp_step

    def _init_quant(self):
        super()._init_quant()
        draft_start = self.config.get("draft_layer_start_id", self.config["n_layer"])
        expert_quant_type = self.quant_cfg.get_quant_type(draft_start - 1, "fused_moe")
        for layer_idx in range(draft_start, len(self.config["compress_ratios"])):
            self.quant_cfg.quant_cfg[layer_idx]["fused_moe"] = expert_quant_type
        native_fp4_draft = os.getenv("LIGHTLLM_DSPARK_MOE_NATIVE_FP4", "0").strip() == "1"
        if native_fp4_draft:
            from lightllm.common.quantization.humming import HUMMING_FP4_QUANT_METHOD

            if expert_quant_type == HUMMING_FP4_QUANT_METHOD:
                logger.info(
                    "LIGHTLLM_DSPARK_MOE_NATIVE_FP4=1: keeping native Humming MXFP4 W4A8 MoE weights "
                    "(%s) for DSpark draft (skipping FP8 B128 upcast)",
                    expert_quant_type,
                )
        if os.getenv("LIGHTLLM_DSPARK_MOE_B128", "0") == "1" and not native_fp4_draft:
            run_mode = getattr(getattr(self, "args", None), "run_mode", "normal")
            enable_ep_moe = bool(getattr(getattr(self, "args", None), "enable_ep_moe", False))
            if run_mode != "prefill" and enable_ep_moe:
                from lightllm.common.quantization.deepgemm import HAS_DEEPGEMM
                from lightllm.common.quantization.humming import HUMMING_FP4_QUANT_METHOD, HUMMING_FP8_QUANT_METHOD
                from lightllm.common.quantization.w8a8 import (
                    FP8_MOE_B32_QUANT_METHOD,
                    STEP927_MXFP4_POW2_B128_MOE_QUANT_METHOD,
                    STEP927_POW2_B128_MOE_QUANT_METHOD,
                )
                from lightllm.utils.device_utils import is_sm90_gpu

                if HAS_DEEPGEMM and is_sm90_gpu():
                    upgraded = {
                        HUMMING_FP4_QUANT_METHOD: STEP927_MXFP4_POW2_B128_MOE_QUANT_METHOD,
                        HUMMING_FP8_QUANT_METHOD: STEP927_POW2_B128_MOE_QUANT_METHOD,
                        FP8_MOE_B32_QUANT_METHOD: STEP927_POW2_B128_MOE_QUANT_METHOD,
                    }.get(expert_quant_type)
                    if upgraded is not None:
                        expert_quant_type = upgraded
                        for layer_idx in range(draft_start, len(self.config["compress_ratios"])):
                            self.quant_cfg.quant_cfg[layer_idx]["fused_moe"] = expert_quant_type
                        logger.info(
                            "LIGHTLLM_DSPARK_MOE_B128=1: upgrading DSpark routed MoE weights "
                            "to %s on load (SM90 DeepGEMM + adaptive align=64)",
                            expert_quant_type,
                        )
        if os.getenv("LIGHTLLM_DSPARK_DENSE_B128", "0") == "1":
            quant_config = self.config.get("quantization_config") or {}
            from lightllm.common.quantization.deepgemm import HAS_DEEPGEMM

            if (
                HAS_DEEPGEMM
                and quant_config.get("quant_method") == "fp8"
                and quant_config.get("weight_block_size") == [32, 32]
            ):
                self.quant_cfg.quant_type = "fp8w8a8-b128-deepgemm"
                for layer_idx in range(draft_start, len(self.config["compress_ratios"])):
                    if self.quant_cfg.quant_cfg[layer_idx].get("wq_a") == "fp8w8a8-b32-humming":
                        del self.quant_cfg.quant_cfg[layer_idx]["wq_a"]
                logger.info(
                    "LIGHTLLM_DSPARK_DENSE_B128=1: upgrading DSpark 32x32 FP8 dense weights "
                    "to fp8w8a8-b128-deepgemm on load (keeping fused_moe=%s)",
                    expert_quant_type,
                )

    def _init_weights(self, start_layer_index=None):
        self.pre_post_weight = self.pre_and_post_weight_class(
            self.data_type,
            network_config=self.config,
            quant_cfg=self.quant_cfg,
        )
        self.pre_post_weight.wte_weight_ = self.main_model.pre_post_weight.wte_weight_
        self.pre_post_weight.lm_head_weight_ = self.main_model.pre_post_weight.lm_head_weight_
        first_layer = self.config["draft_layer_start_id"]
        self.trans_layers_weight = [
            self.transformer_weight_class(
                first_layer + stage_id,
                self.data_type,
                network_config=self.config,
                quant_cfg=self.quant_cfg,
            )
            for stage_id in range(self.config["n_layer"])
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
        first_layer = self.config["draft_layer_start_id"]
        self.layers_infer = [
            self.transformer_layer_infer_class(first_layer + stage_id, network_config=self.config)
            for stage_id in range(self.config["n_layer"])
        ]

    def _init_custom(self):
        self._freqs_cis_sliding = self.main_model._freqs_cis_sliding
        self._freqs_cis_compress = self.main_model._freqs_cis_compress
        self._cos_cached_sliding = self.main_model._cos_cached_sliding
        self._sin_cached_sliding = self.main_model._sin_cached_sliding
        self._cos_cached_compress = self.main_model._cos_cached_compress
        self._sin_cached_compress = self.main_model._sin_cached_compress
        self.dsv4_workspace = self.main_model.dsv4_workspace
        self.block_size = int(self.config["block_size"])
        self.mask_token_id = self.config["dspark_noise_token_id"]
        for layer in self.layers_infer:
            layer.freqs_cis = self._freqs_cis_sliding
            layer.cos_compress_table = self._cos_cached_compress
            layer.sin_compress_table = self._sin_cached_compress
        self.layers_infer[0].context_wkv_weight = self.context_wkv_weight
        if getattr(self.args, "enable_ep_moe", False) and self.trans_layers_weight:
            from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe_ep.fp4_mega import (
                use_sm100_mega_moe,
            )
            from lightllm.distributed.communication_op import dist_group_manager

            experts = getattr(self.trans_layers_weight[0], "experts", None)
            if use_sm100_mega_moe(getattr(experts, "quant_method", None)):
                dist_group_manager.get_or_create_mega_moe_buffer(
                    num_experts=int(self.config["n_routed_experts"]),
                    num_topk=int(self.config["num_experts_per_tok"]),
                    hidden=int(self.config["hidden_size"]),
                    moe_intermediate_size=int(self.config["moe_intermediate_size"]),
                )

    def _prefill(self, model_input: ModelInput) -> ModelOutput:
        if model_input.mtp_draft_input_hiddens is None:
            return super()._prefill(model_input)
        return self._commit_kv(model_input)

    def _decode(self, model_input: ModelInput) -> ModelOutput:
        if model_input.mtp_draft_input_hiddens is None:
            return super()._decode(model_input)
        return self._commit_kv(model_input)

    def _create_kv_commit_inferstate(
        self,
        *,
        batch_size: int,
        b_req_idx: torch.Tensor,
        b_seq_len: torch.Tensor,
        mtp_draft_input_hiddens: torch.Tensor,
    ) -> DeepseekV4DSparkInferStateInfo:
        """Build minimal decode infer state for KV-only commit, skipping unused KV-index gathers."""
        infer_state = self.infer_state_class()
        infer_state.is_prefill = False
        infer_state.is_draft_model = self.is_mtp_draft_model
        infer_state.att_state_role = self.att_state_role
        infer_state.batch_size = batch_size
        infer_state.b_req_idx = b_req_idx
        infer_state.b_seq_len = b_seq_len
        infer_state.req_manager = self.req_manager
        infer_state.att_state_manager = self.att_state_manager
        infer_state.mtp_draft_input_hiddens = mtp_draft_input_hiddens
        infer_state.decode_att_state = self.decode_att_backend.create_att_decode_state(infer_state=infer_state)
        return infer_state

    def _run_kv_commit_body(self, infer_state: DeepseekV4DSparkInferStateInfo) -> torch.Tensor:
        infer_state.init_kv_commit_state(self)
        hidden = self.pre_infer.context_forward(None, infer_state, self.pre_post_weight)
        for layer, layer_weight in zip(self.layers_infer, self.trans_layers_weight):
            hidden = layer.context_forward(hidden, infer_state, layer_weight)
        return hidden

    def _commit_kv_eager(self, model_input: ModelInput) -> ModelOutput:
        if model_input.is_prefill:
            infer_state = self._create_inferstate(model_input)
        else:
            infer_state = self._create_kv_commit_inferstate(
                batch_size=model_input.batch_size,
                b_req_idx=model_input.b_req_idx,
                b_seq_len=model_input.b_seq_len,
                mtp_draft_input_hiddens=model_input.mtp_draft_input_hiddens,
            )
        hidden = self._run_kv_commit_body(infer_state)
        return ModelOutput(logits=hidden.new_empty((model_input.batch_size, 1)))

    def _replay_kv_commit_graph(self, model_input: ModelInput) -> ModelOutput:
        batch_size = int(model_input.batch_size)
        idx = bisect.bisect_left(self._kv_commit_graph_batch_sizes, batch_size)
        padded_batch_size = self._kv_commit_graph_batch_sizes[idx]
        static_req_idx, static_seq_len, static_hiddens = self._kv_commit_static_inputs
        copy_and_pad_kv_commit_meta(
            src_req_idx=model_input.b_req_idx,
            src_seq_len=model_input.b_seq_len,
            dst_req_idx=static_req_idx,
            dst_seq_len=static_seq_len,
            live_rows=batch_size,
            padded_rows=padded_batch_size,
            hold_req_id=self.req_manager.HOLD_REQUEST_ID,
        )
        static_hiddens[:batch_size].copy_(model_input.mtp_draft_input_hiddens, non_blocking=True)
        self._kv_commit_graphs[padded_batch_size].replay()
        return ModelOutput(logits=model_input.mtp_draft_input_hiddens.new_empty((batch_size, 1)))

    def _commit_kv(self, model_input: ModelInput) -> ModelOutput:
        # KV-only commits have no collectives. Empty DP ranks only participate
        # in the subsequent full draft proposal, through the ordinary padding.
        if model_input.input_ids.numel() == 0:
            return ModelOutput(logits=model_input.mtp_draft_input_hiddens.new_empty((0, 1)))

        assert model_input.mtp_draft_input_hiddens.shape[0] == model_input.input_ids.numel()
        kv_graphs = getattr(self, "_kv_commit_graphs", None)
        if (
            not model_input.is_prefill
            and kv_graphs
            and model_input.batch_size <= self._kv_commit_graph_batch_sizes[-1]
        ):
            return self._replay_kv_commit_graph(model_input)
        return self._commit_kv_eager(model_input)

    def _gen_special_model_input(self, token_num: int):
        assert token_num % self.block_size == 0
        return {
            "mtp_draft_input_hiddens": None,
        }

    def _capture_kv_commit_cudagraphs(self, batch_sizes: List[int]) -> None:
        if not batch_sizes or self.graph is None:
            return
        max_batch_size = int(batch_sizes[-1])
        in_dim = self.pre_post_weight.main_proj_weight_.in_dim
        static_req_idx = torch.full((max_batch_size,), self.req_manager.HOLD_REQUEST_ID, dtype=torch.int32, device="cuda")
        static_seq_len = torch.full((max_batch_size,), 2, dtype=torch.int32, device="cuda")
        static_hiddens = torch.zeros((max_batch_size, in_dim), dtype=self.data_type, device="cuda")
        self._kv_commit_static_inputs: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
            static_req_idx,
            static_seq_len,
            static_hiddens,
        )
        self._kv_commit_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self._kv_commit_graph_batch_sizes: List[int] = sorted(int(b) for b in batch_sizes)

        with allow_cuda_sync():
            for batch_size in reversed(self._kv_commit_graph_batch_sizes):
                req_view = static_req_idx[:batch_size]
                seq_view = static_seq_len[:batch_size]
                hid_view = static_hiddens[:batch_size]

                warmup_state = self._create_kv_commit_inferstate(
                    batch_size=batch_size,
                    b_req_idx=req_view,
                    b_seq_len=seq_view,
                    mtp_draft_input_hiddens=hid_view,
                )
                torch.cuda.synchronize()
                self._run_kv_commit_body(warmup_state)
                torch.cuda.synchronize()

                graph_obj = torch.cuda.CUDAGraph()
                capture_state = self._create_kv_commit_inferstate(
                    batch_size=batch_size,
                    b_req_idx=req_view,
                    b_seq_len=seq_view,
                    mtp_draft_input_hiddens=hid_view,
                )
                with self.graph.torch_memory_saver.cuda_graph(graph_obj, pool=self.graph.mempool):
                    self._run_kv_commit_body(capture_state)
                graph_obj.replay()
                self._kv_commit_graphs[batch_size] = graph_obj
            torch.cuda.synchronize()
        logger.info(
            "Captured DSpark decode KV-only commit CUDA graphs for batch_sizes=%s", self._kv_commit_graph_batch_sizes
        )

    def _init_cudagraph(self):
        super()._init_cudagraph()
        self.kv_commit_infer_cost_ms_by_batch_size = {}
        self._kv_commit_graphs = {}
        self._kv_commit_graph_batch_sizes = []
        self._kv_commit_static_inputs = None

        target_graph = self.main_model.graph
        if target_graph is None:
            return

        enable_kv_commit_graph = (
            self.graph is not None
            and not self.args.enable_decode_microbatch_overlap
            and os.getenv("LIGHTLLM_DSPARK_KV_COMMIT_CUDAGRAPH", "1") != "0"
        )
        if enable_kv_commit_graph:
            self._capture_kv_commit_cudagraphs(list(target_graph.cuda_graph_batch_sizes))

        if not self.args.mtp_dynamic_verify:
            return

        cost_batch_sizes = sorted(target_graph.infer_cost_ms_by_batch_size)
        if not cost_batch_sizes:
            return

        perf_cache = DecodePerfCache(
            cache_kind="dspark_kv_commit_graph" if enable_kv_commit_graph else "dspark_kv_commit_eager",
            model_id=str(getattr(self, "weight_dir_", "")),
            batch_sizes=cost_batch_sizes,
            parallel_config={
                "dp": int(getattr(self.args, "dp", 1)),
                "tp": int(getattr(self.args, "tp", 1)),
                "enable_ep_moe": bool(getattr(self.args, "enable_ep_moe", False)),
                "mtp_step": int(getattr(self.args, "mtp_step", 0)),
            },
        )
        cached_costs = perf_cache.load()
        if cached_costs is not None:
            self.kv_commit_infer_cost_ms_by_batch_size = cached_costs
            logger.info("DSpark KV-only commit costs (ms, cached): %s", self.kv_commit_infer_cost_ms_by_batch_size)
            return

        with allow_cuda_sync():
            for batch_size in cost_batch_sizes:
                if enable_kv_commit_graph and batch_size in self._kv_commit_graphs:
                    graph_obj = self._kv_commit_graphs[batch_size]
                    graph_obj.replay()
                    torch.distributed.barrier()
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    graph_obj.replay()
                    end.record()
                    end.synchronize()
                else:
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
                            (batch_size, self.pre_post_weight.main_proj_weight_.in_dim),
                            dtype=self.data_type,
                            device="cuda",
                        ),
                    )
                    self._commit_kv_eager(model_input)
                    torch.distributed.barrier()
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    self._commit_kv_eager(model_input)
                    end.record()
                    end.synchronize()
                cost = torch.tensor([start.elapsed_time(end)], dtype=torch.float32, device="cuda")
                torch.distributed.all_reduce(cost, op=torch.distributed.ReduceOp.MIN)
                self.kv_commit_infer_cost_ms_by_batch_size[batch_size] = float(cost.item())
        perf_cache.save(self.kv_commit_infer_cost_ms_by_batch_size)
        logger.info("DSpark KV-only commit costs (ms): %s", self.kv_commit_infer_cost_ms_by_batch_size)

    def get_mtp_kv_commit_infer_costs(self):
        return self.kv_commit_infer_cost_ms_by_batch_size

    def _autotune_warmup(self):
        return

    @torch.no_grad()
    def _kernel_warmup(self):
        super()._kernel_warmup()
        if self.args.run_mode != "prefill":
            return
        torch.distributed.barrier()
        lengths = self.main_model.autotune_lengths()
        allocator = self.att_state_manager.full_att_allocator
        for input_len in lengths:
            page_size = allocator.page_size
            mem_indexes = None
            req_index = None
            gpu_dirty = False
            gpu_drained = True
            try:
                mem_indexes = allocator.alloc((input_len + page_size - 1) // page_size * page_size)
                req_index = self.req_manager.alloc()
                gpu_dirty = True
                gpu_drained = False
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
                gpu_drained = True
                del model_input
            finally:
                # Drain any enqueued GPU writes (including req_to_token_indexs) before releasing slots.
                if gpu_dirty and not gpu_drained:
                    try:
                        torch.cuda.synchronize()
                        gpu_drained = True
                    except Exception:
                        gpu_drained = False
                if gpu_drained:
                    if req_index is not None:
                        self.req_manager.free([req_index])
                    if mem_indexes is not None:
                        allocator.free(mem_indexes)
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
