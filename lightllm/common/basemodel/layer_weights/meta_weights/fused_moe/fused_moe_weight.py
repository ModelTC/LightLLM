import os
import torch
import threading
from typing import Dict, Any, Optional, Tuple, List
from lightllm.common.basemodel.layer_weights.meta_weights.base_weight import BaseWeightTpl
from lightllm.common.quantization.quantize_method import WeightPack
from lightllm.common.basemodel.layer_weights.meta_weights.mm_weight.mm_slicer import (
    get_row_slice_mixin,
    get_col_slice_mixin,
    SliceMixinTpl,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.impl import (
    FuseMoeDeepGEMM,
    create_fuse_moe_impl,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.expert_parallel_state import (
    EPLBState,
    ExpertParallelState,
    is_eplb_model_init_disabled,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.eplb_placement import (
    build_initial_redundant_expert_ids,
    build_logical_to_physical_map,
)
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.static_decode_eplb import (
    PLACEMENT_MODE_FULL_PERMUTATION,
    build_full_permutation_logical_to_physical_map,
    get_decode_static_eplb_path,
    is_decode_static_eplb_enabled,
    load_static_decode_eplb_layer_spec,
)
from lightllm.common.basemodel.moe_route_info_manager import get_moe_capture_callback
from lightllm.common.quantization.quantize_method import QuantizationMethod
from lightllm.utils.envs_utils import get_env_start_args, get_prefill_eplb_step_interval
from lightllm.utils.dist_utils import get_global_world_size, get_global_rank, get_node_world_size
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

STATIC_PREFILL_EPLB_ENV = "LIGHTLLM_PREFILL_STATIC_EPLB_PATH"


def get_prefill_static_eplb_path() -> str:
    return os.environ.get(STATIC_PREFILL_EPLB_ENV, "").strip()


def is_prefill_static_eplb_enabled(args: Any) -> bool:
    """Return True when static full-permutation R=0 Prefill EPLB is explicitly enabled."""
    path = get_prefill_static_eplb_path()
    if not path:
        return False
    run_mode = getattr(args, "run_mode", None)
    if run_mode not in ("prefill", "normal"):
        return False
    if getattr(args, "enable_prefill_eplb", False):
        raise ValueError(f"{STATIC_PREFILL_EPLB_ENV} cannot be combined with --enable_prefill_eplb")
    if run_mode == "normal" and get_decode_static_eplb_path():
        raise ValueError(
            f"{STATIC_PREFILL_EPLB_ENV} cannot be combined with LIGHTLLM_DECODE_STATIC_EPLB_PATH in run_mode='normal'"
        )
    if not getattr(args, "enable_ep_moe", False):
        raise ValueError(f"{STATIC_PREFILL_EPLB_ENV} requires --enable_ep_moe")
    if getattr(args, "ep_moe_backend", None) == "triton":
        raise ValueError(f"--ep_moe_backend triton does not support {STATIC_PREFILL_EPLB_ENV}")
    return True


class FusedMoeWeight(BaseWeightTpl):
    def __init__(
        self,
        gate_proj_name: str,
        down_proj_name: str,
        up_proj_name: str,
        e_score_correction_bias_name: str,
        weight_prefix: str,
        n_routed_experts: int,
        hidden_size: int,
        moe_intermediate_size: int,
        data_type: torch.dtype,
        quant_method: QuantizationMethod = None,
        num_fused_shared_experts: int = 0,
        layer_num: int = 0,
        network_config: Dict[str, Any] = None,
        per_expert_scale_name: str = "",
    ) -> None:
        super().__init__(data_type=data_type)
        self.w1_weight_name = gate_proj_name
        self.w2_weight_name = down_proj_name
        self.w3_weight_name = up_proj_name
        self.e_score_correction_bias_name = e_score_correction_bias_name
        # gemma4 的专家计算出的值都需要一个 scale 值，每个专家有自己独立的scale参数
        # per_expert_scale_name 是专家的scale参数权重的名称， 为 "" 表示没有专家独立的scale参数
        self.per_expert_scale_name = per_expert_scale_name
        self.weight_prefix = weight_prefix
        self.layer_num_ = layer_num
        self.global_rank_ = get_global_rank()
        self.global_world_size = get_global_world_size()
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.quant_method = quant_method
        assert num_fused_shared_experts in [0, 1], "num_fused_shared_experts can only support 0 or 1 now."
        args = get_env_start_args()
        self.enable_ep_moe = args.enable_ep_moe
        self.n_routed_experts = n_routed_experts
        self.num_fused_shared_experts = num_fused_shared_experts
        self._init_config(network_config)
        self._init_expert_parallel_state()
        self._init_weight_partition()
        self.fuse_moe_impl = create_fuse_moe_impl(
            n_routed_experts=self.n_routed_experts,
            num_fused_shared_experts=self.num_fused_shared_experts,
            routed_scaling_factor=self.routed_scaling_factor,
            quant_method=self.quant_method,
            expert_parallel_state=self.expert_parallel_state,
            layer_index=self.layer_num_,
            ep_moe_backend=getattr(args, "ep_moe_backend", "auto"),
        )
        self.lock = threading.Lock()
        self._moe_weight_finalized = False
        self._create_weight()

    def _init_config(self, network_config: Dict[str, Any]):
        self.n_group = network_config.get("n_group", 0)
        self.use_grouped_topk = self.n_group > 0
        self.norm_topk_prob = network_config.get("norm_topk_prob", False)
        self.topk_group = network_config.get("topk_group", 0)
        self.num_experts_per_tok = network_config["num_experts_per_tok"]
        self.routed_scaling_factor = network_config.get("routed_scaling_factor", 1.0)
        self.scoring_func = network_config.get("scoring_func", "softmax")

    def _init_expert_parallel_state(self):
        args = get_env_start_args()
        self.expert_parallel_state: Optional[ExpertParallelState] = None
        # Initial placement metadata is used only while loading checkpoint rows.
        self._initial_redundant_expert_ids = []
        self._initial_redundant_expert_idx_to_local_idx = {}
        self._static_full_permutation_expert_ids: Optional[List[int]] = None
        eplb = None
        eplb_allowed = not is_eplb_model_init_disabled()
        # Resolve static EPLB flags & conflicts BEFORE entering the online-EPLB branch so
        # conflicting env + CLI combinations always fail fast.
        prefill_static_eplb = eplb_allowed and is_prefill_static_eplb_enabled(args)
        decode_static_eplb = eplb_allowed and is_decode_static_eplb_enabled(args)
        if getattr(args, "enable_prefill_eplb", False) and eplb_allowed:
            num_redundant_experts_per_rank = args.eplb_num_redundant_experts_per_rank
            all_initial_ids = build_initial_redundant_expert_ids(
                self.n_routed_experts,
                self.global_world_size,
                num_redundant_experts_per_rank,
            )
            self._initial_redundant_expert_ids = all_initial_ids[self.global_rank_].tolist()
            logical_to_physical, logical_replica_count = build_logical_to_physical_map(
                all_initial_ids,
                self.n_routed_experts,
                source_rank=self.global_rank_,
                node_world_size=get_node_world_size(),
            )
            eplb = EPLBState(
                num_redundant_experts_per_rank=num_redundant_experts_per_rank,
                initial_redundant_expert_ids_by_rank=all_initial_ids,
                logical_to_physical_map=logical_to_physical.cuda(),
                logical_replica_count=logical_replica_count.cuda(),
                route_counter=torch.zeros(
                    (2 * get_prefill_eplb_step_interval(), self.n_routed_experts),
                    dtype=torch.int64,
                    device="cuda",
                ),
            )
        elif prefill_static_eplb:
            static_path = get_prefill_static_eplb_path()
            placement_mode, layer_placement = load_static_decode_eplb_layer_spec(
                static_path,
                layer_num=self.layer_num_,
                num_logical_experts=self.n_routed_experts,
                world_size=self.global_world_size,
            )
            if placement_mode != PLACEMENT_MODE_FULL_PERMUTATION:
                raise ValueError(
                    f"{STATIC_PREFILL_EPLB_ENV} requires placement_mode={PLACEMENT_MODE_FULL_PERMUTATION!r} "
                    f"with R=0, got placement_mode={placement_mode!r} in {static_path}"
                )
            num_primary_experts_per_rank = self.n_routed_experts // self.global_world_size
            num_redundant_experts_per_rank = int(layer_placement.shape[1]) - num_primary_experts_per_rank
            if num_redundant_experts_per_rank != 0:
                raise ValueError(
                    f"{STATIC_PREFILL_EPLB_ENV} requires R=0 (slots_per_rank={num_primary_experts_per_rank}, "
                    f"zero extra HBM slots), got R={num_redundant_experts_per_rank} in {static_path}"
                )
            self._static_full_permutation_expert_ids = layer_placement[self.global_rank_].tolist()
            self._initial_redundant_expert_ids = []
            logical_to_physical, logical_replica_count = build_full_permutation_logical_to_physical_map(
                layer_placement,
                self.n_routed_experts,
                source_rank=self.global_rank_,
                node_world_size=get_node_world_size(),
            )
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            # Keep enable_decode=True because weights are permanently permuted across ranks:
            # any decode-style forward (e.g. warmup or run_mode='normal') must also route
            # through logical_to_physical_map with recording=False and R=0.
            eplb = EPLBState(
                num_redundant_experts_per_rank=0,
                initial_redundant_expert_ids_by_rank=layer_placement,
                logical_to_physical_map=logical_to_physical.to(device=device),
                logical_replica_count=logical_replica_count.to(device=device),
                route_counter=torch.zeros(
                    (1, self.n_routed_experts),
                    dtype=torch.int64,
                    device=device,
                ),
                recording=False,
                enable_decode=True,
            )
            if self.global_rank_ == 0 and self.layer_num_ == 0:
                logger.info(
                    "Static full-permutation R=0 prefill EPLB enabled: path=%s "
                    "num_logical_experts=%d world_size=%d slots_per_rank=%d",
                    static_path,
                    self.n_routed_experts,
                    self.global_world_size,
                    num_primary_experts_per_rank,
                )
        elif decode_static_eplb:
            placement_mode, layer_placement = load_static_decode_eplb_layer_spec(
                get_decode_static_eplb_path(),
                layer_num=self.layer_num_,
                num_logical_experts=self.n_routed_experts,
                world_size=self.global_world_size,
            )
            if placement_mode == PLACEMENT_MODE_FULL_PERMUTATION:
                num_primary_experts_per_rank = self.n_routed_experts // self.global_world_size
                num_redundant_experts_per_rank = int(layer_placement.shape[1]) - num_primary_experts_per_rank
                self._static_full_permutation_expert_ids = layer_placement[self.global_rank_].tolist()
                self._initial_redundant_expert_ids = []
                logical_to_physical, logical_replica_count = build_full_permutation_logical_to_physical_map(
                    layer_placement,
                    self.n_routed_experts,
                    source_rank=self.global_rank_,
                    node_world_size=get_node_world_size(),
                )
            else:
                num_redundant_experts_per_rank = int(layer_placement.shape[1])
                self._initial_redundant_expert_ids = layer_placement[self.global_rank_].tolist()
                logical_to_physical, logical_replica_count = build_logical_to_physical_map(
                    layer_placement,
                    self.n_routed_experts,
                    source_rank=self.global_rank_,
                    node_world_size=get_node_world_size(),
                )
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            eplb = EPLBState(
                num_redundant_experts_per_rank=num_redundant_experts_per_rank,
                initial_redundant_expert_ids_by_rank=layer_placement,
                logical_to_physical_map=logical_to_physical.to(device=device),
                logical_replica_count=logical_replica_count.to(device=device),
                route_counter=torch.zeros(
                    (1, self.n_routed_experts),
                    dtype=torch.int64,
                    device=device,
                ),
                recording=False,
                enable_decode=True,
            )
        if self.enable_ep_moe:
            self.expert_parallel_state = ExpertParallelState(
                num_logical_experts=self.n_routed_experts,
                world_size=self.global_world_size,
                eplb=eplb,
            )

    def _init_weight_partition(self):
        if self.enable_ep_moe:
            self.tp_rank_ = 0
            self.tp_world_size_ = 1
        self.row_slicer = get_row_slice_mixin(
            self.quant_method.method_name, tp_rank=self.tp_rank_, tp_world_size=self.tp_world_size_
        )
        self.col_slicer = get_col_slice_mixin(
            self.quant_method.method_name, tp_rank=self.tp_rank_, tp_world_size=self.tp_world_size_
        )
        self.local_n_routed_experts = self.n_routed_experts + self.num_fused_shared_experts
        self.split_inter_size = self.moe_intermediate_size // self.tp_world_size_
        if self.enable_ep_moe:
            assert self.num_fused_shared_experts == 0, "num_fused_shared_experts must be 0 when enable_ep_moe"
            eplb = self.expert_parallel_state.eplb
            num_redundant_experts_per_rank = 0 if eplb is None else eplb.num_redundant_experts_per_rank
            if self._static_full_permutation_expert_ids is not None:
                self.local_n_routed_experts = len(self._static_full_permutation_expert_ids)
                self.expert_idx_to_local_idx = {
                    expert_idx: local_idx
                    for local_idx, expert_idx in enumerate(self._static_full_permutation_expert_ids)
                }
                self._initial_redundant_expert_idx_to_local_idx = {}
            else:
                logger.debug(
                    f"global_rank {self.global_rank_} layerindex {self.layer_num_} "
                    f"initial_redundant_expert_ids: {self._initial_redundant_expert_ids}"
                )
                num_primary_experts_per_rank = self.expert_parallel_state.num_primary_experts_per_rank
                self.local_n_routed_experts = num_primary_experts_per_rank + num_redundant_experts_per_rank
                start_expert_id = self.global_rank_ * num_primary_experts_per_rank
                self.expert_idx_to_local_idx = {
                    expert_idx: expert_idx - start_expert_id
                    for expert_idx in range(start_expert_id, start_expert_id + num_primary_experts_per_rank)
                }
                self._initial_redundant_expert_idx_to_local_idx = {
                    redundant_expert_idx: num_primary_experts_per_rank + i
                    for (i, redundant_expert_idx) in enumerate(self._initial_redundant_expert_ids)
                }
        else:
            self.local_expert_ids = list(range(self.n_routed_experts + self.num_fused_shared_experts))
            self.expert_idx_to_local_idx = {expert_idx: i for (i, expert_idx) in enumerate(self.local_expert_ids)}

    # ==================== Prefill / Decode 公共接口 ====================

    def experts(
        self,
        input_tensor: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        renormalize: bool,
        use_grouped_topk: bool,
        topk_group: int,
        num_expert_group: int,
        is_prefill: bool,
        infer_state=None,
        shared_expert_gate: Optional[torch.Tensor] = None,
        alpha: Optional[float] = None,
        limit: Optional[float] = None,
        clamp_up_add_one: bool = True,
    ) -> torch.Tensor:
        assert is_prefill is not None, "is_prefill must be explicitly specified for fused MoE execution"
        # Captures MoE topk expert ids for routed-experts metadata when enabled.
        moe_capture_callback = get_moe_capture_callback(infer_state, self.layer_num_)
        return self.fuse_moe_impl(
            input_tensor=input_tensor,
            router_logits=router_logits,
            w13=self.w13,
            w2=self.w2,
            correction_bias=self.e_score_correction_bias,
            scoring_func=self.scoring_func,
            top_k=top_k,
            renormalize=renormalize,
            use_grouped_topk=use_grouped_topk,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            is_prefill=is_prefill,
            moe_capture_callback=moe_capture_callback,
            per_expert_scale=self.per_expert_scale,
            shared_expert_gate=shared_expert_gate,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
        )

    def select_experts(
        self,
        input_tensor: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        renormalize: bool,
        use_grouped_topk: bool,
        topk_group: int,
        num_expert_group: int,
        is_prefill: bool,
        infer_state=None,
        shared_expert_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Select experts via the backend's routing implementation (including EPLB mapping when active).

        Returns ``(topk_weights, topk_ids, logical_topk_ids)`` where ``topk_ids`` are already
        in the backend's physical execution ID space on EP+EPLB paths, and ``logical_topk_ids``
        is preserved whenever MoE route capture is enabled.
        """
        assert is_prefill is not None, "is_prefill must be explicitly specified for fused MoE execution"
        preserve_logical_ids = get_moe_capture_callback(infer_state, self.layer_num_) is not None
        if isinstance(self.fuse_moe_impl, FuseMoeDeepGEMM):
            topk_weights, topk_ids, origin_topk_ids = self.fuse_moe_impl._select_experts(
                input_tensor=input_tensor,
                router_logits=router_logits,
                correction_bias=self.e_score_correction_bias,
                top_k=top_k,
                renormalize=renormalize,
                use_grouped_topk=use_grouped_topk,
                topk_group=topk_group,
                num_expert_group=num_expert_group,
                scoring_func=self.scoring_func,
                per_expert_scale=self.per_expert_scale,
                shared_expert_gate=shared_expert_gate,
                is_prefill=is_prefill,
                preserve_logical_ids=preserve_logical_ids,
            )
            return topk_weights, topk_ids, (origin_topk_ids if preserve_logical_ids else None)
        topk_weights, topk_ids = self.fuse_moe_impl._select_experts(
            input_tensor=input_tensor,
            router_logits=router_logits,
            correction_bias=self.e_score_correction_bias,
            top_k=top_k,
            renormalize=renormalize,
            use_grouped_topk=use_grouped_topk,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            scoring_func=self.scoring_func,
            per_expert_scale=self.per_expert_scale,
        )
        return topk_weights, topk_ids, (topk_ids if preserve_logical_ids else None)

    def experts_with_topk(
        self,
        input_tensor: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_prefill: bool,
        infer_state=None,
        alpha: Optional[float] = None,
        limit: Optional[float] = None,
        clamp_up_add_one: bool = True,
        shared_expert_func=None,
        logical_topk_ids: Optional[torch.Tensor] = None,
        *,
        shared_expert_dispatch_func=None,
        shared_expert_combine_func=None,
        topk_ids_are_physical: bool = True,
    ) -> torch.Tensor:
        """执行外部已经选好的 top-k。

        Contract:
        - By default (``topk_ids_are_physical=True``), EP+EPLB callers are expected to pass
          ``topk_ids`` already mapped to physical execution IDs (e.g. from ``select_experts()``
          or ``deepseek_v4_eplb_topk``), plus ``logical_topk_ids`` when route capture is enabled.
        - Callers passing unmapped logical IDs on an EP+EPLB path must pass
          ``topk_ids_are_physical=False`` so logical-to-physical mapping (and EPLB load recording)
          is applied without mutating ``topk_ids`` or double-mapping pre-mapped callers.
        """
        assert is_prefill is not None, "is_prefill must be explicitly specified for fused MoE execution"
        moe_capture_callback = get_moe_capture_callback(infer_state, self.layer_num_)
        if moe_capture_callback is not None:
            moe_capture_callback(logical_topk_ids if logical_topk_ids is not None else topk_ids)
        prepare_kwargs = {}
        if not topk_ids_are_physical and isinstance(self.fuse_moe_impl, FuseMoeDeepGEMM):
            prepare_kwargs["topk_ids_are_physical"] = False
        topk_weights, topk_ids = self.fuse_moe_impl._prepare_expert_execution(
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            is_prefill=is_prefill,
            **prepare_kwargs,
        )
        # The shared-expert callback is only implemented on the DeepGEMM path.
        split_kwargs = {}
        if shared_expert_dispatch_func is not None or shared_expert_combine_func is not None:
            split_kwargs["shared_expert_dispatch_func"] = shared_expert_dispatch_func
            split_kwargs["shared_expert_combine_func"] = shared_expert_combine_func
        return self.fuse_moe_impl._fused_experts(
            input_tensor=input_tensor,
            w13=self.w13,
            w2=self.w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            is_prefill=is_prefill,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
            shared_expert_func=shared_expert_func,
            **split_kwargs,
        )

    def select_experts_and_quant_input(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ):
        assert self.enable_ep_moe, "select_experts_and_quant_input is only supported when enable_ep_moe is True"
        return self.fuse_moe_impl.select_experts_and_quant_input(
            hidden_states=hidden_states,
            router_logits=router_logits,
            e_score_correction_bias=self.e_score_correction_bias,
            w13=self.w13,
            use_grouped_topk=self.use_grouped_topk,
            num_experts_per_tok=self.num_experts_per_tok,
            norm_topk_prob=self.norm_topk_prob,
            topk_group=self.topk_group,
            n_group=self.n_group,
            scoring_func=self.scoring_func,
        )

    def quantize_dispatch_input(self, hidden_states: torch.Tensor):
        assert self.enable_ep_moe, "quantize_dispatch_input is only supported when enable_ep_moe is True"
        return self.fuse_moe_impl.quantize_dispatch_input(hidden_states=hidden_states, w13=self.w13)

    # ==================== Decode 接口 ====================

    def decode_dispatch(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ):
        assert self.enable_ep_moe, "decode_dispatch requires enable_ep_moe"
        return self.fuse_moe_impl.decode_dispatch(
            hidden_states=hidden_states,
            router_logits=router_logits,
            e_score_correction_bias=self.e_score_correction_bias,
            w13=self.w13,
            use_grouped_topk=self.use_grouped_topk,
            num_experts_per_tok=self.num_experts_per_tok,
            norm_topk_prob=self.norm_topk_prob,
            topk_group=self.topk_group,
            n_group=self.n_group,
            scoring_func=self.scoring_func,
        )

    def decode_dispatch_with_topk(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        assert self.enable_ep_moe, "decode_dispatch_with_topk requires enable_ep_moe"
        return self.fuse_moe_impl.decode_dispatch_with_topk(
            hidden_states=hidden_states,
            w13=self.w13,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
        )

    def decode_masked_group_gemm(
        self,
        recv_x: Tuple[torch.Tensor],
        ep_handle: Any,
        dtype: torch.dtype,
        expected_m: int,
        alpha: Optional[float] = None,
        limit: Optional[float] = None,
        clamp_up_add_one: bool = True,
    ):
        assert self.enable_ep_moe, "decode_masked_group_gemm is only supported when enable_ep_moe is True"
        return self.fuse_moe_impl.decode_masked_group_gemm(
            recv_x=recv_x,
            w13=self.w13,
            w2=self.w2,
            ep_handle=ep_handle,
            dtype=dtype,
            expected_m=expected_m,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
        )

    def decode_combine(
        self,
        expert_output: torch.Tensor,
        ep_handle: Any,
        recv_topk_weights: torch.Tensor,
    ):
        assert self.enable_ep_moe, "decode_combine is only supported when enable_ep_moe is True"
        return self.fuse_moe_impl.decode_combine(
            expert_output=expert_output,
            ep_handle=ep_handle,
            recv_topk_weights=recv_topk_weights,
        )

    # ==================== Prefill 接口 ====================

    def prefill_dispatch(
        self,
        qinput_tensor: Tuple[torch.Tensor],
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        overlap_event: Optional[Any] = None,
    ):
        assert self.enable_ep_moe, "prefill_dispatch is only supported when enable_ep_moe is True"
        return self.fuse_moe_impl.prefill_dispatch(
            qinput_tensor=qinput_tensor,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            overlap_event=overlap_event,
        )

    def prefilled_group_gemm(
        self,
        num_recv_tokens_per_expert_list,
        num_unaligned_recv_tokens_per_expert: torch.Tensor,
        recv_src_metadata: torch.Tensor,
        recv_x: Tuple[torch.Tensor],
        recv_topk_idx: torch.Tensor,
        recv_topk_weights: torch.Tensor,
        hidden_dtype=torch.bfloat16,
        alpha: Optional[float] = None,
        limit: Optional[float] = None,
        clamp_up_add_one: bool = True,
    ):
        assert self.enable_ep_moe, "prefilled_group_gemm is only supported when enable_ep_moe is True"
        return self.fuse_moe_impl.prefilled_group_gemm(
            num_recv_tokens_per_expert_list=num_recv_tokens_per_expert_list,
            num_unaligned_recv_tokens_per_expert=num_unaligned_recv_tokens_per_expert,
            recv_src_metadata=recv_src_metadata,
            recv_x=recv_x,
            recv_topk_idx=recv_topk_idx,
            recv_topk_weights=recv_topk_weights,
            w13=self.w13,
            w2=self.w2,
            hidden_dtype=hidden_dtype,
            alpha=alpha,
            limit=limit,
            clamp_up_add_one=clamp_up_add_one,
        )

    def prefill_combine(
        self,
        gemm_out_b: torch.Tensor,
        handle: Any,
        overlap_event: Optional[Any] = None,
    ):
        assert self.enable_ep_moe, "prefill_combine is only supported when enable_ep_moe is True"
        return self.fuse_moe_impl.prefill_combine(
            gemm_out_b=gemm_out_b,
            handle=handle,
            overlap_event=overlap_event,
        )

    def load_hf_weights(self, weights):
        # Load bias
        self._load_e_score_correction_bias(weights)
        self._load_per_expert_scale(weights)
        self._load_weight(self.expert_idx_to_local_idx, weights)
        if self._initial_redundant_expert_idx_to_local_idx:
            self._load_weight(self._initial_redundant_expert_idx_to_local_idx, weights)

    def get_hf_expert_ids(self):
        """Checkpoint experts needed by both primary and initial redundant slots."""
        return self.expert_idx_to_local_idx.keys() | self._initial_redundant_expert_idx_to_local_idx.keys()

    def verify_load(self):
        weight_load_ok = all(all(_weight_pack.load_ok) for _weight_pack in self.w1_list + self.w2_list + self.w3_list)
        per_expert_scale_load_ok = (
            True if self.per_expert_scale is None else getattr(self.per_expert_scale, "load_ok", False)
        )
        e_score_correction_bias_load_ok = (
            True if self.e_score_correction_bias is None else getattr(self.e_score_correction_bias, "load_ok", False)
        )
        loaded = weight_load_ok and per_expert_scale_load_ok and e_score_correction_bias_load_ok
        if loaded and not getattr(self, "_moe_weight_finalized", False):
            finalize = getattr(self.quant_method, "finalize_moe_weight", None)
            if finalize is not None:
                finalize(self)
            self._moe_weight_finalized = True
        return loaded

    def _create_weight(self):
        intermediate_size = self.split_inter_size
        self.e_score_correction_bias = None
        self.per_expert_scale = None
        # Create e_score_correction_bias
        if self.e_score_correction_bias_name:
            self.e_score_correction_bias = torch.empty(
                (self.n_routed_experts,),
                dtype=self.data_type_,
                device=f"cuda:{self.device_id_}",
            )
            self.e_score_correction_bias.load_ok = False

        if self.per_expert_scale_name:
            self.per_expert_scale = torch.empty(
                (self.n_routed_experts,),
                dtype=torch.float32,
                device=f"cuda:{self.device_id_}",
            )
            self.per_expert_scale.load_ok = False

        self.w13, w13_param_list = self.quant_method.create_moe_weight(
            out_dims=[intermediate_size, intermediate_size],
            in_dim=self.hidden_size,
            dtype=self.data_type_,
            device_id=self.device_id_,
            num_experts=self.local_n_routed_experts,
        )
        self.w2, _ = self.quant_method.create_moe_weight(
            out_dims=[self.hidden_size],
            in_dim=intermediate_size,
            dtype=self.data_type_,
            device_id=self.device_id_,
            num_experts=self.local_n_routed_experts,
        )
        self.w1, self.w3 = w13_param_list
        self.w1_list: List[WeightPack] = self._get_expert_weight_list(w13_param_list[0])
        self.w3_list: List[WeightPack] = self._get_expert_weight_list(w13_param_list[1])
        self.w2_list: List[WeightPack] = self._get_expert_weight_list(self.w2)

    def _load_e_score_correction_bias(self, weights: Dict[str, torch.Tensor]):
        if self.e_score_correction_bias_name and self.e_score_correction_bias_name in weights:
            self.e_score_correction_bias.copy_(weights[self.e_score_correction_bias_name])
            self.e_score_correction_bias.load_ok = True

    def _load_per_expert_scale(self, weights: Dict[str, torch.Tensor]):
        if self.per_expert_scale_name and self.per_expert_scale_name in weights:
            self.per_expert_scale.copy_(weights[self.per_expert_scale_name].to(self.per_expert_scale.dtype))
            self.per_expert_scale.load_ok = True

    def _get_expert_weight_list(self, weight_pack: WeightPack):
        weight_list = []
        for idx in range(self.local_n_routed_experts):
            expert_weight = weight_pack.get_expert(idx)
            weight_list.append(expert_weight)
        return weight_list

    def _load_weight(self, expert_idx_to_local_idx: Dict[int, int], weights: Dict[str, torch.Tensor]):
        for expert_idx, local_expert_idx in expert_idx_to_local_idx.items():
            with self.lock:
                self._load_expert(expert_idx, local_expert_idx, weights)
                self._load_expert_scale(
                    expert_idx,
                    local_expert_idx,
                    weights,
                )
                self._load_expert_zero_point(
                    expert_idx,
                    local_expert_idx,
                    weights,
                )

    def _load_expert(
        self,
        expert_idx: int,
        local_expert_idx: int,
        weights: Dict[str, torch.Tensor],
    ):
        w1_weight = f"{self.weight_prefix}.{expert_idx}.{self.w1_weight_name}.{self.quant_method.weight_suffix}"
        w2_weight = f"{self.weight_prefix}.{expert_idx}.{self.w2_weight_name}.{self.quant_method.weight_suffix}"
        w3_weight = f"{self.weight_prefix}.{expert_idx}.{self.w3_weight_name}.{self.quant_method.weight_suffix}"
        row_slice_func = self.row_slicer._slice_weight
        col_slice_func = self.col_slicer._slice_weight
        if w1_weight in weights:
            self.quant_method.load_weight(row_slice_func(weights[w1_weight]), self.w1_list[local_expert_idx])
        if w3_weight in weights:
            self.quant_method.load_weight(row_slice_func(weights[w3_weight]), self.w3_list[local_expert_idx])
        if w2_weight in weights:
            self.quant_method.load_weight(col_slice_func(weights[w2_weight]), self.w2_list[local_expert_idx])

    def _load_expert_scale(
        self,
        expert_idx: int,
        local_expert_idx: int,
        weights: Dict[str, torch.Tensor],
    ):
        w1_scale = f"{self.weight_prefix}.{expert_idx}.{self.w1_weight_name}.{self.quant_method.weight_scale_suffix}"
        w2_scale = f"{self.weight_prefix}.{expert_idx}.{self.w2_weight_name}.{self.quant_method.weight_scale_suffix}"
        w3_scale = f"{self.weight_prefix}.{expert_idx}.{self.w3_weight_name}.{self.quant_method.weight_scale_suffix}"
        row_slice_func = self.row_slicer._slice_weight_scale
        col_slice_func = self.col_slicer._slice_weight_scale
        if w1_scale in weights:
            self.quant_method.load_weight_scale(row_slice_func(weights[w1_scale]), self.w1_list[local_expert_idx])
        if w3_scale in weights:
            self.quant_method.load_weight_scale(row_slice_func(weights[w3_scale]), self.w3_list[local_expert_idx])
        if w2_scale in weights:
            self.quant_method.load_weight_scale(col_slice_func(weights[w2_scale]), self.w2_list[local_expert_idx])

    def _load_expert_zero_point(
        self,
        expert_idx: int,
        local_expert_idx: int,
        weights: Dict[str, torch.Tensor],
    ):
        w1_zero_point = (
            f"{self.weight_prefix}.{expert_idx}.{self.w1_weight_name}.{self.quant_method.weight_zero_point_suffix}"
        )
        w2_zero_point = (
            f"{self.weight_prefix}.{expert_idx}.{self.w2_weight_name}.{self.quant_method.weight_zero_point_suffix}"
        )
        w3_zero_point = (
            f"{self.weight_prefix}.{expert_idx}.{self.w3_weight_name}.{self.quant_method.weight_zero_point_suffix}"
        )
        row_slice_func = self.row_slicer._slice_weight_zero_point
        col_slice_func = self.col_slicer._slice_weight_zero_point
        if w1_zero_point in weights:
            self.quant_method.load_weight_zero_point(
                row_slice_func(weights[w1_zero_point]), self.w1_list[local_expert_idx]
            )
        if w3_zero_point in weights:
            self.quant_method.load_weight_zero_point(
                row_slice_func(weights[w3_zero_point]), self.w3_list[local_expert_idx]
            )
        if w2_zero_point in weights:
            self.quant_method.load_weight_zero_point(
                col_slice_func(weights[w2_zero_point]), self.w2_list[local_expert_idx]
            )
