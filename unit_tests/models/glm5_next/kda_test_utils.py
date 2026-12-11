"""Build KDA AttInputs and attention the way GLM-5-Next layers do (see _kda_att_inputs)."""

from types import SimpleNamespace

import torch

from unit_tests.common.attention.backends.step_fixture import make_infer_state
from unit_tests.common.attention.build_info import build_info
from lightllm.common.basemodel.infer_struct import InferStateInfo


def kda_params(
    conv_states,
    ssm_states,
    layer_weight,
    mixed_qkv,
    raw_gate,
    raw_beta,
    *,
    state=None,
    logical_layer_id=0,
):
    return dict(
        mixed_qkv=mixed_qkv,
        raw_gate=raw_gate,
        raw_beta=raw_beta,
        conv_weight=layer_weight.get_merged_kda_conv_weight(),
        A_log=layer_weight.linear_A_log.weight,
        dt_bias=layer_weight.linear_dt_bias.weight,
        conv_states=conv_states,
        ssm_states=ssm_states,
        state=state,
        logical_layer_id=logical_layer_id,
    )


def prepare_prefill_infer(infer, device="cuda"):
    """Give a test stub the InferStateInfo defaults of the fields it does not set, as a prefill step.

    graph_mode lives on InferStateInfo, so build stubs from InferStateInfo().
    """
    for name, value in vars(InferStateInfo()).items():
        if not hasattr(infer, name):
            setattr(infer, name, value)
    infer.is_prefill = True
    infer.batch_size = infer.b_req_idx.shape[0]
    if infer.req_manager is None:
        infer.req_manager = SimpleNamespace(req_to_token_indexs=None)
    return infer


def prefill_batch(max_q_seq_len, device="cpu"):
    b_req_idx = torch.zeros(1, dtype=torch.int32, device=device)
    return make_infer_state(
        is_prefill=True,
        req_to_token_indexs=None,
        b_req_idx=b_req_idx,
        b_seq_len=b_req_idx,
        batch_size=1,
        max_kv_seq_len=max_q_seq_len,
        total_token_num=max_q_seq_len,
        b1_cu_q_seq_len=torch.tensor([0, max_q_seq_len], dtype=torch.int32, device=device),
        b_ready_cache_len=b_req_idx,
        max_q_seq_len=max_q_seq_len,
    )


def kda_att_config(
    *,
    heads,
    dim=128,
    replay=False,
    mtp_step=0,
    ssm_dtype=torch.float32,
    conv_kernel_size=4,
    lower_bound=-5.0,
    dtype=torch.bfloat16,
):
    """The config for the linear attention branch of a GLM-5 layer."""
    from lightllm.common.attention.backend.backends.kda import NativeKDAAttConfig, ReplayKDAAttConfig

    config_cls = ReplayKDAAttConfig if replay else NativeKDAAttConfig
    return config_cls(
        num_heads=heads,
        head_dim=dim,
        conv_kernel_size=conv_kernel_size,
        gate_lower_bound=lower_bound,
        dtype=dtype,
        state_draft_capacity=mtp_step,
        ssm_dtype=ssm_dtype,
    )


class KDAAttention:
    """A KDA layer's attention outside a model: the set-up backends its layer group uses."""

    def __init__(
        self,
        att_config,
        *,
        role: str = "main",
        prefill: str = "triton",
        max_decode_rows_per_request: int = 1,
        dynamic_verify: bool = False,
    ):
        from lightllm.common.attention.backend.backends.kda.native.flashkda_prefill import FlashKDAPrefillBackend
        from lightllm.common.attention.backend.backends.kda.replay.flashkda_prefill import ReplayFlashKDAPrefillBackend
        from lightllm.common.attention.backend.backends.kda.native.triton_prefill import KDAPrefillBackend
        from lightllm.common.attention.backend.backends.kda.native.triton_decode import TritonKDADecodeBackend
        from lightllm.common.attention.backend.backends.kda.replay.triton_decode import ReplayKDADecodeBackend
        from lightllm.common.attention.backend.backends.kda.replay.triton_prefill import ReplayKDAPrefillBackend

        self.att_config = att_config
        from lightllm.common.attention.backend.backends.kda import ReplayKDAAttConfig

        replay = isinstance(att_config, ReplayKDAAttConfig)
        triton_cls = ReplayKDAPrefillBackend if replay else KDAPrefillBackend
        flash_cls = ReplayFlashKDAPrefillBackend if replay else FlashKDAPrefillBackend
        if prefill == "triton":
            prefill_cls = triton_cls
        elif prefill == "flashkda":
            prefill_cls = flash_cls
        elif prefill == "auto":
            # auto uses FlashKDA only when this process can run it, matching selector fallback.
            # The config and machine checks both run on the class before construction.
            try:
                flash_cls.check_att_config_supported("main", att_config, build_info())
                flash_cls(
                    role="main",
                    att_config=att_config,
                    build_info=build_info(),
                    microbatch_index=0,
                )
                flash_cls.check_runtime_available(role, att_config, build_info())
            except (NotImplementedError, ImportError, OSError, RuntimeError):
                prefill_cls = triton_cls
            else:
                prefill_cls = flash_cls
        else:
            raise ValueError(f"kda prefill implementation must be triton, flashkda, or auto, got {prefill!r}")
        backend_classes = {
            "prefill": prefill_cls,
            "decode": ReplayKDADecodeBackend if replay else TritonKDADecodeBackend,
        }
        info = build_info(
            max_decode_rows_per_request=max_decode_rows_per_request,
            dynamic_verify=dynamic_verify,
        )
        self.backends = {
            phase: backend_cls(role=role, att_config=att_config, build_info=info, microbatch_index=0)
            for phase, backend_cls in backend_classes.items()
        }
        self.uses_flash_kda = prefill_cls in (FlashKDAPrefillBackend, ReplayFlashKDAPrefillBackend)

    def create_att_prefill_state(self, infer):
        return KDAStep(self, infer, "prefill")

    def create_att_decode_state(self, infer):
        return KDAStep(self, infer, "decode")


class KDAStep:
    """One step of a KDA layer with the backend state for that microbatch."""

    def __init__(self, attention, infer, phase):
        self.attention, self.infer, self.phase = attention, infer, phase
        self.att_metadata = None

    def init_state(self):
        self.att_metadata = self.attention.backends[self.phase].create_att_metadata(self.infer)

    def run(self, params, alloc_func=torch.empty):
        """params is kda_params(...); returns [rows, num_heads, head_dim]."""
        from lightllm.common.attention.backend.backends.kda import KDAAttInputs, ReplayKDAAttConfig

        config = self.attention.att_config
        inputs = KDAAttInputs(
            mixed_qkv=params["mixed_qkv"],
            raw_gate=params["raw_gate"],
            raw_beta=params["raw_beta"],
            conv_weight=params["conv_weight"],
            A_log=params["A_log"],
            dt_bias=params["dt_bias"],
            conv_states=params["conv_states"],
            ssm_states=params["ssm_states"],
            replay_state=params["state"] if isinstance(config, ReplayKDAAttConfig) else None,
            logical_layer_id=params["logical_layer_id"],
        )
        x = inputs.mixed_qkv
        out = alloc_func(
            (x.shape[0], config.num_heads, config.head_dim),
            dtype=x.dtype,
            device=x.device,
        )
        return self.attention.backends[self.phase].forward(
            self.infer, self.att_metadata, inputs, out=out, alloc_func=alloc_func
        )
