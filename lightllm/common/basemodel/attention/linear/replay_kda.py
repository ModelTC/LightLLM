"""KDA replay 的推理入口。

这个 backend 只服务 ReplayKDAState。维度在这里自己读取，不继承 native KDA backend。
"""

from __future__ import annotations

import dataclasses
import weakref
from typing import TYPE_CHECKING, Callable

import torch

from lightllm.common.attention_state.bounded_att.kda.replay_kda_state import (
    ReplayKDAState,
)
from lightllm.common.basemodel.attention.base_att import (
    AttControl,
    BaseAttBackend,
    BaseDecodeAttState,
    BasePrefillAttState,
)
from lightllm.common.attention.kernels.gdn.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from lightllm.common.attention.kernels.gdn.causal_conv1d_mtp import (
    causal_conv1d_update as causal_conv1d_update_mtp,
)
from lightllm.common.basemodel.attention.linear.flashkda import get_flash_kda_fwd, kda_prefill, select_kda_prefill
from lightllm.common.attention.kernels.kda.causal_conv1d_qkv import causal_conv1d_qkv
from lightllm.common.attention.kernels.gdn.mtp_state_params import (
    build_dynamic_mtp_linear_att_state_params,
)

from .replay_kda_decode import replay

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


class ReplayKDALinearAttBackend(BaseAttBackend):
    """KDA replay 推理 backend。GLM-5-Next 在 replay 模式下只构造这一个类。"""

    def __init__(self, model):
        super().__init__(model=model)
        config = model.config["linear_attn_config"]
        self.num_heads = config["num_heads"]
        self.head_dim = config["head_dim"]
        assert self.num_heads % model.tp_world_size_ == 0
        self.tp_num_heads = self.num_heads // model.tp_world_size_
        self.tp_hidden_size = self.tp_num_heads * self.head_dim
        self.conv_kernel_size = config["short_conv_kernel_size"]
        self.lower_bound = config.get("gate_lower_bound", -5.0)
        self.mtp_step = model.args.mtp_step
        self.flash_kda_fwd = get_flash_kda_fwd(model)

    def split_qkv(self, mixed_qkv: torch.Tensor):
        return mixed_qkv.split(self.tp_hidden_size, dim=-1)

    def create_att_prefill_state(self, infer_state: "InferStateInfo"):
        return ReplayKDAPrefillAttState(backend=self, _infer_state_weak_ref=weakref.ref(infer_state))

    def create_att_decode_state(self, infer_state: "InferStateInfo"):
        return ReplayKDADecodeAttState(backend=self, _infer_state_weak_ref=weakref.ref(infer_state))


@dataclasses.dataclass
class ReplayKDAPrefillAttState(BasePrefillAttState):
    b_conv_buffer_idx: torch.Tensor = None
    b_ssm_buffer_idx: torch.Tensor = None
    cu_seqlens: torch.Tensor = None
    flash_kda_fwd: Callable = None

    def init_state(self):
        reqs = self.infer_state.b_req_idx
        # An empty segment has no convolution update. Passing a valid slot
        # to the native convolution would overwrite its cached history.
        bounds = self.infer_state.b1_cu_q_seq_len
        self.b_conv_buffer_idx = reqs.masked_fill(bounds[1:] == bounds[:-1], -1)
        self.b_ssm_buffer_idx = reqs
        self.flash_kda_fwd = select_kda_prefill(self.backend, self.infer_state.max_q_seq_len)
        self.cu_seqlens = self.infer_state.b1_cu_q_seq_len
        if self.flash_kda_fwd is not None:
            self.cu_seqlens = self.cu_seqlens.to(torch.int64).contiguous()

    def prefill_att(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        att_control: AttControl = AttControl(),
        alloc_func=torch.empty,
    ):
        assert att_control.linear_att_prefill
        params = att_control.linear_att_prefill_dict
        layer_num = params["layer_num"]
        layer_weight = params["layer_weight"]
        backend: ReplayKDALinearAttBackend = self.backend
        state = _replay_state(self, layer_num)
        conv_states, ssm_states = state.get_layer_view(logical_layer_id=layer_num)
        conv_states = conv_states[..., : backend.conv_kernel_size - 1]
        if self.flash_kda_fwd is not None and backend.conv_kernel_size == 4:
            q, k, v = causal_conv1d_qkv(
                params["mixed_qkv"],
                layer_weight.get_merged_kda_conv_weight(),
                conv_states,
                self.infer_state.b1_cu_q_seq_len,
                self.b_conv_buffer_idx,
                self.infer_state.b_ready_cache_len,
                self.infer_state.max_q_seq_len,
                use_qk_l2norm=False,
            )
        else:
            mixed_qkv = causal_conv1d_fn(
                params["mixed_qkv"].transpose(0, 1),
                layer_weight.get_merged_kda_conv_weight(),
                bias=None,
                query_start_loc=self.infer_state.b1_cu_q_seq_len,
                cache_indices=self.b_conv_buffer_idx,
                has_initial_state=self.infer_state.b_ready_cache_len > 0,
                conv_states=conv_states,
                activation="silu",
            ).transpose(0, 1)
            q, k, v = backend.split_qkv(mixed_qkv)
            q = q.view(1, -1, backend.tp_num_heads, backend.head_dim)
            k = k.view(1, -1, backend.tp_num_heads, backend.head_dim)
            v = v.view(1, -1, backend.tp_num_heads, backend.head_dim)
        raw_gate = params["raw_gate"].view(1, -1, backend.tp_hidden_size)
        raw_beta = params["raw_beta"].view(1, -1, backend.tp_num_heads)
        return kda_prefill(
            q=q,
            k=k,
            v=v,
            raw_g=raw_gate.view(1, -1, backend.tp_num_heads, backend.head_dim),
            raw_beta=raw_beta,
            A_log=layer_weight.linear_A_log.weight,
            g_bias=layer_weight.linear_dt_bias.weight,
            ssm_states=ssm_states,
            state_indices=self.b_ssm_buffer_idx,
            qk_normalized=False,
            cu_seqlens=self.cu_seqlens,
            lower_bound=backend.lower_bound,
            flash_kda_fwd=self.flash_kda_fwd,
        )


@dataclasses.dataclass
class ReplayKDADecodeAttState(BaseDecodeAttState):
    b_conv_buffer_idx: torch.Tensor = None
    b_ssm_buffer_idx: torch.Tensor = None
    b1_mtp_cu_q_seq_len: torch.Tensor = None
    b_cu_seqlens: torch.Tensor = None
    b_num_accepted_tokens: torch.Tensor = None

    def init_state(self):
        role = self.infer_state.att_state_role
        matches = [
            state
            for state in self.infer_state.att_state_manager.get_bounded_attention_states(role)
            if isinstance(state, ReplayKDAState)
        ]
        if len(matches) != 1:
            raise ValueError(f"expected one ReplayKDAState for {role}")
        self._init_indices(self.backend.mtp_step, matches[0].mtp_state_index)
        self.b_ssm_buffer_idx = self.b_conv_buffer_idx

    def decode_att(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        att_control: AttControl = AttControl(),
        alloc_func=torch.empty,
    ):
        assert att_control.linear_att_decode
        params = att_control.linear_att_decode_dict
        layer_num = params["layer_num"]
        layer_weight = params["layer_weight"]
        backend: ReplayKDALinearAttBackend = self.backend
        state = _replay_state(self, layer_num)
        conv_states, _ = state.get_layer_view(logical_layer_id=layer_num)
        conv_kwargs = dict(bias=None, activation="silu", conv_state_indices=self.b_conv_buffer_idx)
        conv_update = causal_conv1d_update
        if backend.mtp_step > 0:
            conv_update = causal_conv1d_update_mtp
            conv_kwargs.update(
                mtp_step=backend.mtp_step,
                num_accepted_tokens=self.b_num_accepted_tokens,
                query_start_loc=self.b1_mtp_cu_q_seq_len,
            )
        mixed_qkv = conv_update(
            params["mixed_qkv"],
            conv_states,
            layer_weight.get_merged_kda_conv_weight(),
            **conv_kwargs,
        )
        q, k, v = backend.split_qkv(mixed_qkv)
        q = q.view(-1, backend.tp_num_heads, backend.head_dim)
        k = k.view(-1, backend.tp_num_heads, backend.head_dim)
        v = v.view(-1, backend.tp_num_heads, backend.head_dim)
        raw_gate = params["raw_gate"].reshape(-1, backend.tp_hidden_size)
        raw_beta = params["raw_beta"].reshape(-1, backend.tp_num_heads)
        layer = state.storage_layer(layer_num)
        output = replay(
            state_ssm=state.ssm_state[layer],
            state_keys=state.keys[layer],
            state_deltas=state.deltas[layer],
            state_gates=state.gates[layer],
            state_raw_keys=state.raw_keys[layer],
            state_raw_values=state.raw_values[layer],
            state_betas=state.betas[layer],
            state_cursors=state.cursors,
            state_tile_sync_mark=state.tile_sync_mark,
            q=q,
            k=k,
            v=v,
            a=raw_gate,
            b=raw_beta,
            a_log=layer_weight.linear_A_log.weight,
            bias=layer_weight.linear_dt_bias.weight,
            reqs=self.b_conv_buffer_idx,
            cu_seqlens=self.b_cu_seqlens,
            state_verify_width=state.verify_width,
            state_compute_mode=state.compute_mode,
            state_gate_lower_bound=state.gate_lower_bound,
        )
        # 各层都读到了本步开始时的 cursor。最后一层返回后再按整窗全接受推进。
        state.finish_decode_token(layer_num, self.b_conv_buffer_idx, self.b_cu_seqlens)
        return output

    def _init_indices(self, mtp_step: int, mtp_index: torch.Tensor | None) -> None:
        infer = self.infer_state
        if mtp_step == 0:
            self.b_conv_buffer_idx = infer.b_req_idx
            self.b1_mtp_cu_q_seq_len = None
            self.b_num_accepted_tokens = None
            # 每行一个 token。replay 和 cursor 共用这份前缀和。
            self.b_cu_seqlens = torch.arange(
                infer.b_req_idx.numel() + 1, dtype=torch.int32, device=infer.b_req_idx.device
            )
            return
        if self.backend.uses_dynamic_spec_verify_layout():
            cu, conv_idx, accepted = build_dynamic_mtp_linear_att_state_params(
                b_req_idx=infer.b_req_idx,
                b_mtp_index=infer.b_mtp_index,
                req_to_mtp_state_index=mtp_index,
                hold_req_id=infer.req_manager.HOLD_REQUEST_ID,
            )
            self.b1_mtp_cu_q_seq_len = cu
            self.b_cu_seqlens = cu
            self.b_conv_buffer_idx = conv_idx
            self.b_num_accepted_tokens = accepted
            return
        width = mtp_step + 1
        batch_size = infer.batch_size
        if batch_size % width:
            raise ValueError(
                "KDA replay decode requires batch_size divisible by mtp_step + 1, "
                f"got batch_size={batch_size}, mtp_step={mtp_step}."
            )
        self.b1_mtp_cu_q_seq_len = torch.arange(
            0, batch_size + 1, width, dtype=torch.int32, device=infer.b_req_idx.device
        )
        self.b_cu_seqlens = self.b1_mtp_cu_q_seq_len
        self.b_conv_buffer_idx = infer.b_req_idx.view(-1, width)[:, 0].contiguous()
        self.b_num_accepted_tokens = mtp_index[self.b_conv_buffer_idx] + 1


def _replay_state(att_state, layer_num: int) -> ReplayKDAState:
    return att_state.infer_state.att_state_manager.get_state(
        model_role=att_state.infer_state.att_state_role,
        state_type_filter="kda",
        logical_layer_id=layer_num,
        state_class=ReplayKDAState,
    )
