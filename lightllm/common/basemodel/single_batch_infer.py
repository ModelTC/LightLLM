"""TpPartBaseModel 的单 batch 推理扩展 Mixin。

通过多继承挂到主类上，把单微批的 prefill / decode 前向执行逻辑从 basemodel.py 中拆出。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from lightllm.common.basemodel.batch_objs import ModelOutput
from lightllm.common.basemodel.hidden_collector import NoopHiddenCollector
from lightllm.common.basemodel.infer_struct import GraphMode, InferStateInfo
from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager
from lightllm.common.triton_utils.autotuner import Autotuner
from lightllm.distributed.communication_op import dist_group_manager

if TYPE_CHECKING:
    from lightllm.common.basemodel.basemodel import TpPartBaseModel


class SingleBatchInferHelper:
    """单 batch 推理 Mixin：负责单微批 prefill / decode 前向执行（含单 batch Prefill CUDA Graph）。"""

    def _single_prefill_forward(self: TpPartBaseModel, infer_state: InferStateInfo) -> ModelOutput:
        graph = self.prefill_graph
        if graph is not None and graph.can_run(handle_token_num=infer_state.input_ids.shape[0]):
            # Single-batch prefill graph captures/replays only the transformer layers.
            handle_token_num = infer_state.input_ids.shape[0]
            if Autotuner.is_autotune_warmup():
                infer_state.hidden_collector = NoopHiddenCollector()
            hidden = self.pre_infer.context_forward(infer_state.input_ids, infer_state, self.pre_post_weight)
            hidden = self.pre_infer._tpsp_sp_split(input=hidden, infer_state=infer_state)
            # Layer loop runs inside the graph; pre/post stay eager.
            assert graph.find_closest_graph_handle_token_num(handle_token_num=handle_token_num) == handle_token_num
            if graph.need_capture(handle_token_num=handle_token_num):
                hidden = graph.capture_prefill(
                    prefill_func=lambda input_tensors, state: [self._prefill_layers(input_tensors[0], state)],
                    input_tensors=[hidden],
                    infer_state=infer_state,
                )[0]
            else:
                hidden = graph.replay(input_tensors=[hidden], infer_state=infer_state)[0]
            hidden = self.post_infer._tpsp_allgather(input=hidden, infer_state=infer_state)
            post_output = self.post_infer.token_forward(hidden, infer_state, self.pre_post_weight)
            infer_state.hidden_collector.add_final_hidden(hidden)
            output = self._create_model_output(post_output=post_output, infer_state=infer_state)
        else:
            g_cache_manager.cache_env_in()
            try:
                output = self._prefill_one(infer_state=infer_state)
            finally:
                g_cache_manager.cache_env_out()
        dist_group_manager.clear_deepep_buffer()
        return output

    def _single_decode_forward(self: TpPartBaseModel, infer_state: InferStateInfo) -> ModelOutput:
        output = self._decode_one(infer_state=infer_state)
        # Keep outputs live through the last allocation in the captured forward.
        if infer_state.graph_mode is GraphMode.CAPTURE:
            output.to_no_ref_tensor()
        return output

    def _prefill_one(self: TpPartBaseModel, infer_state: InferStateInfo) -> ModelOutput:
        if Autotuner.is_autotune_warmup():
            infer_state.hidden_collector = NoopHiddenCollector()
        hidden = self.pre_infer.context_forward(infer_state.input_ids, infer_state, self.pre_post_weight)
        hidden = self.pre_infer._tpsp_sp_split(input=hidden, infer_state=infer_state)
        hidden = self._prefill_layers(hidden=hidden, infer_state=infer_state)
        hidden = self.post_infer._tpsp_allgather(input=hidden, infer_state=infer_state)
        post_output = self.post_infer.token_forward(hidden, infer_state, self.pre_post_weight)
        infer_state.hidden_collector.add_final_hidden(hidden)
        return self._create_model_output(post_output=post_output, infer_state=infer_state)

    def _prefill_layers(
        self: TpPartBaseModel,
        hidden: torch.Tensor,
        infer_state: InferStateInfo,
    ) -> torch.Tensor | tuple:
        layer_hidden: torch.Tensor | tuple = hidden
        for i in range(self.layers_num):
            layer_hidden = self.layers_infer[i].context_forward(layer_hidden, infer_state, self.trans_layers_weight[i])
            infer_state.hidden_collector.add(layer_index=i, hidden=layer_hidden)
        return layer_hidden

    def _decode_one(self: TpPartBaseModel, infer_state: InferStateInfo) -> ModelOutput:
        infer_state.prepare_decode()
        hidden = self.pre_infer.token_forward(infer_state.input_ids, infer_state, self.pre_post_weight)
        hidden = self.pre_infer._tpsp_sp_split(input=hidden, infer_state=infer_state)
        for i in range(self.layers_num):
            hidden = self.layers_infer[i].token_forward(hidden, infer_state, self.trans_layers_weight[i])
            infer_state.hidden_collector.add(layer_index=i, hidden=hidden)
        hidden = self.post_infer._tpsp_allgather(input=hidden, infer_state=infer_state)
        post_output = self.post_infer.token_forward(hidden, infer_state, self.pre_post_weight)
        infer_state.hidden_collector.add_final_hidden(hidden)
        return self._create_model_output(post_output=post_output, infer_state=infer_state)
