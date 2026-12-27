"""TpPartBaseModel 的 TBO（双微批交错）推理扩展 Mixin。

通过多继承挂到主类上，把双微批的 prefill / decode 交错前向执行逻辑从 basemodel.py 中拆出。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, TypeVar

from lightllm.common.basemodel.batch_objs import ModelOutput
from lightllm.common.basemodel.hidden_collector import NoopHiddenCollector
from lightllm.common.basemodel.infer_struct import GraphMode, InferStateInfo
from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager
from lightllm.common.triton_utils.autotuner import Autotuner
from lightllm.distributed.communication_op import dist_group_manager

if TYPE_CHECKING:
    from lightllm.common.basemodel.basemodel import TpPartBaseModel

Output = TypeVar("Output")


class TboInferHelper:
    """TBO 推理 Mixin：负责双微批 prefill / decode 的交错前向执行。"""

    def _tbo_prefill_forward(
        self: TpPartBaseModel,
        infer_states: tuple[InferStateInfo, ...],
    ) -> tuple[ModelOutput, ...]:
        assert len(infer_states) == 2

        hiddens = []
        for infer_state in infer_states:
            if Autotuner.is_autotune_warmup():
                infer_state.hidden_collector = NoopHiddenCollector()
            hidden = self.pre_infer.context_forward(infer_state.input_ids, infer_state, self.pre_post_weight)
            hiddens.append(self.pre_infer._tpsp_sp_split(input=hidden, infer_state=infer_state))

        def run_prefill_layers(infer_state: InferStateInfo):
            layer_hidden = hiddens[infer_state.microbatch_index]
            for i in range(self.layers_num):
                layer_hidden = self.layers_infer[i].context_forward(
                    layer_hidden, infer_state, self.trans_layers_weight[i]
                )
                infer_state.hidden_collector.add(layer_index=i, hidden=layer_hidden)
            return layer_hidden

        # 仅在 transformer 层循环内启用 g_cache_manager，退出层循环后立即释放层间缓存，
        # 避免 post_infer 分配 logits / prompt_logics 时与双微批层间临时显存叠加抬高峰值显存。
        g_cache_manager.cache_env_in()
        try:
            layer_outputs = self._run_tbo_microbatches(fn=run_prefill_layers, infer_states=infer_states)
        finally:
            g_cache_manager.cache_env_out()

        hiddens.clear()
        outputs = []
        for hidden, infer_state in zip(layer_outputs, infer_states):
            hidden = self.post_infer._tpsp_allgather(input=hidden, infer_state=infer_state)
            post_output = self.post_infer.token_forward(hidden, infer_state, self.pre_post_weight)
            infer_state.hidden_collector.add_final_hidden(hidden)
            outputs.append(self._create_model_output(post_output=post_output, infer_state=infer_state))
        dist_group_manager.clear_deepep_buffer()
        return tuple(outputs)

    def _tbo_decode_forward(
        self: TpPartBaseModel,
        infer_states: tuple[InferStateInfo, ...],
    ) -> tuple[ModelOutput, ...]:
        assert len(infer_states) == 2

        def decode_microbatch(infer_state: InferStateInfo) -> ModelOutput:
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

        outputs = self._run_tbo_microbatches(fn=decode_microbatch, infer_states=infer_states)
        # Keep outputs live through the last allocation in the captured forward.
        if infer_states[0].graph_mode is GraphMode.CAPTURE:
            for output in outputs:
                output.to_no_ref_tensor()
        return outputs

    def _run_tbo_microbatches(
        self: TpPartBaseModel,
        fn: Callable[[InferStateInfo], Output],
        infer_states: tuple[InferStateInfo, ...],
    ) -> tuple[Output, ...]:
        """在调用线程上通过两个微批 greenlet 直接互跳（g0 <-> g1）完成 TBO 交错前向。"""
        assert len(infer_states) == 2
        try:
            import greenlet
        except ImportError as exc:
            raise ModuleNotFoundError("Microbatch overlap requires greenlet (`pip install greenlet`).") from exc

        state0, state1 = infer_states
        assert state0.peer_greenlet is None and state1.peer_greenlet is None, "peer_greenlet is already initialized"
        prev_overlap = (state0.is_microbatch_overlap, state1.is_microbatch_overlap)
        outputs: list[Any] = [None, None]

        def run0() -> None:
            outputs[0] = fn(state0)

        def run1() -> None:
            outputs[1] = fn(state1)

        g0 = greenlet.greenlet(run0)
        g1 = greenlet.greenlet(run1)
        state0.is_microbatch_overlap = state1.is_microbatch_overlap = True
        state0.peer_greenlet = g1
        state1.peer_greenlet = g0
        try:
            # 正常对称场景下，g0.switch() 会驱动 g0 <-> g1 交替跑完，直到一方先 return 回到主协程；
            # 随后再补推另一方跑完剩余收尾逻辑；若两边暂停次数不等，循环会自动排空未完成的一方。
            while not (g0.dead and g1.dead):
                if not g0.dead:
                    g0.switch()
                if not g1.dead:
                    g1.switch()
            return outputs[0], outputs[1]
        finally:
            # 异常退出兜底清理：
            # 1. 若某一方中途抛异常跳出主循环，另一方可能仍挂起在某次 yield_microbatch() 处，
            #    栈上还持有临时显存/上下文，需要主动关闭它以触发其内部的 try/finally 清理逻辑。
            # 2. greenlet 的布尔值 bool(g) 为 True 当且仅当该协程“已启动且尚未结束”：
            #    - 未启动的协程 bool(g) 为 False，直接跳过（避免无故启动未运行过的对端）；
            #    - 正常结束或已抛异常退出的协程 dead=True，bool(g) 为 False，同样跳过。
            # 3. 向挂起中的协程注入 greenlet.GreenletExit（继承自 BaseException，不会被普通
            #    except Exception 吞掉），使其沿自身调用栈逐层展开 finally 清理并静默退出。
            # 4. 暂存清理期间首个异常 cleanup_error，确保即便一方清理报错，也不会阻断另一方
            #    的退出及后续状态复位。
            cleanup_error: BaseException | None = None
            for g in (g0, g1):
                if bool(g):
                    try:
                        g.throw(greenlet.GreenletExit)
                    except BaseException as exc:
                        if cleanup_error is None:
                            cleanup_error = exc
            # 5. 断开 InferStateInfo 对 greenlet 的引用并恢复 overlap 标记：
            #    - decode CUDA Graph 会长期缓存 infer_states，必须清空 peer_greenlet 防止泄漏；
            #    - 恢复 prev_overlap，避免后续复用同一个 state 跑单 batch 时残留 TBO 标记。
            state0.peer_greenlet = state1.peer_greenlet = None
            state0.is_microbatch_overlap, state1.is_microbatch_overlap = prev_overlap
            if cleanup_error is not None:
                raise cleanup_error
