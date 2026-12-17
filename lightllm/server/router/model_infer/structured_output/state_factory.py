from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from threading import BoundedSemaphore
from typing import TYPE_CHECKING, Optional, Sequence

from lightllm.server.pd_io_struct import PDDecodeAllocationPolicy
from lightllm.utils.grammar_utils import create_tokenizer_info
from lightllm.utils.log_utils import init_logger
from .state import ConstraintState

if TYPE_CHECKING:
    from xgrammar import CompiledGrammar
    from lightllm.server.core.objs import Req
    from lightllm.server.router.model_infer.infer_batch import InferSamplingParams

logger = init_logger(__name__)


class OutputConstraintStateFactory:
    """缓存已加载的语法，并为每个请求创建独立的输出约束状态机。"""

    def __init__(
        self, tokenizer, vocab_size: int, eos_ids: Sequence[int], cache_size: int = 512, *, async_decode: bool = False
    ):
        self.tokenizer_info = create_tokenizer_info(tokenizer, vocab_size, list(eos_ids))
        self.get_grammar = lru_cache(maxsize=cache_size)(self._deserialize)
        self._loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grammar_load") if async_decode else None
        # Large serialized grammars can be hundreds of MiB each. Bound the queue per rank.
        self._slots = BoundedSemaphore(2) if async_decode else None

    def _deserialize(self, payload: bytes) -> "CompiledGrammar":
        import xgrammar as xgr

        return xgr.CompiledGrammar.deserialize_json(payload.decode("utf-8"), self.tokenizer_info)

    def start_decode_state(self, shm_req, sampling_params):
        """Only the owner reads shared memory. A cancelled request may immediately reuse its slot."""
        if (
            self._loader is None
            or sampling_params.shm_param.pd_decode_allocation_policy != PDDecodeAllocationPolicy.LAST_CHUNK
            or not sampling_params.shm_param.constraint_out_params.has_constraint()
            or not self._slots.acquire(blocking=False)
        ):
            return self.create_state(shm_req, sampling_params), None
        try:
            payload = shm_req.get_compiled_grammar()
            if payload is None:
                self._slots.release()
                return None, None
            future = self._loader.submit(self.get_grammar, payload)
        except Exception as exc:
            self._slots.release()
            logger.exception("Failed to submit output grammar")
            return ConstraintState(matcher=None, in_reasoning=False, error=str(exc)), None
        future.add_done_callback(lambda _: self._slots.release())
        return None, future

    def create_state(
        self, shm_req: "Req", sampling_params: "InferSamplingParams", *, ready: Optional[Future] = None
    ) -> Optional[ConstraintState]:
        try:
            if ready is None:
                payload = shm_req.get_compiled_grammar()
                if payload is None:
                    return None
            constraint_params = sampling_params.shm_param.constraint_out_params
            previous_output_len = constraint_params.pd_previous_output_len
            if not 0 <= previous_output_len <= shm_req.input_len:
                raise ValueError("pd_previous_output_len must be between 0 and the prompt length")
            grammar = self.get_grammar(payload) if ready is None else ready.result()
            state = ConstraintState.from_grammar(grammar, constraint_params)
            # A new PD segment includes earlier output in its prompt. Replay only
            # that suffix to restore reasoning delimiters and grammar progress;
            # the current segment's first token is committed by normal post_handle.
            start = shm_req.input_len - previous_output_len
            for token_id in shm_req.shm_prompt_ids.arr[start : shm_req.input_len]:
                state.commit(int(token_id))
            return state
        except Exception as exc:
            # Internal transport/version errors use the existing request error
            # path. The inference worker never retries compilation.
            logger.exception("Failed to initialize output grammar")
            return ConstraintState(matcher=None, in_reasoning=False, error=str(exc))
