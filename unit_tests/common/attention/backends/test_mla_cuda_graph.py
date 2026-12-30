"""Drive a model's Triton MLA layer group through LightLLM's own CudaGraph capture and replay.

Unlike the backend metadata tests that capture with torch.cuda.graph directly, these go through
CudaGraph.capture_decode (warmup on a shallow InferStateInfo copy, graph memory pool) and
CudaGraph.replay (copy_for_cuda_graph into the captured state), with and without decode
microbatch overlap.
"""

from collections.abc import Callable
import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention.backend.backends.mla import (
    MLADecodeAttConfig,
    MLADecodeAttInputs,
)
from lightllm.common.attention.backend.backends.mla import MLAPrefillAttConfig
from lightllm.common.basemodel.infer_struct import GraphMode, InferStateInfo
from lightllm.utils.envs_utils import get_env_start_args
from unit_tests.common.attention.backends.attention_runner import ModelAttentionRunner


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

HEADS, LATENT, ROPE, CAPACITY, BATCH = 16, 512, 64, 192, 2
SCALE = (LATENT + ROPE) ** -0.5


@pytest.fixture
def start_args(monkeypatch):
    from lightllm.server.core.objs.start_args_type import StartArgs

    def configure(overlap: bool, kv_type: str = "None") -> ModelAttentionRunner:
        """The MLA layers' group of a model running Triton attention."""
        args = {f.name: getattr(StartArgs(), f.name) for f in dataclasses.fields(StartArgs)}
        args.update(enable_decode_microbatch_overlap=overlap, enable_torch_memory_saver=False)
        monkeypatch.setenv("LIGHTLLM_START_ARGS", json.dumps(args))
        monkeypatch.setenv("LIGHTLLM_CURRENT_DEVICE_ID", "0")
        get_env_start_args.cache_clear()
        args.update(
            att_backend={"mla.prefill": "triton", "mla.decode": "triton"},
            running_max_req_size=BATCH,
        )
        model = SimpleNamespace(
            args=SimpleNamespace(**args),
            max_seq_length=CAPACITY,
            graph_max_len_in_batch=CAPACITY,
            graph_max_batch_size=BATCH,
            tp_world_size_=1,
            is_mtp_draft_model=False,
            mtp_manager=SimpleNamespace(
                get_decode_draft_step=lambda _: 0,
                get_decode_tokens_per_request=lambda is_draft: 1,
            ),
        )
        common = dict(
            num_heads=HEADS,
            qk_rope_head_dim=ROPE,
            softmax_scale=SCALE,
            dtype=torch.bfloat16,
        )
        if kv_type == "nvfp4kv":
            from lightllm.common.attention.backend.backends.mla import NVFP4MLAAttConfig

            config = NVFP4MLAAttConfig(
                num_heads=HEADS, kv_lora_rank=LATENT, qk_rope_head_dim=ROPE, softmax_scale=SCALE, dtype=torch.bfloat16
            )
            return ModelAttentionRunner(model=model, prefill_config=config, decode_config=config)
        prefill = MLAPrefillAttConfig(qk_nope_head_dim=128, v_head_dim=128, **common)
        return ModelAttentionRunner(model, prefill, MLADecodeAttConfig(kv_lora_rank=LATENT, **common))

    yield configure
    get_env_start_args.cache_clear()


class _Microbatch:
    """Static inputs of one microbatch: its token map, latent cache and two layers' queries."""

    def __init__(self, seed: int) -> None:
        generator = torch.Generator(device="cuda").manual_seed(seed)
        slots = BATCH * CAPACITY
        self.token_map = torch.randperm(slots, device="cuda", dtype=torch.int32, generator=generator)
        self.token_map = self.token_map.view(BATCH, CAPACITY)
        self.kv = torch.randn(
            (slots, 1, LATENT + ROPE),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        self.cache = self.kv
        # Layer 0 uses the transposed BMM output the model produces; layer 1 a contiguous query.
        self.q_nope = [
            torch.randn(
                (HEADS, BATCH, LATENT),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            ).transpose(0, 1),
            torch.randn(
                (BATCH, HEADS, LATENT),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            ),
        ]
        self.q_rope = torch.randn(
            (BATCH, HEADS, ROPE),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )

    def pack_nvfp4(self) -> None:
        from lightllm.common.basemodel.triton_kernel.kv_copy.nvfp4_mla import quantize_nvfp4_mla
        from unit_tests.common.att_resources.test_nvfp4_mla import dequantize

        slots = self.kv.shape[0]
        packed = torch.empty(slots, 1, LATENT * 9 // 16 + 2 * ROPE, device="cuda", dtype=torch.uint8)
        quantize_nvfp4_mla(kv=self.kv, token_indices=torch.arange(slots, device="cuda"), out=packed, rope_dim=ROPE)
        self.kv[..., :LATENT] = dequantize(packed=packed, dim=LATENT)
        self.cache = packed

    def state(self, runner, lengths, microbatch_index, *, capture=False, replay=False) -> InferStateInfo:
        state = InferStateInfo()
        state.is_prefill = False
        state.graph_mode = GraphMode.CAPTURE if capture else GraphMode.REPLAY if replay else GraphMode.EAGER
        state.input_ids = torch.zeros(BATCH, device="cuda", dtype=torch.int64)
        state.batch_size, state.microbatch_index = BATCH, microbatch_index
        state.b_req_idx = torch.arange(BATCH, device="cuda", dtype=torch.int32)
        state.b_seq_len = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        state.max_kv_seq_len, state.total_token_num = max(lengths), sum(lengths)
        state.req_manager = SimpleNamespace(req_to_token_indexs=self.token_map)
        runner.prepare_att_metadata(state)
        self.runner = runner
        return state

    def forward(self, state: InferStateInfo):
        backend = self.runner.model.attention_backend_manager.get_backend(
            self.runner.model.att_state_role,
            "decode",
            0,
            microbatch_index=state.microbatch_index,
        )
        outputs = []
        for q_nope in self.q_nope:
            inputs = MLADecodeAttInputs(q_nope=q_nope, q_rope=self.q_rope, kv_cache=self.cache)
            out = torch.empty(q_nope.shape, dtype=q_nope.dtype, device=q_nope.device)
            outputs.append(backend.forward(state, state.att_metadata[backend.att_config], inputs, out=out))
        return outputs

    def check(self, outputs, lengths) -> None:
        for q_nope, actual in zip(self.q_nope, outputs):
            q = torch.cat((q_nope, self.q_rope), dim=-1).float()
            for i, length in enumerate(lengths):
                rows = self.kv[self.token_map[i, :length].long(), 0].float()
                expected = ((q[i] @ rows.T) * SCALE).softmax(-1) @ rows[:, :LATENT]
                torch.testing.assert_close(actual[i], expected.to(actual.dtype), rtol=0.02, atol=0.012)


@pytest.mark.parametrize(argnames="kv_type", argvalues=["None", "nvfp4kv"])
def test_decode_graph_replays_new_lengths(start_args: Callable[..., ModelAttentionRunner], kv_type: str):
    from lightllm.common.basemodel.cuda_graph import CudaGraph

    if kv_type == "nvfp4kv" and (torch.cuda.get_device_capability() < (8, 9) or torch.version.hip):
        pytest.skip("NVFP4 requires E4M3 conversion")
    runner = start_args(overlap=False, kv_type=kv_type)
    graph = CudaGraph(BATCH, BATCH, BATCH, max_batch_size=BATCH, max_len_in_batch=CAPACITY)
    mb = _Microbatch(seed=0)
    if kv_type == "nvfp4kv":
        mb.pack_nvfp4()
    captured = mb.state(runner, (7, 5), 0, capture=True)
    if kv_type == "nvfp4kv":
        # Each metadata tensor is copied independently of the top-level replay inputs.
        for metadata in captured.att_metadata.values():
            assert all(t is not captured.b_req_idx and t is not captured.b_seq_len for t in vars(metadata).values())
    graph.capture_decode(lambda infer_states: (mb.forward(infer_states[0]),), (captured,))
    for lengths in [(150, 83), (31, 192), (1, 2)]:
        (outputs,) = graph.replay((mb.state(runner, lengths, 0, replay=True),))
        mb.check(outputs, lengths)


@pytest.mark.parametrize(argnames="kv_type", argvalues=["None", "nvfp4kv"])
def test_overlap_graph_keeps_microbatch_schedules_apart(start_args: Callable[..., ModelAttentionRunner], kv_type: str):
    from lightllm.common.basemodel.cuda_graph import CudaGraph

    if kv_type == "nvfp4kv" and (torch.cuda.get_device_capability() < (8, 9) or torch.version.hip):
        pytest.skip("NVFP4 requires E4M3 conversion")
    runner = start_args(overlap=True, kv_type=kv_type)
    graph = CudaGraph(BATCH, BATCH, BATCH, max_batch_size=BATCH, max_len_in_batch=CAPACITY)
    mbs = [_Microbatch(seed=1), _Microbatch(seed=2)]
    if kv_type == "nvfp4kv":
        for mb in mbs:
            mb.pack_nvfp4()

    def forward(infer_states):
        return mbs[0].forward(infer_states[0]), mbs[1].forward(infer_states[1])

    graph.capture_decode(
        forward,
        (
            mbs[0].state(runner, (7, 5), 0, capture=True),
            mbs[1].state(runner, (3, 9), 1, capture=True),
        ),
    )
    # Microbatches replay with different lengths, so a shared split schedule would mix them up.
    for lengths0, lengths1 in [((150, 83), (2, 177)), ((40, 40), (190, 1))]:
        outputs0, outputs1 = graph.replay(
            (
                mbs[0].state(runner, lengths0, 0, replay=True),
                mbs[1].state(runner, lengths1, 1, replay=True),
            )
        )
        mbs[0].check(outputs0, lengths0)
        mbs[1].check(outputs1, lengths1)
