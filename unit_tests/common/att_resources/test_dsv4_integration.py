"""通过模型工厂和生产 fused kernel 验证 V4 State 接入。"""

from lightllm.models.deepseek_v4.swa_prefill_workspace import SwaPrefillBuffer
import json
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention.state import AttentionStateManager
from lightllm.common.attention.state.bounded_att import FP8E8M0SlidingWindowState, NVFP4SlidingWindowState
from lightllm.common.attention.backend.manager import AttentionBackendManager
from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel
from lightllm.models.deepseek_v4.infer_struct import DeepseekV4InferStateInfo
from lightllm.utils.envs_utils import get_env_start_args


@pytest.fixture
def cache(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    kv_type = getattr(request, "param", "fp8kv_dsa")
    for key in ("LIGHTLLM_DP_WORLD_SIZE", "LIGHTLLM_CURRENT_RANK_IN_DP", "LIGHTLLM_CURRENT_DEVICE_ID"):
        monkeypatch.setenv(key, "1" if key.endswith("WORLD_SIZE") else "0")
    monkeypatch.setenv(
        "LIGHTLLM_START_ARGS",
        json.dumps(
            dict(
                llm_kv_type=kv_type,
                llm_prefill_att_backend=["fa3" if kv_type == "nvfp4kv" else "flashmla_sparse"],
                llm_decode_att_backend=["fa3" if kv_type == "nvfp4kv" else "flashmla_sparse"],
                page_size=256,
                pd_kv_page_size=256,
                run_mode="normal",
                enable_dp_prompt_cache_fetch=False,
                linear_att_hash_page_size=256,
                linear_att_page_block_num=8,
                cpu_cache_token_page_size=2048,
            )
        ),
    )
    get_env_start_args.cache_clear()
    config = dict(
        num_hidden_layers=3,
        compress_ratios=[4, 128, 0],
        head_dim=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        sliding_window=128,
        num_attention_heads=64,
    )
    args = SimpleNamespace(llm_kv_type=kv_type, page_size=256, mtp_step=3)
    manager = AttentionStateManager(request_capacity=3)
    for state in DeepseekV4TpPartModel.create_full_att_states(
        model_config=config,
        args=args,
        model_logical_layer_ids=(0, 1, 2),
    ):
        state.device = torch.device("cuda")
        manager.register_state("main", state)
    bounded = DeepseekV4TpPartModel.create_bounded_att_states(
        model_config=config,
        args=args,
        model_logical_layer_ids=(0, 1, 2),
        request_capacity=3,
        device="cuda",
    )
    for state in bounded:
        manager.register_state("main", state)
    window = next(state for state in bounded if isinstance(state, (FP8E8M0SlidingWindowState, NVFP4SlidingWindowState)))
    manager.finish_state_registration()
    manager.allocate_storage(token_capacity=8192, page_size=256, big_page_tokens=2048, small_page_capacity=2)

    class TestModel(SimpleNamespace):
        __hash__ = object.__hash__

    model = TestModel(
        att_state_manager=manager,
        attention_backend_manager=AttentionBackendManager(),
        has_vision=False,
        config=config,
        data_type=torch.bfloat16,
        tp_rank_=0,
        tp_world_size_=1,
        max_req_num=2,
        batch_max_tokens=2048,
        layers_infer=[SimpleNamespace(layer_num_=i) for i in range(3)],
        att_state_role="main",
        args=SimpleNamespace(
            run_mode="normal",
            llm_kv_type=kv_type,
            enable_prefill_microbatch_overlap=True,
            enable_decode_microbatch_overlap=True,
        ),
    )
    model.swa_prefill_buffer = SwaPrefillBuffer(model)
    yield manager, window, model
    torch.cuda.synchronize()
    get_env_start_args.cache_clear()


def make_infer(manager, window, infer_class=DeepseekV4InferStateInfo):
    infer = infer_class()
    infer.att_state_manager = manager
    infer.att_state_role = "main"
    infer.first_logical_layer_id = window.config.logical_layer_ids[0]
    return infer


def read_packed_rows(
    buffer: torch.Tensor,
    slots: torch.Tensor,
    page_tokens: int,
    data_bytes: int = 576,
    scale_bytes: int = 8,
):
    """独立参考读取 packed 数据/scale 分区，不复用 State 搬运算子。"""

    page_ids, rows = slots // page_tokens, slots % page_tokens
    data = rows[:, None] * data_bytes + torch.arange(data_bytes, device=slots.device)
    scale = page_tokens * data_bytes + rows[:, None] * scale_bytes + torch.arange(scale_bytes, device=slots.device)
    return torch.cat((buffer[page_ids[:, None], data], buffer[page_ids[:, None], scale]), dim=-1)


def test_infer_state_reads_owned_state_views(cache):
    manager, window, model = cache
    infer = make_infer(manager, window)
    assert infer.swa_state is window
    infer.is_prefill = False
    infer.dsv4_layer_compress_ratios = dict(enumerate(model.config["compress_ratios"]))
    for layer in range(3):
        swa, compressed = infer.get_att_kv(layer)
        assert swa.shape[1] == 74880
        assert (compressed is None) == (layer == 2)
        if layer != 2:
            assert infer.get_compressed_kv_state(layer) in manager.get_full_attention_states("main")
            assert compressed.data_ptr() == infer.get_compressed_kv_view(layer).kv.data_ptr()


@pytest.mark.parametrize(argnames="cache", argvalues=["fp8kv_dsa", "nvfp4kv"], indirect=True)
@pytest.mark.parametrize("ratio,layer,is_indexer", [(4, 0, False), (4, 0, True), (128, 1, False)])
def test_real_compressor_continues_after_checkpoint_restore(cache, ratio, layer, is_indexer):
    from lightllm.models.deepseek_v4.layer_infer.compressor import fused_compress
    from lightllm.models.deepseek_v4.workspace import DeepseekV4Workspace

    manager, window, _ = cache
    length, boundary = 1024, 512
    head_dim = 128 if is_indexer else 512
    workspace = DeepseekV4Workspace(SimpleNamespace(tp_world_size_=1, batch_max_tokens=length))
    if ratio == 128:
        workspace.c128_compress_scratch = torch.empty((1, length, head_dim), dtype=torch.float32, device="cuda")
    scores = torch.randn((length, head_dim * (4 if ratio == 4 else 2)), device="cuda")
    cos = torch.ones((length, 32), device="cuda")
    sin, weight = torch.zeros_like(cos), torch.ones(head_dim, device="cuda")
    slots = [torch.arange(offset, offset + length, dtype=torch.int32, device="cuda") for offset in (0, 2048)]

    def compress(req_idx, start, end, decode=False):
        infer = make_infer(manager, window)
        infer.dsv4_workspace = workspace
        positions = torch.arange(start, end, dtype=torch.int32, device="cuda")
        width = end - start
        infer.mem_index, infer.position_ids, infer.is_prefill = slots[req_idx][start:end], positions, not decode
        infer._dsv4_token_to_batch_idx = None if decode else torch.zeros(width, dtype=torch.int32, device="cuda")
        infer.b_req_idx = torch.full((width if decode else 1,), req_idx, dtype=torch.int32, device="cuda")
        infer.b_mtp_index = (
            torch.arange(width, dtype=torch.int32, device="cuda")
            if decode
            else torch.zeros(1, dtype=torch.int32, device="cuda")
        )
        infer.b_seq_len = positions + 1 if decode else torch.tensor([end], dtype=torch.int32, device="cuda")
        infer.b_ready_cache_len = None if decode else torch.tensor([start], dtype=torch.int32, device="cuda")
        infer.b_q_start_loc = None if decode else torch.zeros(1, dtype=torch.int32, device="cuda")
        return fused_compress(
            kv_score=scores[start:end],
            infer_state=infer,
            layer_idx=layer,
            norm_weight=weight,
            eps=1e-6,
            head_dim=head_dim,
            qk_rope_head_dim=64,
            compress_ratio=ratio,
            cos_table=cos,
            sin_table=sin,
            is_in_indexer=is_indexer,
        )

    reference = compress(0, 0, length)
    reference_kv = None if is_indexer else make_infer(manager, window).get_compressed_kv_view(layer).kv.clone()
    manager.reset_bounded_att_state([0, 1])
    compress(0, 0, boundary - 2)
    compress(0, boundary - 2, boundary)
    manager.save_bounded_att_runtime_to_pages([0], [boundary], "small", [0])
    manager.restore_bounded_att_runtime_from_pages([1], [boundary], "small", [0])
    for start, end in ((boundary, 768), (768, length - 4), (length - 4, length)):
        output = compress(1, start, end, decode=end == length)
        if is_indexer:
            closed = (torch.arange(start, end, device="cuda") + 1) % ratio == 0
            torch.testing.assert_close(output[closed], reference[start:end][closed], rtol=0, atol=0)
    if not is_indexer:
        actual = make_infer(manager, window).get_compressed_kv_view(layer).kv
        source = slots[0][boundary + ratio - 1 : length : ratio].long() // ratio
        target = slots[1][boundary + ratio - 1 : length : ratio].long() // ratio
        data_bytes = window.config.kv_data_bytes
        scale_bytes = window.config.kv_bytes - data_bytes
        torch.testing.assert_close(
            read_packed_rows(
                buffer=reference_kv,
                slots=source,
                page_tokens=256 // ratio,
                data_bytes=data_bytes,
                scale_bytes=scale_bytes,
            ),
            read_packed_rows(
                buffer=actual,
                slots=target,
                page_tokens=256 // ratio,
                data_bytes=data_bytes,
                scale_bytes=scale_bytes,
            ),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize(
    argnames="cache,v41", argvalues=[("fp8kv_dsa", False), ("fp8kv_dsa", True), ("nvfp4kv", False)], indirect=["cache"]
)
def test_long_prefill_keeps_swa_prefix_and_runtime_tail(cache, v41):
    from lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer import DeepseekV4TransformerLayerInfer
    from lightllm.models.deepseek_v4.triton_kernel.norm_rope import fused_kv_norm_rope_to_swa
    from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo
    from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import DeepseekV41TransformerLayerInfer

    manager, window, model = cache
    data_bytes = window.config.kv_data_bytes
    scale_bytes = window.config.kv_bytes - data_bytes
    page_bytes = window.config.get_packed_kv_bytes(token_count=128)
    reference = torch.zeros((17, page_bytes), dtype=torch.uint8, device="cuda")
    kv = torch.randn((2048, 512), dtype=torch.bfloat16, device="cuda")
    weight, angles = torch.randn(512, dtype=torch.bfloat16, device="cuda"), torch.randn((2048, 32), device="cuda")
    cos, sin = angles.cos(), angles.sin()
    layer_class = DeepseekV41TransformerLayerInfer if v41 else DeepseekV4TransformerLayerInfer
    infer_class = DeepseekV41InferStateInfo if v41 else DeepseekV4InferStateInfo
    layer = layer_class.__new__(layer_class)
    layer.layer_num_, layer.eps_, layer.rope = 2, 1e-6, SimpleNamespace(cos_cached=cos, sin_cached=sin)
    for start, end in ((0, 255), (255, 641), (641, 1100), (1100, 2048)):
        infer = make_infer(manager, window, infer_class)
        positions = torch.arange(start, end, device="cuda", dtype=torch.int32)
        infer.is_prefill, infer.position_ids, infer.microbatch_index = True, positions, 0
        infer.b_req_idx = torch.zeros(1, dtype=torch.int32, device="cuda")
        infer.b_ready_cache_len, infer.b_seq_len = (
            torch.tensor([value], dtype=torch.int32, device="cuda") for value in (start, end)
        )
        prefill = model.swa_prefill_buffer.prepare(infer_state=infer)
        infer.swa_prefill_workspace = prefill
        infer.dsv4_layer_compress_ratios = dict(enumerate(model.config["compress_ratios"]))
        infer.dsv4_sparse_req_idx = torch.zeros_like(positions)
        infer._dsv4_token_to_batch_idx = torch.zeros_like(positions)
        infer._init_swa_metadata(model)
        layer._norm_rope_and_cache_kv(kv[start:end], infer, SimpleNamespace(kv_norm_=SimpleNamespace(weight=weight)))
        fused_kv_norm_rope_to_swa(
            kv[start:end],
            weight,
            eps=1e-6,
            cos_table=cos,
            sin_table=sin,
            position_ids=positions,
            swa_write_slots=positions,
            swa_kv_buffer=reference,
            swa_page_token_num=128,
            bf16_rounding=v41,
            kv_quant_mode="nvfp4" if isinstance(window, NVFP4SlidingWindowState) else "fp8",
        )
        visible = torch.arange(max(0, start - 127), end, device="cuda")
        offset = prefill.swa_prefill_workspace_offsets[0] + visible - max(0, start - 127) // 128 * 128
        actual = read_packed_rows(
            buffer=prefill.swa_buffer[2].view(-1, page_bytes),
            slots=offset.long(),
            page_tokens=128,
            data_bytes=data_bytes,
            scale_bytes=scale_bytes,
        )
        torch.testing.assert_close(
            actual=actual[:, :-1],
            expected=read_packed_rows(
                buffer=reference, slots=visible, page_tokens=128, data_bytes=data_bytes, scale_bytes=scale_bytes
            )[:, :-1],
            rtol=0,
            atol=0,
        )
        tail = torch.arange(max(0, end - window.config.window_size), end, device="cuda")
        actual = read_packed_rows(
            buffer=window.swa_buffer[2, 0].view(-1, page_bytes),
            slots=tail % window.swa_capacity_tokens,
            page_tokens=128,
            data_bytes=data_bytes,
            scale_bytes=scale_bytes,
        )
        torch.testing.assert_close(
            actual=actual[:, :-1],
            expected=read_packed_rows(
                buffer=reference, slots=tail, page_tokens=128, data_bytes=data_bytes, scale_bytes=scale_bytes
            )[:, :-1],
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize(argnames="cache", argvalues=["fp8kv_dsa", "nvfp4kv"], indirect=True)
@pytest.mark.parametrize("draft_kind", ["mtp", "dspark"])
def test_models_prepare_owned_states_in_one_manager(cache, draft_kind, monkeypatch):
    from contextlib import nullcontext
    from lightllm.common.basemodel.basemodel import TpPartBaseModel
    from lightllm.models.deepseek_v4 import model as model_module
    from lightllm.models.deepseek_v4.workspace import DeepseekV4Workspace
    from lightllm.models.deepseek_v4_mtp.model import DeepseekV4MTPModel
    from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel

    _, _, model = cache
    kv_type = model.args.llm_kv_type
    config = dict(
        model.config,
        compress_ratios=[4, 128, 0, 0, 0],
        dspark_target_layer_ids=[0, 1],
        dspark_block_size=4,
        dspark_noise_token_id=1,
        dspark_markov_rank=4,
    )
    args = SimpleNamespace(
        llm_kv_type=kv_type,
        page_size=256,
        mtp_step=3,
        mtp_mode="vanilla_with_att",
        run_mode="decode",
        enable_prefill_microbatch_overlap=False,
        enable_decode_microbatch_overlap=False,
    )
    main = DeepseekV4TpPartModel.__new__(DeepseekV4TpPartModel)
    main.config, main.args, main.max_req_num, main.tp_rank_, main.tp_world_size_ = config, args, 2, 0, 1
    main.batch_max_tokens = 2048
    main.data_type = torch.bfloat16
    main.layers_infer = [SimpleNamespace(layer_num_=i) for i in range(3)]
    main.torch_memory_saver = SimpleNamespace(region=lambda **kwargs: nullcontext())
    att_state_manager = AttentionStateManager(request_capacity=main.max_req_num + 1)
    attention_backend_manager = AttentionBackendManager()
    main.bind_att_manager(
        att_state_manager=att_state_manager,
        attention_backend_manager=attention_backend_manager,
    )
    main.prepare_attention_states()
    cls = DeepseekV4MTPModel if draft_kind == "mtp" else DeepseekV4DSparkModel
    drafts = []
    for index in range(2 if draft_kind == "mtp" else 1):
        draft = cls.__new__(cls)
        draft.main_model, draft.mtp_previous_draft_models = main, drafts.copy()
        draft.config = cls.normalize_model_config(config)
        assert draft.config == cls.normalize_model_config(draft.config)
        draft.args, draft.max_req_num, draft.tp_rank_, draft.tp_world_size_ = args, 2, 0, 1
        draft.batch_max_tokens = main.batch_max_tokens
        draft.data_type = main.data_type
        draft.torch_memory_saver = main.torch_memory_saver
        first_layer = 3 + sum(len(model.layers_infer) for model in drafts)
        draft.layers_infer = [
            SimpleNamespace(layer_num_=first_layer + i) for i in range(draft.config["num_hidden_layers"])
        ]
        draft.bind_att_manager(
            att_state_manager=att_state_manager,
            attention_backend_manager=attention_backend_manager,
        )
        draft.prepare_attention_states()
        drafts.append(draft)
    manager = main.att_state_manager
    assert all(model.att_state_manager is manager for model in drafts)
    manager.finish_state_registration()
    manager.allocate_storage(token_capacity=8192, page_size=256, big_page_tokens=2048, small_page_capacity=2)
    assert len(manager.get_full_attention_states()) == 2
    assert len(manager.get_bounded_attention_states()) == len(drafts) + 4

    monkeypatch.setattr(model_module, "get_env_start_args", lambda: args)
    monkeypatch.setattr(TpPartBaseModel, "_init_att_backend", lambda model: None)
    main.dsv4_workspace = DeepseekV4Workspace(main)
    for model in (main, *drafts):
        model.data_type = torch.bfloat16
        for layer in model.layers_infer:
            layer.compress_ratio = config["compress_ratios"][layer.layer_num_] if model is main else 0
        model._init_att_backend()
        states = manager.get_bounded_attention_states(model.att_state_role)
        state = next(item for item in states if isinstance(item, (FP8E8M0SlidingWindowState, NVFP4SlidingWindowState)))
        from lightllm.models.deepseek_v4.config import create_swa_config

        assert state.config == create_swa_config(
            model_config=model.config,
            model_logical_layer_ids=tuple(layer.layer_num_ for layer in model.layers_infer),
            tp_rank=model.tp_rank_,
            tp_world_size=model.tp_world_size_,
            kv_type=kv_type,
        )
        assert state.config.logical_layer_ids == tuple(layer.layer_num_ for layer in model.layers_infer)
        assert state.swa_buffer.is_cuda
        if model is not main:
            assert len(states) == 1
