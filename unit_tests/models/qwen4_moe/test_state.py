from dataclasses import replace
import json

import pytest
import torch

from lightllm.common.attention.state import AttentionStateManager
from lightllm.common.attention.state.bounded_att.ple import PLEState, PLEStateConfig
from lightllm.common.attention.state.bounded_att.window_compressor import (
    WindowCompressorStateConfig,
    create_window_compressor_state,
)
from lightllm.common.attention.state.full_att.qsa import (
    FP8PerHeadQSAAttentionConfig,
    FP8PerHeadQSAFullAttentionState,
    FP8PerTensorQSAFullAttentionState,
    QSAFullAttentionState,
)
from lightllm.common.attention.state.types import StateTransferLayout
from lightllm.models.qwen4_moe.infer_struct import PackedBatchMetadata
from lightllm.models.qwen4_moe.model import Qwen4MoeTpPartModel
from lightllm.models.qwen4_moe.triton_kernel.input_metadata import gather_qsa_cos_sin
from lightllm.models.qwen4_moe.triton_kernel.ple import add_ple_convolution_, update_ple_history
from lightllm.utils.envs_utils import get_env_start_args

from .helpers import qwen4_config, write_kv_calibration

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def transfer_page(state, regions, page_tokens, device):
    layout = StateTransferLayout(
        state.state_name,
        page_tokens,
        16,
        16 + regions[-1].byte_end,
        tuple(replace(region, byte_start=region.byte_start + 16, byte_end=region.byte_end + 16) for region in regions),
    )
    pages = torch.full((2, layout.byte_end + 16), 91, dtype=torch.uint8, device=device, pin_memory=device == "cpu")
    return pages, layout


@pytest.mark.parametrize(
    ("kv_type", "state_cls", "storage_dtype", "state_type"),
    [
        ("None", QSAFullAttentionState, torch.bfloat16, "qsa_gqa_bf16_h2_d16_c4"),
        ("fp8kv_spt", FP8PerTensorQSAFullAttentionState, torch.uint8, "qsa_gqa_fp8_static_per_tensor_h2_d16_c4"),
    ],
)
def test_qsa_kv_and_compact_pool_transfer(
    config, runtime_start_args, tmp_path, kv_type, state_cls, storage_dtype, state_type
):
    args = get_env_start_args()
    args.data_type, args.page_size, args.llm_kv_type = "bfloat16", 4, kv_type
    args.cpu_cache_token_page_size = args.pd_kv_page_size = 8
    fp8 = kv_type == "fp8kv_spt"
    k_scale, v_scale = 0.0625, 0.125
    if fp8:
        (tmp_path / "config.json").write_text(json.dumps(config))
        args.model_dir = str(tmp_path)
        args.kv_quant_calibration_config_path = write_kv_calibration(tmp_path, config, [[k_scale, v_scale]])

    def allocate():
        (state,) = Qwen4MoeTpPartModel.create_full_att_states(config, args, (0, 1))
        manager = AttentionStateManager(request_capacity=1)
        manager.register_state("main", state)
        manager.finish_state_registration()
        manager.load_full_att_calibration(args)
        state.device = torch.device("cuda")
        state.allocate_storage(16)
        return state

    def bytes_at(state):
        return tuple(t.view(torch.uint8) for t in (state.k_storage, state.v_storage, state.indexer_k_storage))

    source, target = allocate(), allocate()
    assert type(source) is state_cls
    assert source.get_state_type() == state_type
    src = torch.arange(0, 8, device="cuda", dtype=torch.int32)
    dst = torch.arange(8, 16, device="cuda", dtype=torch.int32)
    kv = torch.randn(8, 4, config["head_dim"], device="cuda", dtype=torch.bfloat16)
    source.write_full_att_kv(1, src, kv)
    key, value, pooled = source.get_layer_view(1)
    assert pooled.shape == (5, 16) and pooled.dtype == torch.bfloat16
    pooled.normal_()
    assert key.dtype == value.dtype == storage_dtype
    expected_key, expected_value = kv.chunk(2, dim=1)
    if fp8:
        key, value = key.view(torch.float8_e4m3fn), value.view(torch.float8_e4m3fn)
        expected_key = (expected_key.float() / k_scale).to(key.dtype)
        expected_value = (expected_value.float() / v_scale).to(value.dtype)
    torch.testing.assert_close(key[:8].float(), expected_key.float(), atol=0, rtol=0)
    torch.testing.assert_close(value[:8].float(), expected_value.float(), atol=0, rtol=0)
    expected = tuple(t[:, src] for t in bytes_at(source))

    target.copy_tokens_from_dp(src, dst, source)
    for actual, wanted in zip(bytes_at(target), expected):
        torch.testing.assert_close(actual[:, dst], wanted)
    for device, regions in (("cpu", source.get_cpu_transfer_regions()), ("cuda", source.get_pd_transfer_regions())):
        pages, layout = transfer_page(source, regions, 8, device)
        for actual in bytes_at(target):
            actual.fill_(173)
        if device == "cpu":
            source.write_to_cpu(src, pages, [1], layout)
            target.read_from_cpu(pages, [1], dst, layout)
        else:
            source.write_to_pd_page(src, pages, 1, layout)
            target.read_from_pd_page(pages, dst, 1, layout)
        torch.cuda.synchronize()
        for actual, wanted in zip(bytes_at(target), expected):
            torch.testing.assert_close(actual[:, dst], wanted)
            assert (actual[:, :8] == 173).all()
        assert (pages[0] == 91).all() and (pages[:, :16] == 91).all()


def test_qsa_fp8_per_head_state_calibration_and_transfers(config, runtime_start_args, tmp_path):
    args = get_env_start_args()
    args.data_type, args.page_size = "bfloat16", 4
    args.cpu_cache_token_page_size = args.pd_kv_page_size = 8
    calibration_path = tmp_path / "per_head_calibration.json"
    scales = [[0.0625, 0.03125, 0.125, 0.25]]
    calibration_path.write_text(
        json.dumps(
            {
                "quant_type": "per_head",
                "num_layers": 1,
                "num_head": 2,
                "scales": scales,
                "scales_shape": [1, 4],
            }
        )
    )
    args.kv_quant_calibration_config_path = str(calibration_path)

    def allocate():
        state = FP8PerHeadQSAFullAttentionState(
            layout_config=FP8PerHeadQSAAttentionConfig(
                logical_layer_groups=((1,),),
                global_head_num=config["num_key_value_heads"],
                head_dim=config["head_dim"],
                indexer_dtype=torch.bfloat16,
                indexer_dim=config["indexer_head_dim"],
                pool_slot_stride=4,
            ),
            page_size=4,
        )
        manager = AttentionStateManager(request_capacity=1)
        manager.register_state("main", state)
        manager.finish_state_registration()
        manager.load_full_att_calibration(args)
        state.device = torch.device("cuda")
        state.allocate_storage(16)
        return state

    def bytes_at(state):
        return tuple(t.view(torch.uint8) for t in (state.k_storage, state.v_storage, state.indexer_k_storage))

    source, target = allocate(), allocate()
    assert source.get_state_type() == "qsa_gqa_fp8_static_per_head_h2_d16_c4"
    torch.testing.assert_close(
        source.get_kv_descales(logical_layer_id=1),
        torch.tensor([[0.0625, 0.03125], [0.125, 0.25]], device="cuda", dtype=torch.float32),
        atol=0,
        rtol=0,
    )
    src = torch.arange(0, 8, device="cuda", dtype=torch.int32)
    dst = torch.arange(8, 16, device="cuda", dtype=torch.int32)
    kv = torch.randn(8, 4, config["head_dim"], device="cuda", dtype=torch.bfloat16)
    source.write_full_att_kv(1, src, kv)
    key, value, pooled = source.get_layer_view(1)
    assert pooled.shape == (5, 16) and pooled.dtype == torch.bfloat16
    pooled.normal_()
    expected_key, expected_value = kv.chunk(2, dim=1)
    k_scale = torch.tensor([0.0625, 0.03125], device="cuda", dtype=torch.float32)[None, :, None]
    v_scale = torch.tensor([0.125, 0.25], device="cuda", dtype=torch.float32)[None, :, None]
    torch.testing.assert_close(
        key.view(torch.float8_e4m3fn)[:8].float(),
        (expected_key.float() / k_scale).to(torch.float8_e4m3fn).float(),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        value.view(torch.float8_e4m3fn)[:8].float(),
        (expected_value.float() / v_scale).to(torch.float8_e4m3fn).float(),
        atol=0,
        rtol=0,
    )
    expected = tuple(t[:, src] for t in bytes_at(source))
    target.copy_tokens_from_dp(src, dst, source)
    for actual, wanted in zip(bytes_at(target), expected):
        torch.testing.assert_close(actual[:, dst], wanted)
    for device, regions in (("cpu", source.get_cpu_transfer_regions()), ("cuda", source.get_pd_transfer_regions())):
        pages, layout = transfer_page(source, regions, 8, device)
        for actual in bytes_at(target):
            actual.fill_(173)
        if device == "cpu":
            source.write_to_cpu(src, pages, [1], layout)
            target.read_from_cpu(pages, [1], dst, layout)
        else:
            source.write_to_pd_page(src, pages, 1, layout)
            target.read_from_pd_page(pages, dst, 1, layout)
        torch.cuda.synchronize()
        for actual, wanted in zip(bytes_at(target), expected):
            torch.testing.assert_close(actual[:, dst], wanted)


@pytest.mark.parametrize("length", [3, 13])
def test_qsa_tail_restores_across_different_mtp_window_sizes(length, runtime_start_args):
    get_env_start_args().cpu_cache_token_page_size = 512
    compressor_config = WindowCompressorStateConfig(
        logical_layer_ids=(1,),
        window_size=4,
        compress_stride=4,
        state_dim=16 + 2 * 4,
        target="indexer",
        dtype=torch.bfloat16,
        tp_rank=0,
        tp_world_size=1,
    )
    source = create_window_compressor_state(config=compressor_config, request_capacity=4, mtp_step=3, device="cuda")
    target = create_window_compressor_state(config=compressor_config, request_capacity=4, mtp_step=1, device="cuda")
    source.buffer.normal_()
    pages, layout = transfer_page(source, source.get_pd_transfer_regions(), None, "cuda")
    source.write_to_pd_page(1, pages, 1, length, layout)
    target.read_from_pd_page(pages, 2, 1, length, layout)
    for position in range(length - 4, length):
        actual = target.buffer[:, 2, position % 5]
        expected = source.buffer[:, 1, position % 7] if position >= 0 else torch.zeros_like(actual)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not source.get_cpu_transfer_regions()


def test_ple_prefix_and_pd_dp_restore_convolution_history():
    config = PLEStateConfig((0, 2), 6, 8, torch.bfloat16)
    source, target = [PLEState(config, 4, mtp_step=step, device="cuda") for step in (1, 2)]
    for state in (source, target):
        state.initialize_page_pools(3, device="cuda", pin_memory=False)
    source.conv_input_history[:, 1].normal_()
    target.mtp_state_index.fill_(2)
    history_len = config.conv_history_len

    def check(dest_req):
        torch.testing.assert_close(
            target.conv_input_history[:, dest_req, :history_len], source.conv_input_history[:, 1, :history_len]
        )
        assert target.mtp_state_index[dest_req].item() == 0

    source.save_bounded_att_runtime_to_pages([1], [8], "big", [0])
    pages, layout = transfer_page(source, source.get_cpu_transfer_regions(), None, "cpu")
    source.write_state_pages_to_cpu("big", [0], pages, [1], layout)
    target.read_state_pages_from_cpu(pages, [1], [1], layout)
    target.restore_bounded_att_runtime_from_pages([0], [8], "big", [1])
    check(0)
    target.reset_bounded_att_state([0])
    target.copy_big_pages_from_dp([0], [2], source)
    target.restore_bounded_att_runtime_from_pages([0], [8], "big", [2])
    check(0)
    target.copy_runtime_state_from_dp([1], [2], source)
    check(2)
    pages, layout = transfer_page(source, source.get_pd_transfer_regions(), None, "cuda")
    source.write_to_pd_page(1, pages, 1, 8, layout)
    target.read_from_pd_page(pages, 1, 1, 8, layout)
    check(1)


@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "interleaved,axes",
    [
        (True, [0, 1, 2] * 10 + [0, 1]),
        (False, [0] * 11 + [1] * 11 + [2] * 10),
    ],
)
def test_gather_qsa_cos_sin(position_dtype, interleaved, axes):
    cos, sin = torch.randn(2, 256, 32, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(0, 256, (3, 13), device="cuda", dtype=position_dtype)

    actual_cos, actual_sin = gather_qsa_cos_sin(
        cos, sin, positions, mrope_section=(11, 11, 10), is_interleaved=interleaved
    )

    rows = positions[axes].T.long()
    cols = torch.arange(32, device="cuda")
    torch.testing.assert_close(actual_cos, cos[rows, cols], atol=0, rtol=0)
    torch.testing.assert_close(actual_sin, sin[rows, cols], atol=0, rtol=0)


def test_ple_prefill_updates_only_active_histories():
    state = PLEState(PLEStateConfig((0, 2), 3, 128, torch.bfloat16), 5, device="cuda")
    state.conv_input_history.normal_()
    expected_conv = state.conv_input_history.clone()

    requests = torch.tensor([2, 0, 1, 4], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([7, 4, 1, 1], device="cuda", dtype=torch.int32)
    query_lengths = torch.tensor([1, 4, 1, 1], device="cuda", dtype=torch.int32)
    meta = PackedBatchMetadata.prepare(requests, lengths, query_lengths, 7, 4, segment_capacity=6)
    inputs = torch.randn(7, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((128, 4), device="cuda", dtype=torch.bfloat16)
    weight[:, 0] = 1.0
    gated = torch.zeros_like(inputs)
    add_ple_convolution_(
        conv_inputs=inputs,
        weight=weight,
        b1_cu_q_seq_len=meta.b1_cu_q_seq_len,
        active_req_idx=meta.active_rows,
        active_kv_seq_len=meta.key_lengths,
        request_conv_history=state.get_layer_view(2),
        mtp_state_index=None,
        reset_empty_prefix=True,
        dilation=1,
        gated=gated,
    )
    # Segment 0 (req=2, cached prefix) uses stored history row 0; segment 2 (req=1, empty prefix) reads 0.
    torch.testing.assert_close(gated[0], torch.nn.functional.silu(expected_conv[1, 2, 0]), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(gated[5], torch.zeros_like(gated[5]), atol=0, rtol=0)
    update_ple_history(
        inputs=inputs,
        b1_cu_q_seq_len=meta.b1_cu_q_seq_len,
        active_requests=meta.active_rows,
        active_kv_seq_lengths=meta.key_lengths,
        request_history=state.get_layer_view(2),
        history_len=state.config.conv_history_len,
        mtp_state_index=None,
        reset_empty_prefix=True,
        speculative=False,
    )

    expected_conv[1, 2] = torch.cat((expected_conv[1, 2, 1:], inputs[:1]))
    expected_conv[1, 0] = inputs[2:5]
    expected_conv[1, 1, :-1].zero_()
    expected_conv[1, 1, -1] = inputs[5]
    torch.testing.assert_close(state.conv_input_history, expected_conv, atol=0, rtol=0)


def test_ple_graph_stages_then_commits_only_accepted_tokens():
    dtype = torch.bfloat16
    state = PLEState(PLEStateConfig((0,), 3, 8, dtype), 4, mtp_step=2, device="cuda")
    request_conv_history = state.get_layer_view(0)[:, :3]
    request_conv_history.normal_()
    before_conv = request_conv_history.clone()

    def tensor(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    requests = tensor([2, 2, 2, 0, 0, 3])
    counts = tensor([3, 2, 1])
    meta = PackedBatchMetadata.prepare(requests, tensor([7, 8, 9, 11, 12, 1]), None, 6, 3, decode=True)
    inputs = torch.randn(6, 8, device="cuda", dtype=dtype)
    weight = torch.zeros((8, 4), device="cuda", dtype=dtype)
    weight[:, 0] = 1.0
    gated = torch.zeros_like(inputs)

    def stage():
        gated.zero_()
        add_ple_convolution_(
            conv_inputs=inputs,
            weight=weight,
            b1_cu_q_seq_len=meta.b1_cu_q_seq_len,
            active_req_idx=meta.active_rows,
            active_kv_seq_len=meta.key_lengths,
            request_conv_history=state.get_layer_view(0),
            mtp_state_index=state.mtp_state_index,
            reset_empty_prefix=False,
            dilation=1,
            gated=gated,
        )
        update_ple_history(
            inputs=inputs,
            b1_cu_q_seq_len=meta.b1_cu_q_seq_len,
            active_requests=meta.active_rows,
            active_kv_seq_lengths=meta.key_lengths,
            request_history=state.get_layer_view(0),
            history_len=state.config.conv_history_len,
            mtp_state_index=state.mtp_state_index,
            reset_empty_prefix=False,
            speculative=True,
        )

    stage()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage()
    request_conv_history.copy_(before_conv)
    state.mtp_state_index.zero_()
    request_ids, accepted_steps = tensor([2, 0, 3]), tensor([2, 1, 1])
    window_req2, window_req0 = before_conv[2], before_conv[0]
    history_view = state.get_layer_view(0)
    for _ in range(2):
        inputs.add_(0.125)
        expected_gate_req2_tok0 = torch.nn.functional.silu(window_req2[0])
        expected_gate_req0_tok0 = torch.nn.functional.silu(window_req0[0])
        graph.replay()
        torch.testing.assert_close(gated[0], expected_gate_req2_tok0, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(gated[3], expected_gate_req0_tok0, atol=1e-2, rtol=1e-2)
        state.commit_bounded_att_state(request_ids, accepted_steps, counts)
        window_req2 = torch.cat((window_req2[-1:], inputs[:2]))
        window_req0 = torch.cat((window_req0[-2:], inputs[3:4]))
        offset2 = int(state.mtp_state_index[2].item())
        offset0 = int(state.mtp_state_index[0].item())
        torch.testing.assert_close(history_view[2, offset2 : offset2 + 3], window_req2, atol=0, rtol=0)
        torch.testing.assert_close(history_view[0, offset0 : offset0 + 3], window_req0, atol=0, rtol=0)
    torch.testing.assert_close(request_conv_history[1::2], before_conv[1::2])
    graph.reset()
