from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.basemodel.moe_route_info_manager import MoeRouteInfoManager, get_moe_capture_callback


def _skip_without_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for moe route info capture.")


def test_get_moe_capture_callback_uses_global_manager(monkeypatch):
    calls = []

    class _Manager:
        def is_buffer_initialized(self):
            return True

        def get_moe_capture_callback(self, layer_index, mem_indexes):
            calls.append((layer_index, mem_indexes))
            return "callback"

    mem_indexes = object()
    infer_state = SimpleNamespace(mem_index=mem_indexes)
    monkeypatch.setattr(MoeRouteInfoManager, "_instance", _Manager())

    assert get_moe_capture_callback(infer_state, 7) == "callback"
    assert calls == [(7, mem_indexes)]


class TestMoeRouteInfoManager:
    def test_capture_and_extract_basic(self):
        _skip_without_cuda()

        manager = MoeRouteInfoManager(
            num_moe_layers=4,
            topk=8,
            dtype_id=1,
        )
        manager.init_capture_buffer(kv_cache_size=1024)
        mem_indexes = torch.arange(100, 110, device="cuda")
        expected = np.zeros((10, 4, 8), dtype=np.uint8)

        for layer_idx in range(4):
            topk_ids = torch.randint(0, 64, (10, 8), device="cuda")
            manager.get_moe_capture_callback(layer_idx, mem_indexes)(topk_ids)
            expected[:, layer_idx, :] = topk_ids.cpu().numpy().astype(np.uint8)

        result = manager.extract(mem_indexes)
        assert result.shape == (10, 4, 8)
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, expected)

    def test_capture_writes_to_correct_kv_positions(self):
        _skip_without_cuda()

        manager = MoeRouteInfoManager(
            num_moe_layers=2,
            topk=4,
            dtype_id=1,
        )
        manager.init_capture_buffer(kv_cache_size=256)
        mem_indexes = torch.tensor([10, 50, 200], device="cuda")
        topk_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], device="cuda")
        topk_ids_layer1 = topk_ids + 20

        manager.get_moe_capture_callback(0, mem_indexes)(topk_ids)
        manager.get_moe_capture_callback(1, mem_indexes)(topk_ids_layer1)

        result = manager.extract(mem_indexes)
        np.testing.assert_array_equal(result[:, 0, :], topk_ids.cpu().numpy().astype(np.uint8))
        np.testing.assert_array_equal(result[:, 1, :], topk_ids_layer1.cpu().numpy().astype(np.uint8))

    def test_capture_maps_transformer_layer_num_to_routing_slot(self):
        _skip_without_cuda()

        manager = MoeRouteInfoManager(
            num_moe_layers=2,
            topk=2,
            dtype_id=1,
            layer_index_to_moe_index={3: 0, 7: 1},
        )
        manager.init_capture_buffer(kv_cache_size=256)
        mem_indexes = torch.tensor([10, 11], device="cuda")
        ids_layer3 = torch.tensor([[1, 2], [3, 4]], device="cuda")
        ids_layer7 = torch.tensor([[5, 6], [7, 8]], device="cuda")

        manager.get_moe_capture_callback(3, mem_indexes)(ids_layer3)
        manager.get_moe_capture_callback(7, mem_indexes)(ids_layer7)
        assert manager.get_moe_capture_callback(4, mem_indexes) is None

        result = manager.extract(mem_indexes)
        np.testing.assert_array_equal(result[:, 0, :], ids_layer3.cpu().numpy().astype(np.uint8))
        np.testing.assert_array_equal(result[:, 1, :], ids_layer7.cpu().numpy().astype(np.uint8))

    def test_capture_rejects_unexpected_topk_width(self):
        _skip_without_cuda()

        manager = MoeRouteInfoManager(
            num_moe_layers=1,
            topk=2,
            dtype_id=1,
        )
        manager.init_capture_buffer(kv_cache_size=256)
        mem_indexes = torch.tensor([10, 11], device="cuda")
        topk_ids_with_shared_expert = torch.tensor([[1, 2, 32], [3, 4, 32]], device="cuda")

        with pytest.raises(AssertionError):
            manager.get_moe_capture_callback(0, mem_indexes)(topk_ids_with_shared_expert)

    def test_cuda_graph_replay_uses_copied_mem_indexes(self):
        _skip_without_cuda()

        manager = MoeRouteInfoManager(
            num_moe_layers=1,
            topk=2,
            dtype_id=1,
        )
        manager.init_capture_buffer(kv_cache_size=256)
        graph_infer_state = InferStateInfo()
        graph_infer_state.mem_index = torch.tensor([10, 11], device="cuda")
        moe_capture_callback = manager.get_moe_capture_callback(0, graph_infer_state.mem_index)
        topk_ids = torch.tensor([[1, 2], [3, 4]], device="cuda")

        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            moe_capture_callback(topk_ids)

        graph.replay()
        result = manager.extract(graph_infer_state.mem_index)
        np.testing.assert_array_equal(result[:, 0, :], topk_ids.cpu().numpy().astype(np.uint8))

        new_infer_state = InferStateInfo()
        new_infer_state.mem_index = torch.tensor([20, 21], device="cuda")
        new_topk_ids = torch.tensor([[5, 6], [7, 8]], device="cuda")
        graph_infer_state.copy_for_cuda_graph(new_infer_state)
        topk_ids.copy_(new_topk_ids)

        graph.replay()

        result = manager.extract(new_infer_state.mem_index)
        np.testing.assert_array_equal(result[:, 0, :], new_topk_ids.cpu().numpy().astype(np.uint8))

    def test_microbatch_isolation(self):
        _skip_without_cuda()

        manager = MoeRouteInfoManager(
            num_moe_layers=1,
            topk=4,
            dtype_id=1,
        )
        manager.init_capture_buffer(kv_cache_size=256)
        mem0 = torch.tensor([10, 11], device="cuda")
        mem1 = torch.tensor([20, 21], device="cuda")
        ids_0 = torch.ones((2, 4), dtype=torch.int64, device="cuda")
        ids_1 = torch.ones((2, 4), dtype=torch.int64, device="cuda") * 2

        capture0 = manager.get_moe_capture_callback(0, mem0)
        capture1 = manager.get_moe_capture_callback(0, mem1)
        capture0(ids_0)
        capture1(ids_1)

        result0 = manager.extract(mem0)
        result1 = manager.extract(mem1)
        assert result0[0, 0, 0] == 1
        assert result1[0, 0, 0] == 2

    def test_dtype_selection_uint8(self):
        manager = MoeRouteInfoManager(
            num_moe_layers=1,
            topk=2,
            dtype_id=1,
        )
        assert manager.get_torch_dtype() == torch.uint8
        assert manager.get_np_dtype() == np.uint8
        assert manager.dtype_id == 1
        assert not manager.is_buffer_initialized()

    def test_dtype_selection_int16(self):
        manager = MoeRouteInfoManager(
            num_moe_layers=1,
            topk=2,
            dtype_id=2,
        )
        assert manager.get_torch_dtype() == torch.int16
        assert manager.get_np_dtype() == np.int16
        assert manager.dtype_id == 2
        assert not manager.is_buffer_initialized()

    def test_extract_preserves_uint8_values(self):
        _skip_without_cuda()

        manager = MoeRouteInfoManager(
            num_moe_layers=1,
            topk=4,
            dtype_id=1,
        )
        manager.init_capture_buffer(kv_cache_size=64)
        mem_indexes = torch.tensor([0, 1, 2], device="cuda")
        topk_ids = torch.tensor([[10, 20, 30, 40], [50, 60, 63, 1], [0, 5, 255, 3]], device="cuda")

        manager.get_moe_capture_callback(0, mem_indexes)(topk_ids)

        result = manager.extract(mem_indexes)
        np.testing.assert_array_equal(result[:, 0, :], topk_ids.cpu().numpy().astype(np.uint8))

    def test_routing_buffer_and_pointer_shape(self):
        _skip_without_cuda()

        manager = MoeRouteInfoManager(
            num_moe_layers=48,
            topk=8,
            dtype_id=1,
        )
        assert not manager.is_buffer_initialized()
        manager.init_capture_buffer(kv_cache_size=2048)
        assert manager.routing_buffer.shape == (2048, 48, 8)
        assert manager.routing_buffer.dtype == torch.uint8
        assert manager.routing_buffer.device.type == "cpu"
        assert manager.routing_buffer.is_pinned()
        assert manager.routing_buffer_ptr.shape == (1,)
        assert manager.routing_buffer_ptr.dtype == torch.uint64
        assert manager.routing_buffer_ptr.device.type == "cuda"

    def test_partial_token_capture(self):
        _skip_without_cuda()

        manager = MoeRouteInfoManager(
            num_moe_layers=1,
            topk=2,
            dtype_id=1,
        )
        manager.init_capture_buffer(kv_cache_size=128)
        mem_indexes = torch.tensor([10, 11, 12, 13, 14], device="cuda")
        topk_ids = torch.tensor([[1, 2], [3, 4], [5, 6]], device="cuda")

        manager.get_moe_capture_callback(0, mem_indexes[:3])(topk_ids)

        result_written = manager.extract(mem_indexes[:3])
        np.testing.assert_array_equal(result_written[:, 0, :], topk_ids.cpu().numpy().astype(np.uint8))

        result_unwritten = manager.extract(mem_indexes[3:])
        np.testing.assert_array_equal(result_unwritten[:, 0, :], np.zeros((2, 2), dtype=np.uint8))

    def test_phase1_does_not_allocate_capture_buffer(self):
        manager = MoeRouteInfoManager(
            num_moe_layers=4,
            topk=8,
            dtype_id=1,
        )
        assert not manager.is_buffer_initialized()
        assert manager.routing_buffer_ptr is None

    def test_prefill_cuda_graph_replay_captures_real_tokens_and_skips_hold(self, monkeypatch):
        _skip_without_cuda()

        from lightllm.common.basemodel.hidden_collector import NoopHiddenCollector
        from lightllm.common.basemodel.prefill_cuda_graph import PrefillCudaGraph, eager_on_prefill_graph

        manager = MoeRouteInfoManager(num_moe_layers=1, topk=2, dtype_id=1)
        manager.init_capture_buffer(kv_cache_size=64)
        monkeypatch.setattr(MoeRouteInfoManager, "_instance", manager)

        monkeypatch.setattr(
            "lightllm.common.basemodel.prefill_cuda_graph.get_env_start_args",
            lambda: SimpleNamespace(
                enable_prefill_microbatch_overlap=False,
                prefill_cudagraph_max_handle_token=8,
                batch_max_tokens=8,
                enable_tpsp_mix_mode=False,
            ),
        )
        prefill_graph = PrefillCudaGraph(decode_cuda_graph=None, tp_world_size=1)

        @eager_on_prefill_graph
        def eager_ep_step(x, out):
            out.copy_(x)

        def prefill_func(input_tensors, infer_state):
            x = input_tensors[0]
            # Simulate routing selection inside the captured CUDA graph before the eager EP break.
            topk_ids = x[:, :2].to(torch.int64).contiguous()
            callback = get_moe_capture_callback(infer_state, layer_index=0)
            assert callback is not None
            callback(topk_ids)
            out = torch.empty_like(x)
            eager_ep_step(x, out)
            return [out]

        # Warmup capture uses HOLD indices (>= kv_cache_size) which must be filtered out.
        warmup_state = InferStateInfo()
        warmup_state.input_ids = torch.ones((4,), dtype=torch.int64, device="cuda")
        warmup_state.mem_index = torch.tensor([64, 65, 66, 67], dtype=torch.int32, device="cuda")
        warmup_state.hidden_collector = NoopHiddenCollector()
        warmup_input = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.float32, device="cuda")
        prefill_graph.capture_prefill(prefill_func, [warmup_input], warmup_state)
        torch.cuda.synchronize()
        assert int(manager.routing_buffer.sum().item()) == 0

        # Replay mixes 3 real tokens and 1 padded HOLD token.
        replay_state = InferStateInfo()
        replay_state.input_ids = torch.ones((4,), dtype=torch.int64, device="cuda")
        replay_state.mem_index = torch.tensor([5, 12, 33, 64], dtype=torch.int32, device="cuda")
        replay_state.hidden_collector = NoopHiddenCollector()
        replay_input = torch.tensor([[9, 10], [11, 12], [13, 14], [99, 98]], dtype=torch.float32, device="cuda")
        prefill_graph.replay([replay_input], replay_state)
        torch.cuda.synchronize()

        result = manager.extract(replay_state.mem_index[:3])
        np.testing.assert_array_equal(result[:, 0, :], np.array([[9, 10], [11, 12], [13, 14]], dtype=np.uint8))

    def test_mode_backend_initializes_capture_buffers_before_init_runtime(self):
        import inspect
        from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend

        src = inspect.getsource(ModeBackend.init_model)
        moe_init_pos = src.index("MoeRouteInfoManager.get_instance()")
        runtime_init_pos = src.index("item.init_runtime()")
        assert moe_init_pos < runtime_init_pos, (
            "MoeRouteInfoManager.init_capture_buffer must run before item.init_runtime() "
            "so CUDA graph capture includes routed-experts scatter kernels."
        )
