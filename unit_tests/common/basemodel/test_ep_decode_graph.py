from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightllm.common.basemodel import cuda_graph, ep_decode_graph
from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.impl import FuseMoeDeepGEMM


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch):
    args = SimpleNamespace(
        enable_ep_moe=True,
        tp=4,
        dp=4,
        mtp_mode=None,
        enable_tpsp_mix_mode=False,
        enable_decode_microbatch_overlap=False,
        enable_prefill_microbatch_overlap=False,
        enable_torch_memory_saver=False,
    )
    monkeypatch.setattr(target=cuda_graph, name="get_env_start_args", value=lambda: args)
    monkeypatch.setattr(target=torch.cuda, name="graph_pool_handle", value=lambda: None)
    monkeypatch.setattr(target=torch.cuda, name="get_device_capability", value=lambda: (9, 0))
    monkeypatch.setattr(target=ep_decode_graph.dist, name="get_world_size", value=lambda: args.tp)
    monkeypatch.setattr(target=ep_decode_graph.dist_group_manager, name="ep_buffer", value=object())
    monkeypatch.setattr(target=ep_decode_graph.dist, name="all_reduce", value=lambda tensor, op: None)
    tensor = torch.tensor
    monkeypatch.setattr(target=torch, name="tensor", value=lambda data, device, dtype: tensor(data=data, dtype=dtype))

    def pack(n: int, k: int):
        return SimpleNamespace(
            weight=torch.empty(size=(72, n, k), device="meta", dtype=torch.float8_e4m3fn),
            weight_scale=torch.empty(size=(72, n // 128, k // 128), device="meta"),
        )

    experts = SimpleNamespace(
        quant_method=SimpleNamespace(method_name="fp8w8a8-b128-deepgemm"),
        fuse_moe_impl=Mock(spec=FuseMoeDeepGEMM, compact_decode=False),
        w13=pack(n=4096, k=4096),
        w2=pack(n=4096, k=2048),
    )
    return SimpleNamespace(args=args, data_type=torch.bfloat16, trans_layers_weight=[SimpleNamespace(experts=experts)])


@pytest.mark.parametrize(
    argnames="option,value",
    argvalues=[
        ("mtp_mode", "dspark"),
        ("enable_ep_moe", False),
        ("dp", 2),
        ("enable_prefill_microbatch_overlap", True),
        ("enable_decode_microbatch_overlap", True),
    ],
)
def test_ineligible_modes_do_not_capture(
    model: SimpleNamespace, option: str, value: object, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(target=model.args, name=option, value=value)
    assert not ep_decode_graph.EPDecodeGraphs.compact_graph_sizes(model=model, batch_sizes=[1, 4])


def test_capture_requires_compatible_weights_and_peers(model: SimpleNamespace, monkeypatch: pytest.MonkeyPatch):
    def sizes():
        return ep_decode_graph.EPDecodeGraphs.compact_graph_sizes(model=model, batch_sizes=[1, 3, 5])

    assert sizes() == (1, 3)
    with monkeypatch.context() as peer:
        peer.setattr(target=ep_decode_graph.dist, name="all_reduce", value=lambda tensor, op: tensor.zero_())
        assert not sizes()
    with monkeypatch.context() as arch:
        arch.setattr(target=torch.cuda, name="get_device_capability", value=lambda: (10, 0))
        assert not sizes()
    layer = model.trans_layers_weight[0].experts
    layer.w2.weight_scale = layer.w2.weight_scale.transpose(dim0=1, dim1=2)
    assert not sizes()


def test_graph_selection_uses_global_step_bound_and_padded_bucket(
    model: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    graph = cuda_graph.CudaGraph(
        batch_step_size_before_split=1, split_batch_size=3, batch_step_size_after_split=2, max_batch_size=5
    )
    regular = graph.graph
    calls = []

    def capture(model: SimpleNamespace, batch_sizes: list[int] | tuple[int, ...]):
        for size in reversed(batch_sizes):
            assert graph.need_capture(batch_size=size)
            graph.graph[size] = (
                SimpleNamespace(replay=lambda: None),
                SimpleNamespace(copy_for_cuda_graph=lambda state: None),
                (size, model.trans_layers_weight[0].experts.fuse_moe_impl.compact_decode),
            )
            calls.append(graph.graph[size][2])

    monkeypatch.setattr(target=graph, name="_warmup_batches", value=capture)
    graph.warmup(model=model)
    assert graph.graph is regular
    assert calls == [(5, False), (3, False), (2, False), (1, False), (3, True), (2, True), (1, True)]

    def replay(size: int, largest: int | None):
        state = SimpleNamespace(input_ids=SimpleNamespace(shape=(size,)), dp_max_decode_requests=largest)
        return graph.replay(infer_state=state)

    assert replay(size=1, largest=None) == (1, False)
    for largest, expected in [(1, True), (3, True), (4, False), (80, False), (2, True)]:
        assert replay(size=1, largest=largest) == (1, expected)
        assert replay(size=5, largest=largest) == (5, False)


def test_failed_extra_capture_restores_regular_table_and_mode(model: SimpleNamespace, monkeypatch: pytest.MonkeyPatch):
    graph = cuda_graph.CudaGraph(
        batch_step_size_before_split=1, split_batch_size=4, batch_step_size_after_split=1, max_batch_size=5
    )
    regular = graph.graph

    def capture(model: SimpleNamespace, batch_sizes: list[int] | tuple[int, ...]):
        if model.trans_layers_weight[0].experts.fuse_moe_impl.compact_decode:
            assert graph.graph is not regular
            raise RuntimeError("capture failed")
        regular[5] = "regular"

    monkeypatch.setattr(target=graph, name="_warmup_batches", value=capture)
    with pytest.raises(expected_exception=RuntimeError, match="capture failed"):
        graph.warmup(model=model)
    assert graph.graph is regular and regular[5] == "regular"
    assert not model.trans_layers_weight[0].experts.fuse_moe_impl.compact_decode
    assert graph.ep_decode_graphs.max_batch_size == 0
