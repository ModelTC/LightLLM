from types import SimpleNamespace

import pytest
import torch

from lightllm.models.deepseek_v41.model import (
    DeepseekV41LayerHiddenCollector,
    DeepseekV41TpPartModel,
    DeepseekV41VisionTpPartModel,
)
from lightllm.server.core.objs.start_args_type import StartArgs


@pytest.mark.parametrize("model_class", [DeepseekV41TpPartModel, DeepseekV41VisionTpPartModel], ids=["text", "vision"])
@pytest.mark.parametrize("mtp_mode", [None, "dspark", "vanilla_with_att"])
def test_supported_speculative_decoding_modes(model_class, mtp_mode):
    model = model_class.__new__(model_class)
    model.args = StartArgs(mtp_mode=mtp_mode)
    model.load_way = "HF"
    model.tp_world_size_ = 1
    model.enable_tpsp_mix_mode = False
    model.config = {"num_attention_heads": 64, "o_groups": 8, "index_n_heads": 32, "candidate_block_size": 8}

    if mtp_mode in (None, "dspark"):
        model._verify_params()
    else:
        with pytest.raises(ValueError, match="DeepSeek-V4.1 supports only DSpark speculative decoding"):
            model._verify_params()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_collects_inputs_to_selected_target_layers():
    model = SimpleNamespace(layers_num=5, config={"dspark_target_layer_ids": [2, 4], "hc_mult": 4})
    collector = DeepseekV41LayerHiddenCollector(model)
    expected = []
    for layer in range(5):
        streams = torch.randn(3, 4, 128, device="cuda", dtype=torch.bfloat16)
        if layer in (1, 3):
            expected.append(streams.float().mean(1).bfloat16())
        collector.add(layer, (streams.flatten(1), torch.rand(3, 4, device="cuda")))
    torch.testing.assert_close(collector._local_hidden(), torch.cat(expected, dim=1), rtol=0, atol=0)
