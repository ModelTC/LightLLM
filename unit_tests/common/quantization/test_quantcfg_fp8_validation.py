import pytest

import lightllm.common.basemodel.basemodel  # noqa: F401
from lightllm.common.quantization import Quantcfg


@pytest.mark.parametrize(
    ("block_size", "expected_prefix"),
    [
        ([128, 128], "fp8w8a8-b128-"),
        ((128, 128), "fp8w8a8-b128-"),
        ([32, 32], "fp8w8a8-b32-triton"),
        ((32, 32), "fp8w8a8-b32-triton"),
    ],
)
def test_quantcfg_fp8_accepts_supported_weight_block_sizes(block_size, expected_prefix):
    quant = Quantcfg(
        {
            "n_layer": 1,
            "quantization_config": {"quant_method": "fp8", "weight_block_size": block_size},
            "expert_dtype": None,
        },
        quant_type="none",
    )
    assert quant.quantized_weight is True
    assert quant.quant_type.startswith(expected_prefix)


@pytest.mark.parametrize("bad_block_size", [[64, 64], [128, 64], [16, 16], [128], "128x128"])
def test_quantcfg_fp8_rejects_unsupported_weight_block_size(bad_block_size):
    with pytest.raises(ValueError, match="Unsupported fp8 weight_block_size"):
        Quantcfg(
            {
                "n_layer": 1,
                "quantization_config": {"quant_method": "fp8", "weight_block_size": bad_block_size},
                "expert_dtype": None,
            },
            quant_type="none",
        )


def test_quantcfg_fp8_rejects_missing_weight_block_size_without_explicit_override():
    with pytest.raises(ValueError, match="Missing `weight_block_size`"):
        Quantcfg(
            {
                "n_layer": 1,
                "quantization_config": {"quant_method": "fp8"},
                "expert_dtype": None,
            },
            quant_type="none",
        )


def test_quantcfg_fp8_allows_explicit_unblocked_quant_type_override_when_block_size_omitted():
    quant = Quantcfg(
        {
            "n_layer": 1,
            "quantization_config": {"quant_method": "fp8"},
            "expert_dtype": None,
        },
        quant_type="fp8w8a8-pt-triton",
    )
    assert quant.quantized_weight is True
    assert quant.quant_type == "fp8w8a8-pt-triton"


def test_quantcfg_fp8_allows_custom_layer_quant_cfg_when_block_size_omitted(tmp_path):
    cfg_file = tmp_path / "moe_only_fp8.yaml"
    cfg_file.write_text(
        'quant_type: none\nmix_bits:\n  - name: "fused_moe"\n    quant_type: "fp8w8a8-b128-vllm"\n',
        encoding="utf-8",
    )
    quant = Quantcfg(
        {
            "n_layer": 2,
            "quantization_config": {"quant_method": "fp8"},
            "expert_dtype": None,
        },
        quant_type="none",
        custom_cfg_path=str(cfg_file),
    )
    assert quant.quantized_weight is True
    assert quant.get_quant_type(0, "fused_moe") == "fp8w8a8-b128-vllm"


def test_quantcfg_fp8_rejects_incompatible_explicit_quant_type_and_block_size():
    with pytest.raises(ValueError, match="incompatible with fp8 weight_block_size"):
        Quantcfg(
            {
                "n_layer": 1,
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
                "expert_dtype": None,
            },
            quant_type="fp8w8a8-b32-triton",
        )


def test_quantcfg_rejects_unknown_quant_method_without_override():
    with pytest.raises(NotImplementedError, match="Unsupported quant_method"):
        Quantcfg(
            {
                "n_layer": 1,
                "quantization_config": {"quant_method": "unsupported_method"},
                "expert_dtype": None,
            },
            quant_type="none",
        )
