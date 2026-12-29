"""Build a LightLLM directory from an unmodified Mistral 5 Nano export."""
import argparse
import json
from pathlib import Path


def normalize(params: dict) -> dict:
    pattern = params["hybrid_layer_pattern"]
    if len(pattern) != params["n_layers"] or params["n_kv_heads"] != 1 or params["nope"] != "nope":
        raise ValueError("Expected NemoChonk NoPE MQA checkpoint")
    if not params["converted"]["PackMxfp4RoutedExperts"] or not params["moe"]["shortcut_moe_pos1"]:
        raise ValueError("Expected packed MXFP4 shortcut experts")
    blocks = []
    for pos, kind in enumerate(pattern):
        if kind in "M*":
            blocks.append(pos)
        elif kind not in "E-" or not pos or pattern[pos - 1] not in "M*":
            raise ValueError(f"Invalid hybrid block at {pos}")
    return dict(
        model_type="mistral5_nano",
        architectures=["Mistral5NanoForConditionalGeneration"],
        torch_dtype="bfloat16",
        hidden_size=params["dim"],
        num_attention_heads=params["n_heads"],
        num_key_value_heads=1,
        head_dim=params["head_dim"],
        num_hidden_layers=len(blocks),
        rms_norm_eps=params["norm_eps"],
        vocab_size=params["vocab_size"],
        bos_token_id=1,
        eos_token_id=2,
        max_position_embeddings=params["max_position_embeddings"],
        vision_config=params["vision_encoder"],
        block_offsets=blocks,
        params=params,
    )


def prepare(source: Path, target: Path):
    source = source.resolve(strict=True)
    config = normalize(params=json.loads((source / "params.json").read_text()))
    files = ["params.json", "tekken.json", "consolidated.safetensors.index.json"]
    weights = json.loads((source / files[2]).read_text())["weight_map"]
    files.extend(sorted(set(weights.values())))
    for name in files:
        if Path(name).name != name or not (source / name).is_file():
            raise ValueError(f"Missing or invalid checkpoint file {name}")
    target.mkdir(parents=True, exist_ok=False)
    for name in files:
        (target / name).symlink_to(source / name)
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(source=args.source, target=args.target)
