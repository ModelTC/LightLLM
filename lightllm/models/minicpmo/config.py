"""MiniCPM-o 5.5 stores its language model parameters at the config root."""


def full_attention_interval(config: dict) -> int:
    if str(config.get("version")) != "5.5" or config.get("text_model_type") != "qwen3_5_moe_text":
        raise ValueError("MiniCPM-o requires the 5.5 Qwen3.5 MoE checkpoint")
    layers = config["layer_types"]
    interval = layers.index("full_attention") + 1
    if len(layers) != config["num_hidden_layers"] or any(
        kind != ("full_attention" if (i + 1) % interval == 0 else "linear_attention") for i, kind in enumerate(layers)
    ):
        raise ValueError("MiniCPM-o requires periodic GDN and full attention layers")
    return interval
