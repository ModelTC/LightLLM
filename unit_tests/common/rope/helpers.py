"""Construct CPU layers without loading weights or initializing distributed workers."""

from types import SimpleNamespace

import torch

from lightllm.common.basemodel import TpPartBaseModel
from lightllm.common.rope import MRope, Rope
from lightllm.models.llama.model import LlamaTpPartModel


MLA_CONFIG = dict(
    qk_rope_head_dim=64,
    qk_nope_head_dim=128,
    v_head_dim=128,
    q_lora_rank=None,
    kv_lora_rank=512,
    n_routed_experts=None,
    first_k_dense_replace=0,
    n_shared_experts=None,
    num_experts_per_tok=1,
    norm_topk_prob=True,
    n_group=1,
    topk_group=1,
)


def make_model(model_class, config, num_layers=3, head_dim=64, start_layer_index=0, **attrs):
    model = model_class.__new__(model_class)
    model.config = {
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": head_dim,
        "hidden_size": 4 * head_dim,
        "rms_norm_eps": 1e-6,
        **config,
        "num_hidden_layers": num_layers,
        "n_layer": num_layers,
    }
    model.max_seq_length = attrs.pop("max_seq_length", 128)
    model.batch_max_tokens = attrs.pop("batch_max_tokens", None)
    model.config["max_seq_length"] = model.get_req_manager_max_seq_len()
    model.data_type = torch.float32
    for name, value in attrs.items():
        setattr(model, name, value)

    model.pre_layer_infer_class = model.post_layer_infer_class = SimpleNamespace
    TpPartBaseModel._init_infer_layer(model, start_layer_index=start_layer_index)
    return model


def make_draft(main_model, model_class=LlamaTpPartModel, config=None, num_layers=1, **attrs):
    draft = make_model(model_class, main_model.config if config is None else config, num_layers=num_layers, **attrs)
    draft.is_mtp_draft_model = True
    draft.main_model = main_model
    return draft


def same_tables(a: Rope | MRope, b: Rope | MRope) -> bool:
    return a.cos_cached is b.cos_cached and a.sin_cached is b.sin_cached
