from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel.hidden_collector import FinalHiddenCollector, NoopHiddenCollector
from lightllm.common.basemodel.infer_struct import GraphMode
from lightllm.common.quantization import Quantcfg
from lightllm.common.req_manager import ReqManager
from lightllm.models.qwen4_moe.model import Qwen4MoeTpPartModel
from lightllm.models.qwen4_moe_mtp.model import Qwen4MoeMTPModel
from lightllm.utils.envs_utils import get_env_start_args


@pytest.fixture(name="config")
def qwen4_config():
    return dict(
        architectures=["Qwen4MoeForConditionalGeneration"],
        hidden_size=32,
        n_embed=32,
        num_hidden_layers=2,
        n_layer=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        full_attention_interval=2,
        layer_types=["linear_attention", "full_attention"],
        hc_count=2,
        hc_lowrank=8,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        output_gate_type="sigmoid",
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=2,
        num_experts_per_tok=1,
        norm_topk_prob=True,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        ple_layer_ids=[1],
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=5,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        eos_token_id=63,
        vocab_size=64,
        partial_rotary_factor=0.25,
        rope_theta=10000.0,
        rope_scaling={"mrope_section": [1, 1, 0], "mrope_interleaved": True},
        tie_word_embeddings=False,
    )


def rand(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16) * 0.1


def add_hyper(weights, prefix, config, combine=True):
    hidden, branches, rank = config["hidden_size"], config["hc_count"], config["hc_lowrank"]
    width = hidden * branches
    weights[prefix + ".hc_norm.weight"] = rand(width)
    weights[prefix + ".input_mix_weight_down.weight"] = rand(rank, width)
    weights[prefix + ".input_mix_weight_up.weight"] = rand(width, rank)
    if combine:
        weights[prefix + ".block_inject_weight.weight"] = rand(branches, width)


def checkpoint(config, layer):
    hidden, inter, experts = config["hidden_size"], config["moe_intermediate_size"], config["num_experts"]
    prefix = f"model.language_model.layers.{layer}"
    weights = {}
    for block in ["attn_hyper_connection", "mlp_hyper_connection"]:
        add_hyper(weights, prefix + "." + block, config)
    weights[prefix + ".mlp.gate.weight"] = rand(experts, hidden)
    weights[prefix + ".mlp.experts.gate_up_proj"] = rand(experts, 2 * inter, hidden)
    weights[prefix + ".mlp.experts.down_proj"] = rand(experts, hidden, inter)
    weights[prefix + ".mlp.shared_expert_gate.weight"] = rand(1, hidden)
    for proj, shape in [("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))]:
        weights[prefix + f".mlp.shared_expert.{proj}_proj.weight"] = rand(*shape)
    if config["layer_types"][layer] == "linear_attention":
        keydim = config["linear_num_key_heads"] * config["linear_key_head_dim"]
        vdim = config["linear_num_value_heads"] * config["linear_value_head_dim"]
        channels = 2 * keydim + vdim
        weights[prefix + ".linear_attn.conv1d.weight"] = rand(channels, 1, 4)
        for proj, rows in [
            ("qkv", channels),
            ("z", vdim),
            ("b", config["linear_num_value_heads"]),
            ("a", config["linear_num_value_heads"]),
        ]:
            weights[prefix + f".linear_attn.in_proj_{proj}.weight"] = rand(rows, hidden)
        weights[prefix + ".linear_attn.out_proj.weight"] = rand(hidden, vdim)
        weights[prefix + ".linear_attn.A_log"] = torch.zeros(config["linear_num_value_heads"], dtype=torch.float32)
        weights[prefix + ".linear_attn.dt_bias"] = torch.ones(config["linear_num_value_heads"], dtype=torch.float32)
        weights[prefix + ".linear_attn.norm.weight"] = 1 + rand(config["linear_value_head_dim"])
    else:
        dim, qheads, kvheads = config["head_dim"], config["num_attention_heads"], config["num_key_value_heads"]
        for name, shape in [
            ("q_proj", (qheads * dim * 2, hidden)),
            ("k_proj", (kvheads * dim, hidden)),
            ("v_proj", (kvheads * dim, hidden)),
            ("o_proj", (hidden, qheads * dim)),
        ]:
            weights[prefix + f".self_attn.{name}.weight"] = rand(*shape)
        for name in ["q_norm", "k_norm"]:
            weights[prefix + f".self_attn.{name}.weight"] = rand(dim)
        weights[prefix + ".self_attn.indexer.index_qk_proj.weight"] = rand(
            (config["indexer_n_heads"] + 1) * config["indexer_head_dim"], hidden
        )
        for name in ["q_layernorm", "k_layernorm"]:
            weights[prefix + f".self_attn.indexer.{name}.weight"] = rand(config["indexer_head_dim"])
    if layer + 1 in config["ple_layer_ids"]:
        width, embed = config["hc_count"] * hidden, config["ple_embed_dim"]
        weights[prefix + ".ple.key_proj.weight"] = rand(width, embed)
        weights[prefix + ".ple.value_proj.weight"] = rand(hidden, embed)
        weights[prefix + ".ple.conv1d.weight"] = rand(width, 1, 4)
        for name in ["norm_key", "norm_query", "norm_conv"]:
            weights[prefix + f".ple.{name}.weight"] = rand(width)
        weights[prefix + ".ple.ple_embedding.layer_multipliers"] = torch.tensor(
            [23703573157769, 20109073645365, 8052911324071], dtype=torch.int64
        )
        weights[prefix + ".ple.ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor([5, 7, 11, 13], dtype=torch.int64)
        weights[prefix + ".ple.ple_embedding.ngram_heads_offsets"] = torch.tensor([0, 5, 12, 23], dtype=torch.int64)
        table = rand(36, 8)
        embedding_prefix = f"{prefix}.ple.ple_embedding.ngram_embedding"
        shard_count = config["split_ngram_parts"]
        if shard_count:
            for index, values in enumerate(table.chunk(shard_count)):
                weights[f"{embedding_prefix}.shard_{index}.weight"] = values
        else:
            weights[f"{embedding_prefix}.weight"] = table
    return weights


def prepost_checkpoint(config):
    weights = {
        "model.language_model.embed_tokens.weight": rand(config["vocab_size"], config["hidden_size"]),
        "lm_head.weight": rand(config["vocab_size"], config["hidden_size"]),
    }
    add_hyper(weights, "model.language_model.hyper_connection_mixer", config, False)
    return weights


def load_checkpoint(target, source):
    for name in reversed(source):
        target.load_hf_weights({name: source[name]})
    target.verify_load()


def write_kv_calibration(model_dir, config, scales, *, quant_type="per_tensor", q_scales=None):
    path = model_dir / "kv_cache_calib.json"
    num_heads = len(scales[0]) // 2 if quant_type == "per_head" else 1
    payload = dict(
        architectures=config["architectures"][0],
        quant_type=quant_type,
        num_layers=len(scales),
        num_head=num_heads,
        scales_shape=[len(scales), len(scales[0])],
        scales=scales,
    )
    if q_scales is not None:
        payload["q_calibration"] = dict(
            num_head=len(q_scales[0]),
            scales_shape=[len(q_scales), len(q_scales[0])],
            scales=q_scales,
        )
    path.write_text(json.dumps(payload))
    return str(path)


def make_model(config, args, main=None):
    cls = Qwen4MoeTpPartModel if main is None else Qwen4MoeMTPModel
    config = cls.normalize_model_config(config)
    model = cls.__new__(cls)
    model.config, model.args = config, args
    model.tp_world_size_, model.tp_rank_ = 1, 0
    model.is_mtp_draft_model = main is not None
    model.max_req_num, model.max_total_token_num = 4, 64
    model.max_seq_length = 64
    config["max_seq_length"] = model.max_seq_length
    model.graph_max_batch_size = 4
    model.graph_max_len_in_batch = 64
    model.num_kv_heads = config["num_key_value_heads"]
    model.data_type = torch.bfloat16
    model.quant_cfg = Quantcfg(config)
    model.prefill_graph = None
    model.torch_memory_saver = SimpleNamespace(region=lambda **kwargs: nullcontext())
    model.mtp_manager = SimpleNamespace(
        get_decode_draft_step=lambda is_draft: 0,
        get_decode_tokens_per_request=lambda is_draft: getattr(args, "mtp_step", 0) + 1,
    )
    if main is not None:
        model.main_model, model.mtp_previous_draft_models = main, []
    model._init_weights()
    model._init_infer_layer()
    model._init_some_value()
    return model


@pytest.fixture(name="weight_environment")
def qwen4_weight_environment(runtime_start_args, monkeypatch):
    monkeypatch.setenv("LIGHTLLM_DP_SIZE", "1")
    monkeypatch.setenv("LIGHTLLM_GLOBAL_RANK", "0")
    monkeypatch.setenv("LIGHTLLM_GLOBAL_WORLD_SIZE", "1")
    monkeypatch.setattr("lightllm.utils.envs_utils.get_llm_data_type", lambda: torch.bfloat16)
    return get_env_start_args()


@pytest.fixture(name="runtime")
def qwen4_runtime(config, weight_environment, kv_allocator_environment, tmp_path, request):
    torch.manual_seed(1307)
    args = weight_environment
    (tmp_path / "config.json").write_text(json.dumps(dict(config, model_type="qwen4_moe_text")))
    args.model_dir = str(tmp_path)
    args.data_type = "bfloat16"
    args.att_backend = {
        "qsa.prefill": "fa3",
        "qsa.decode": "fa3",
        "gdn.prefill": "triton",
        "gdn.decode": "triton",
    }
    args.linear_att_ssm_data_type = "float32"
    args.cpu_cache_token_page_size = args.linear_att_hash_page_size * args.linear_att_page_block_num
    for name, value in getattr(request, "param", {}).items():
        setattr(args, name, value)

    model = make_model(config, args)
    model._init_triton()
    model.pre_post_weight.load_hf_weights(prepost_checkpoint(config))
    model.pre_post_weight.verify_load()
    for layer, weight in enumerate(model.trans_layers_weight):
        load_checkpoint(weight, checkpoint(config, layer))

    from lightllm.common.attention.backend.manager import AttentionBackendManager
    from lightllm.common.attention.state import AttentionStateManager

    req = ReqManager(model.max_req_num, 16)
    att_state_manager = AttentionStateManager(request_capacity=model.max_req_num + 1)
    attention_backends = AttentionBackendManager()
    model.bind_req_manager(req)
    model.bind_att_manager(
        att_state_manager=att_state_manager,
        attention_backend_manager=attention_backends,
    )
    model.prepare_attention_states()
    models = [model]
    if args.mtp_step:
        draft = make_model(config, args, model)
        draft.bind_req_manager(req)
        draft.bind_att_manager(
            att_state_manager=att_state_manager,
            attention_backend_manager=attention_backends,
        )
        draft.prepare_attention_states()
        draft._init_custom()
        source = {
            name.replace("model.language_model.layers.1.", "mtp.layers.0.", 1): tensor
            for name, tensor in checkpoint(config, 1).items()
        }
        load_checkpoint(draft.trans_layers_weight[0], source)
        source = {}
        add_hyper(source, "mtp.hyper_connection_mixer", config, combine=False)
        hidden = config["hidden_size"]
        source["mtp.pre_fc_norm_embedding.weight"] = rand(hidden)
        source["mtp.pre_fc_norm_hidden.weight"] = rand(hidden * config["hc_count"])
        source["mtp.fc_embedding.weight"] = rand(hidden, hidden)
        source["mtp.fc_hidden.weight"] = rand(hidden, hidden)
        load_checkpoint(draft.pre_post_weight, source)
        models.append(draft)

    manager = model.att_state_manager
    manager.finish_state_registration()
    if args.llm_kv_type == "fp8kv_spt":
        args.kv_quant_calibration_config_path = write_kv_calibration(
            tmp_path, config, [[0.125, 0.03125], [0.0625, 0.015625]]
        )
    elif args.llm_kv_type == "fp8kv_sph":
        heads = config["num_key_value_heads"]
        layer_scales = [[0.125] * heads + [0.03125] * heads, [0.0625] * heads + [0.015625] * heads]
        args.kv_quant_calibration_config_path = write_kv_calibration(
            tmp_path,
            config,
            layer_scales,
            quant_type="per_head",
            q_scales=[[0.0625] * heads, [0.03125] * heads],
        )
    manager.load_full_att_calibration(args)
    manager.allocate_storage(64, args.page_size, 8, device="cuda")
    req.bind_hold_page(manager.full_att_allocator.hold_token_indices)
    # Use disjoint sixteen-token ranges so scratch prefills cannot overwrite cached requests.
    req.req_to_token_indexs[:4, :16] = torch.arange(64, device="cuda", dtype=torch.int32).view(4, 16)
    for item in models:
        item._init_engram()
        item.bind_shared_workspace()
        item._init_att_backend()
    attention_backends.finish_backend_registration()
    attention_backends.init_shared_workspace()
    yield models
    manager.get_state.cache_clear()


def make_state(model, requests, lengths, tokens, *, prefix=None, mode=GraphMode.EAGER, hidden=None):
    state = model.infer_state_class()
    state.graph_mode = mode
    state.microbatch_index = 0
    state.req_manager = model.req_manager
    state.att_state_manager = model.att_state_manager
    state.att_state_role = model.att_state_role
    state.is_prefill = prefix is not None
    state.batch_size = len(requests)
    state.b_req_idx = torch.tensor(requests, device="cuda", dtype=torch.int32)
    state.b_seq_len = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    state.input_ids = torch.as_tensor(tokens, device="cuda", dtype=torch.int64)
    state.max_q_seq_len = state.max_kv_seq_len = max(lengths)
    if state.is_prefill:
        state.b_ready_cache_len = torch.tensor(prefix, device="cuda", dtype=torch.int32)
    else:
        prefix = [length - 1 for length in lengths]
        state.b_position_delta = torch.zeros(len(requests), device="cuda", dtype=torch.int64)
    table = model.req_manager.req_to_token_indexs
    state.mem_index = torch.cat([table[row, start:end] for row, start, end in zip(requests, prefix, lengths)])
    state.multimodal_params = []
    state.mtp_draft_input_hiddens = hidden
    state.hidden_collector = FinalHiddenCollector() if hidden is not None else NoopHiddenCollector()
    state.attention_backend_manager = model.attention_backend_manager
    state.init_some_extra_state(model)
    if model.attention_backend_manager.has_attention(state.att_state_role):
        state.att_metadata = model.attention_backend_manager.create_att_metadata_by_group(state)
    return state
