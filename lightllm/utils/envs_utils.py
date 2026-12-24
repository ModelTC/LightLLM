import os
import json
import uuid
from easydict import EasyDict
from functools import lru_cache
from lightllm.utils.log_utils import init_logger


logger = init_logger(__name__)


def set_unique_server_name(args):
    node_uuid = uuid.uuid4().hex[0:16]

    if args.run_mode == "pd_master":
        os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = str(node_uuid) + "_pd_master"
    else:
        os.environ["LIGHTLLM_UNIQUE_SERVICE_NAME_ID"] = str(node_uuid) + "_" + str(args.node_rank)
    return


@lru_cache(maxsize=None)
def get_unique_server_name():
    service_uni_name = os.getenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID")
    return service_uni_name


def set_cuda_arch(args):
    import torch

    if not torch.cuda.is_available():
        return
    return


def set_env_start_args(args):
    set_cuda_arch(args)
    if not isinstance(args, dict):
        args = vars(args)
    os.environ["LIGHTLLM_START_ARGS"] = json.dumps(args)
    return


@lru_cache(maxsize=None)
def get_env_start_args():
    from lightllm.server.core.objs.start_args_type import StartArgs

    start_args: StartArgs = json.loads(os.environ["LIGHTLLM_START_ARGS"])
    start_args: StartArgs = EasyDict(start_args)
    return start_args


def cpu_cache_need_store_bounded_state(args) -> bool:
    """是否允许 CPU cache 保存 bounded 快照；Decode 只缓存 full-att KV。"""
    return args.run_mode != "decode"


def enable_thinking_budget() -> bool:
    """Whether thinking budgets are enabled with a configured reasoning parser."""
    args = get_env_start_args()
    return not args.disable_thinking_budget and bool(args.reasoning_parser)


@lru_cache(maxsize=None)
def get_model_infer_recursion_limit() -> int:
    return int(os.getenv("LIGHTLLM_MODEL_INFER_RECURSION_LIMIT", "4000"))


@lru_cache(maxsize=None)
def get_llm_data_type():
    import torch

    data_type: str = get_env_start_args().data_type
    if data_type in ["fp16", "float16"]:
        data_type = torch.float16
    elif data_type in ["bf16", "bfloat16"]:
        data_type = torch.bfloat16
    elif data_type in ["fp32", "float32"]:
        data_type = torch.float32
    else:
        raise ValueError(f"Unsupported datatype {data_type}!")
    return data_type


@lru_cache(maxsize=None)
def enable_env_vars(args):
    return os.getenv(args, "False").upper() in ["ON", "TRUE", "1"]


def get_env_use_ue8m0_scales() -> bool:
    return os.getenv("LIGHTLLM_USE_UE8M0_SCALES", "0").upper() in ["ON", "TRUE", "1"]


@lru_cache(maxsize=None)
def is_stop_matching_in_reasoning_enabled() -> bool:
    """是否允许用户配置的 stop 在 reasoning 阶段参与匹配。"""
    return os.getenv("LIGHTLLM_STOP_IN_REASONING", "False").upper() in ["ON", "TRUE", "1"]


@lru_cache(maxsize=None)
def get_deepep_num_max_dispatch_tokens_per_rank_prefill():
    # normal/prefill 模式在单卡最大 prefill batch 之外额外保留 128 个 token；
    # decode 节点的 batch_max_tokens 已按本地请求容量重写，check max len
    # 只需与 decode 相同的 12 个 token 余量。最后向上对齐到 8，
    # 避免 autotune warmup 或调度边界波动使实际输入超过 DeepEP buffer 上限。
    # 显式设置 NUM_MAX_DISPATCH_TOKENS_PER_RANK_PREFILL 时仍使用该覆盖值。
    configured = os.getenv("NUM_MAX_DISPATCH_TOKENS_PER_RANK_PREFILL", None)
    if configured is not None:
        return int(configured)

    args = get_env_start_args()
    batch_max_tokens = args.batch_max_tokens or 256
    safety_margin = 12 if args.run_mode == "decode" else 128
    capacity = ((int(batch_max_tokens) + safety_margin + 7) // 8) * 8
    logger.info(
        "DeepEP prefill buffer capacity: batch_max_tokens=%s, safety_margin=%s, capacity=%s",
        batch_max_tokens,
        safety_margin,
        capacity,
    )
    return capacity


@lru_cache(maxsize=None)
def get_deepep_num_max_dispatch_tokens_per_rank_decode():
    # DeepEP 的 num_max_tokens_per_rank 是每个源 rank 的最大输入 token 数，
    # 不是 HTTP 层的全局请求容量。混合注意力模型在 DP 下会把
    # running_max_req_size 拆到本机各 DP rank，必须使用和调度器相同的
    # per-DP 容量，否则会按全局容量过度分配 DeepEP buffer，挤占 KV cache。
    # 每个请求最多产生 mtp_step + 1 个 verify token；额外保留 12 个 token
    # 处理调度和 CUDA Graph 的边界波动，最后向上对齐到 DeepEP 要求的 8。
    # 显式设置 NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE 时仍使用该覆盖值。
    configured = os.getenv("NUM_MAX_DISPATCH_TOKENS_PER_RANK_DECODE", None)
    if configured is not None:
        return int(configured)

    args = get_env_start_args()
    # Import lazily to avoid the config_utils -> envs_utils import cycle.
    from lightllm.utils.config_utils import get_running_max_req_size_per_dp

    request_capacity = get_running_max_req_size_per_dp(args)

    required_tokens = int(request_capacity) * (int(args.mtp_step) + 1)
    capacity = ((required_tokens + 12 + 7) // 8) * 8
    logger.info(
        "DeepEP decode buffer capacity: running_max_req_size=%s, request_capacity=%s, "
        "mtp_step=%s, required_tokens=%s, safety_margin=12, capacity=%s",
        args.running_max_req_size,
        request_capacity,
        args.mtp_step,
        required_tokens,
        capacity,
    )
    return capacity


@lru_cache(maxsize=None)
def get_deepep_num_max_dispatch_tokens_per_rank() -> int:
    """返回覆盖启动 warmup 和运行期阶段的单 rank DeepEP buffer 容量。"""
    # 启动 warmup 和运行期可能分别执行 prefill/decode；构造阶段统一覆盖
    # 两种阶段，避免依赖模型内部 CUDA Graph 的具体捕获策略。
    return max(
        get_deepep_num_max_dispatch_tokens_per_rank_prefill(),
        get_deepep_num_max_dispatch_tokens_per_rank_decode(),
    )


@lru_cache(maxsize=None)
def get_lightllm_websocket_max_message_size():
    """
    Get the maximum size of the WebSocket message.
    :return: Maximum size in bytes.
    """
    return int(os.getenv("LIGHTLLM_WEBSOCKET_MAX_SIZE", 256 * 1024 * 1024))


# get_redundancy_expert_ids and get_redundancy_expert_num are primarily
# used to obtain the IDs and number of redundant experts during inference.
# They depend on a configuration file specified by ep_redundancy_expert_config_path,
# which is a JSON formatted text file.
# The content format is as follows:
# {
#   "redundancy_expert_num": 1,  # Number of redundant experts per rank
#   "0": [0],                    # Key: layer_index (string),
#                                # Value: list of original expert IDs that are redundant for this layer
#   "1": [0],
#   "default": [0]               # Default list of redundant expert IDs if layer-specific entry is not found
# }


@lru_cache(maxsize=None)
def get_redundancy_expert_ids(layer_index: int):
    """
    Get the redundancy expert ids from the environment variable.
    :return: List of redundancy expert ids.
    """
    args = get_env_start_args()
    if args.ep_redundancy_expert_config_path is None:
        return []

    with open(args.ep_redundancy_expert_config_path, "r") as f:
        config = json.load(f)
    if str(layer_index) in config:
        return config[str(layer_index)]
    else:
        return config.get("default", [])


@lru_cache(maxsize=None)
def get_redundancy_expert_num():
    """
    Get the number of redundancy experts from the environment variable.
    :return: Number of redundancy experts.
    """
    args = get_env_start_args()
    if args.ep_redundancy_expert_config_path is None:
        return 0

    with open(args.ep_redundancy_expert_config_path, "r") as f:
        config = json.load(f)
    if "redundancy_expert_num" in config:
        return config["redundancy_expert_num"]
    else:
        return 0


@lru_cache(maxsize=None)
def get_redundancy_expert_update_interval():
    return int(os.getenv("LIGHTLLM_REDUNDANCY_EXPERT_UPDATE_INTERVAL", 30 * 60))


@lru_cache(maxsize=None)
def get_redundancy_expert_update_max_load_count():
    return int(os.getenv("LIGHTLLM_REDUNDANCY_EXPERT_UPDATE_MAX_LOAD_COUNT", 1))


@lru_cache(maxsize=None)
def get_triton_autotune_level():
    return int(os.getenv("LIGHTLLM_TRITON_AUTOTUNE_LEVEL", 0))


@lru_cache(maxsize=None)
def get_decode_attn_autotune_seq_len() -> int:
    """Decode attention 调优的代表性 KV 长度（token），默认 32768；调优时的 run key 按该长度分桶。"""
    seq_len = int(os.getenv("LIGHTLLM_DECODE_ATTN_AUTOTUNE_SEQ_LEN", "32768"))
    if seq_len <= 0:
        raise ValueError("LIGHTLLM_DECODE_ATTN_AUTOTUNE_SEQ_LEN must be positive")
    return seq_len


g_model_init_done = False


def get_model_init_status():
    global g_model_init_done
    return g_model_init_done


def set_model_init_status(status: bool):
    global g_model_init_done
    g_model_init_done = status
    return g_model_init_done


def use_whisper_sdpa_attention() -> bool:
    """
    whisper重训后,使用特定的实现可以提升精度，用该函数控制使用的att实现。
    """
    return enable_env_vars("LIGHTLLM_USE_WHISPER_SDPA_ATTENTION")


@lru_cache(maxsize=None)
def enable_radix_tree_timer_merge() -> bool:
    """
    使能定期合并 radix tree的叶节点, 防止插入查询性能下降。
    """
    return enable_env_vars("LIGHTLLM_RADIX_TREE_MERGE_ENABLE")


@lru_cache(maxsize=None)
def get_radix_tree_merge_update_delta() -> int:
    return int(os.getenv("LIGHTLLM_RADIX_TREE_MERGE_DELTA", 6000))


@lru_cache(maxsize=None)
def get_diverse_max_batch_shared_group_size() -> int:
    return int(os.getenv("LIGHTLLM_MAX_BATCH_SHARED_GROUP_SIZE", 4))


@lru_cache(maxsize=None)
def get_disk_cache_prompt_limit_length():
    return int(os.getenv("LIGHTLLM_DISK_CACHE_PROMPT_LIMIT_LENGTH", 2048))


@lru_cache(maxsize=None)
def get_cpu_cache_min_load_tokens(run_mode: str) -> int:
    """Decode 默认加载阈值为 2048，可通过环境变量调整；其他角色固定使用 128。"""
    if run_mode != "decode":
        return 128
    threshold = int(os.getenv("LIGHTLLM_DECODE_CPU_CACHE_MIN_LOAD_TOKENS", "2048"))
    if threshold <= 0:
        raise ValueError("LIGHTLLM_DECODE_CPU_CACHE_MIN_LOAD_TOKENS must be a positive integer")
    return threshold


def get_cache_placement_gpu_capacity_ratio() -> float:
    ratio = float(os.getenv("LIGHTLLM_CACHE_PLACEMENT_GPU_CAPACITY_RATIO", 0.8))
    assert 0 < ratio <= 1
    return ratio


@lru_cache(maxsize=None)
def enable_huge_page():
    """
    大页模式：启动后可大幅缩短cpu kv cache加载时间
    "sudo sed -i 's/^GRUB_CMDLINE_LINUX=\"/& default_hugepagesz=1G \
        hugepagesz=1G hugepages={需要启用的大页容量}/' /etc/default/grub"
    "sudo update-grub"
    "sudo reboot"
    """
    return enable_env_vars("LIGHTLLM_HUGE_PAGE_ENABLE")


@lru_cache(maxsize=None)
def enable_cpu_cache_numa_interleave() -> bool:
    """是否启用 CPU KV cache 共享内存的 NUMA 交错分配策略。"""
    return enable_env_vars("LIGHTLLM_ENABLE_NUMA_INTERLEAVE")


@lru_cache(maxsize=None)
def get_added_mtp_kv_layer_num() -> int:
    args = get_env_start_args()
    mtp_mode = args.mtp_mode

    if mtp_mode is None:
        return 0
    if mtp_mode == "vanilla_no_att":
        return 0
    if mtp_mode == "eagle_no_att":
        return 0
    if mtp_mode == "vanilla_with_att":
        return args.mtp_step
    if mtp_mode == "eagle_with_att":
        return 1
    if mtp_mode == "eagle3":
        return _get_mtp_draft_backbone_layer_num(args.mtp_draft_model_dir[0])
    if mtp_mode == "dspark":
        return _get_mtp_draft_backbone_layer_num(args.mtp_draft_model_dir[0])
    if mtp_mode == "dflash":
        return _get_mtp_draft_backbone_layer_num(args.mtp_draft_model_dir[0])
    if mtp_mode == "dflash2":
        return _get_mtp_draft_backbone_layer_num(args.mtp_draft_model_dir[0])

    raise ValueError(f"unsupported mtp_mode: {mtp_mode}")


@lru_cache(maxsize=None)
def get_mtp_weight_layer_num() -> int:
    args = get_env_start_args()
    mtp_mode = args.mtp_mode

    if mtp_mode is None:
        return 0
    if mtp_mode == "vanilla_no_att":
        return args.mtp_step
    if mtp_mode == "eagle_no_att":
        return 1
    return get_added_mtp_kv_layer_num()


def _get_mtp_draft_backbone_layer_num(draft_model_dir: str) -> int:
    with open(os.path.join(draft_model_dir, "config.json"), "r") as json_file:
        draft_config = json.load(json_file)

    if draft_config.get("model_type") in ("deepseek_v4", "deepseek_v41"):
        text_config = draft_config.get("text_config", draft_config)
        return len(text_config["dspark_target_layer_ids"])

    # Use the effective draft backbone config when the checkpoint stores it nested.
    draft_config.update(draft_config.get("dflash_config", {}))
    # A draft model may contain multiple attention layers; each layer needs a
    # separate KV-cache slot after the target model's layers.
    layer_num = draft_config.get("num_hidden_layers", draft_config.get("n_layer"))
    assert layer_num is not None, f"missing num_hidden_layers or n_layer in draft config: {draft_model_dir}"
    return int(layer_num)


@lru_cache(maxsize=None)
def get_pd_decode_token_batch_wait_ms() -> int:
    """返回 Decode 向 PD Master 转发每批 token 前的等待时间，单位为毫秒。

    LIGHTLLM_PD_DECODE_TOKEN_BATCH_WAIT_MS 取非负整数，默认 2。短暂等待可以合并
    高并发下相近时间到达的 token，减少 WebSocket 消息数。

    低并发、短输出时，可合并的 token 较少，额外等待可能降低 QPS。
    LIGHTLLM_DISABLE_PD_DECODE_TOKEN_BATCHING=1 优先于等待时间配置，直接返回 0，
    使转发协程立即发送队列中已有的全部 token。

    等待时间配置无效时记录警告并回退到 2 毫秒，避免转发协程退出。
    首次读取后会缓存结果，修改环境变量后需重启 Decode 进程才能生效。
    """
    if enable_env_vars("LIGHTLLM_DISABLE_PD_DECODE_TOKEN_BATCHING"):
        return 0
    value = os.getenv("LIGHTLLM_PD_DECODE_TOKEN_BATCH_WAIT_MS", "2").strip()
    if not value.isdecimal():
        logger.warning(
            f"Invalid LIGHTLLM_PD_DECODE_TOKEN_BATCH_WAIT_MS={value!r}, "
            "expected a non-negative integer, falling back to 2 ms"
        )
        return 2
    return int(value)


@lru_cache(maxsize=None)
def get_pd_node_resource_wait_timeout_seconds() -> int:
    """P/D 节点的资源等待超时，单位为秒；负数表示永久等待。"""
    return int(os.getenv("LIGHTLLM_PD_NODE_RESOURCE_WAIT_TIMEOUT_SECONDS", 20))


@lru_cache(maxsize=None)
def get_pd_node_continuation_resource_wait_timeout_seconds() -> int:
    """P/D 节点处理续跑分段时的资源等待超时，单位为秒。"""
    return max(0, int(os.getenv("LIGHTLLM_PD_NODE_CONTINUATION_RESOURCE_WAIT_TIMEOUT_SECONDS", 60)))


@lru_cache(maxsize=None)
def get_pd_node_busy_retry_timeout_seconds() -> int:
    """PD Master 收到节点繁忙错误后的最长重试时间，单位为秒；0 表示不重试。"""
    return max(0, int(os.getenv("LIGHTLLM_PD_NODE_BUSY_RETRY_TIMEOUT_SECONDS", 0)))


@lru_cache(maxsize=None)
def get_pd_cache_high_priority_max_age_seconds() -> int:
    """cache 命中请求提升为 PD 高优先级时允许的最大缓存年龄，单位为秒。"""
    return max(0, int(os.getenv("LIGHTLLM_PD_CACHE_HIGH_PRIORITY_MAX_AGE_SECONDS", 180)))


@lru_cache(maxsize=None)
def get_pd_cache_high_priority_min_prompt_tokens() -> int:
    """cache 命中请求提升为 PD 高优先级时要求的最小 prompt token 数。"""
    return max(0, int(os.getenv("LIGHTLLM_PD_CACHE_HIGH_PRIORITY_MIN_PROMPT_TOKENS", 2048)))


@lru_cache(maxsize=None)
def get_pd_long_prefix_affinity_max_age_seconds() -> int:
    """长前缀可以越过空闲节点时，前缀记录允许的最大年龄，单位为秒。"""
    return max(0, int(os.getenv("LIGHTLLM_PD_LONG_PREFIX_AFFINITY_MAX_AGE_SECONDS", 180)))


@lru_cache(maxsize=None)
def get_pd_master_tokenizer_threads() -> int:
    """每个 PD Master worker 用于分词的专用线程池线程数，默认 6。"""
    # 单 worker 1M tokens 压测（PreTrainedTokenizerFast, TOKENIZERS_PARALLELISM=false）显示
    # 6 线程是吞吐与事件循环抖动的最佳分割点：
    #   1 线程: 1.22M tok/s (1.00x), loop 抖动 p99=6.8ms / max=24ms
    #   4 线程: 4.44M tok/s (3.64x), loop 抖动 p99=23.3ms / max=69ms
    #   6 线程: 6.39M tok/s (5.24x), loop 抖动 p99=25.2ms / max=89ms（接近线性加速且抖动可控）
    #   8 线程: 7.33M tok/s (6.01x), loop 抖动 p99=31.9ms / max=192ms（边际收益减半，最大卡顿翻倍）
    #  20 线程: 10.25M tok/s (8.40x), loop 抖动 p99=210.6ms / max=954ms（单进程 GIL 吞吐上限）
    # 因此默认取 6；若多 worker 进程横向叠加较多或处于低核容器，可通过环境变量调低至 2~4。
    threads = int(os.getenv("LIGHTLLM_PD_MASTER_TOKENIZER_THREADS", "6"))
    if threads <= 0:
        raise ValueError("LIGHTLLM_PD_MASTER_TOKENIZER_THREADS must be a positive integer")
    return threads


def get_pd_master_haproxy_keep_alive_timeout_seconds() -> int:
    """返回单机多进程 PD Master 的 HAProxy `timeout http-keep-alive`（单位：秒，默认 10）。

    作用与解决的问题：
        控制多进程 PD Master 公共入口 HAProxy 在客户端侧复用 HTTP/1.1 长连接时的空闲超时。
        当客户端连接池的空闲超时高于默认值 10s 时，可通过调高本值避免 HAProxy 抢先发送 FIN/RST
        导致连接复用竞态。

    环境变量优先级与兼容：
        优先读取 ``LIGHTLLM_PD_MASTER_HAPROXY_KEEP_ALIVE_TIMEOUT``，未设置或为空白时回退读取
        ``LIGHTLLM_PD_MASTER_HTTP_KEEP_ALIVE_TIMEOUT``；二者均未设置或为空白时返回默认值 ``10``。

    取值、边界与生效方式：
        需为 ``>= 1`` 的整数秒（HAProxy 2.8 单项 timer 上限为 ``2147483s``，即 2147483647ms；
        超过该上限会在启动校验 ``haproxy -c`` 阶段报错退出）。非整数或 ``< 1`` 的取值会直接抛出
        ``ValueError``；主环境变量存在非空非法值时不会回退到备用变量。该值仅在 launcher 生成
        ``haproxy.cfg`` 时读取，修改后需重启 PD Master 生效。

    关键约束：
        HAProxy 默认启用 ``option http-server-close``，因此本配置仅作用于客户端到 HAProxy 的连接，
        HAProxy 到后端 Hypercorn worker 的连接仍在每次响应后关闭，不受 ``hypercorn_config.py``
        中 ``keep_alive_timeout = 10`` 的限制。
    """
    for env_name in (
        "LIGHTLLM_PD_MASTER_HAPROXY_KEEP_ALIVE_TIMEOUT",
        "LIGHTLLM_PD_MASTER_HTTP_KEEP_ALIVE_TIMEOUT",
    ):
        raw = os.getenv(env_name)
        if raw is None or raw.strip() == "":
            continue
        try:
            val = int(raw.strip())
        except ValueError as exc:
            raise ValueError(f"{env_name} must be an integer >= 1, got {raw!r}") from exc
        if val < 1:
            raise ValueError(f"{env_name} must be >= 1, got {raw!r}")
        return val
    return 10


@lru_cache(maxsize=None)
def get_grammar_cache_max_items() -> int:
    """节点级共享 XGrammar 产物缓存池（及 ``pd_master`` 共享校验 key LRU）的最大条目数（默认 512，正整数，重启生效）。

    作用：限制单节点 ``GrammarMetadataServer`` 共享常驻产物数（不再按 HTTP worker 数量重复乘算）。
    价值：防止海量不同短语法无限累积导致 ``/dev/shm`` 或进程常驻内存膨胀。
    约束：非法值或小于 1 的值会记录警告并回退到默认值 512；总字节另受字节上限与 SHM 硬上限约束。
    """
    return _parse_int_env(name="LIGHTLLM_GRAMMAR_CACHE_MAX_ITEMS", default=512, min_value=1)


@lru_cache(maxsize=None)
def get_grammar_cache_max_bytes() -> int:
    """节点级共享 XGrammar 常驻产物池的总字节上限（默认 256 MiB，非负整数，重启生效）。

    作用：按序列化 JSON 的 UTF-8 字节数限制节点级共享 POSIX SHM 池常驻总量，超过上限时按 LRU 淘汰旧条目。
    价值：多 HTTP worker 共享同一份产物池，避免 ``W × 256 MiB`` 重复缓存与重复编译。
    约束：单位为字节；设为 0 表示关闭共享 SHM 缓存（单次编译结果仍直接写入请求槽并随槽释放回收）；
    负数或非法值会记录警告并回退默认值；实际单条常驻上限不会超过本值。
    """
    return _parse_int_env(name="LIGHTLLM_GRAMMAR_CACHE_MAX_BYTES", default=256 * 1024 * 1024, min_value=0)


@lru_cache(maxsize=None)
def get_grammar_cache_max_entry_bytes() -> int:
    """节点级共享 XGrammar 缓存池允许写入的单条序列化语法字节上限（默认 32 MiB，非负整数，重启生效）。

    作用：超限语法跳过共享缓存池，直接返回给当前请求写入请求槽 SHM，槽位释放后立即 ``unlink`` 归还 ``/dev/shm``。
    价值：防止单条超大语法驱逐高频中小语法或长期占用 ``/dev/shm``。
    约束：单位为字节；设为 0 表示不写入共享缓存；负数或非法值会记录警告并回退默认值；
    实际生效值为与 ``LIGHTLLM_GRAMMAR_CACHE_MAX_BYTES`` 的较小值。
    """
    return _parse_int_env(name="LIGHTLLM_GRAMMAR_CACHE_MAX_ENTRY_BYTES", default=32 * 1024 * 1024, min_value=0)


@lru_cache(maxsize=None)
def get_grammar_cache_max_total_shm_bytes() -> int:
    """节点级共享 XGrammar 缓存池的 ``/dev/shm`` 硬上限（resident + writing，重启生效）。

    作用：限制共享缓存池常驻与写入中预留字节总量；超限时跳过写入共享缓存，当前请求仍可继续使用本地编译结果。
    价值：防止并发写入预留叠加打爆 ``/dev/shm``。
    约束：单位为字节，非负整数；未设置时取 ``max(512 MiB, LIGHTLLM_GRAMMAR_CACHE_MAX_BYTES)``；
    非法值或负数会记录警告并回退该默认值。
    """
    default_total = max(512 * 1024 * 1024, get_grammar_cache_max_bytes())
    return _parse_int_env(name="LIGHTLLM_GRAMMAR_CACHE_MAX_TOTAL_SHM_BYTES", default=default_total, min_value=0)


@lru_cache(maxsize=None)
def get_grammar_shm_reserve_bytes() -> int:
    """写入共享 XGrammar SHM 产物前要求 ``/dev/shm`` 保留的最低空闲字节数（默认 256 MiB，非负整数，重启生效）。

    作用：写入前通过 ``fstatvfs`` 检查可用空间，空间不足时先尝试淘汰常驻条目，仍不足则跳过写入共享缓存（服务端返回 503 由客户端捕获降级）。
    价值：避免 Linux POSIX SHM 延迟分配触发 ``SIGBUS`` 导致服务进程崩溃。
    约束：单位为字节，非负整数；负数或非法值会记录警告并回退默认值 256 MiB。
    """
    return _parse_int_env(name="LIGHTLLM_GRAMMAR_SHM_RESERVE_BYTES", default=256 * 1024 * 1024, min_value=0)


@lru_cache(maxsize=None)
def get_grammar_cache_write_timeout_s() -> float:
    """元数据 LRU 服务等待客户端完成 POSIX SHM 写入的超时时间（默认 60.0 秒，正数，重启生效）。

    作用：客户端向元数据服务申请创建 SHM 后，若写入中途崩溃/卡死未及时 commit 或 abort，
    超过该时间后后台回收线程与惰性扫描会自动回收预留字节并 ``unlink`` 该 SHM 段。
    价值：防止异常写入长期占用 ``/dev/shm`` 或阻塞同 key 后续请求。
    约束：单位为秒，必须大于 0（且为有限浮点数）；非法值或非正数会记录警告并回退默认值 60.0。
    """
    import math

    name = "LIGHTLLM_GRAMMAR_CACHE_WRITE_TIMEOUT_S"
    default = 60.0
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using default %g", name, raw, default)
        return default
    if not math.isfinite(value) or value <= 0:
        logger.warning("Ignoring %s=%r (must be finite and > 0); using default %g", name, raw, default)
        return default
    return value


@lru_cache(maxsize=None)
def get_model_grammar_cache_max_items(default: int = 512) -> int:
    """推理进程侧 XGrammar 反序列化语法缓存的最大条目数（默认 512，正整数，重启生效）。

    作用：与字节上限共同限制推理进程内已反序列化 CompiledGrammar 缓存的条目规模。
    价值：防止大量不同语法长期驻留在模型推理进程内存中。
    约束：未设置时使用调用方传入的 default（至少为 1）；非法值或小于 1 的值会记录警告并回退到该默认值。
    """
    effective_default = max(1, int(default))
    return _parse_int_env(name="LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_ITEMS", default=effective_default, min_value=1)


@lru_cache(maxsize=None)
def get_model_grammar_cache_max_bytes() -> int:
    """推理进程侧 XGrammar 语法缓存的总字节上限（默认 256 MiB，非负整数，重启生效）。

    作用：按 ``CompiledGrammar.memory_size_bytes`` 限制推理进程 LRU 缓存总量，并以输入 payload 的 SHA-256 摘要作为 key。
    价值：避免序列化 JSON 与 C++ 对象大小偏差（可达数倍），消除旧 lru_cache 长期持有完整序列化 bytes key 的内存膨胀。
    约束：单位为字节；设为 0 表示关闭缓存；负数或非法值会记录警告并回退默认值。
    """
    return _parse_int_env(name="LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_BYTES", default=256 * 1024 * 1024, min_value=0)


@lru_cache(maxsize=None)
def get_model_grammar_cache_max_entry_bytes() -> int:
    """推理进程侧允许缓存的单条 XGrammar 语法 payload 字节上限（默认 32 MiB，非负整数，重启生效）。

    作用：超出上限的语法仍会按请求反序列化执行，但跳过摘要计算与缓存写入，避免驱逐高频语法或长期驻留内存。
    价值：保护推理进程稳态 RSS 并避免超大语法对缓存命中率与 SHA-256 计算的冲击。
    约束：单位为字节；设为 0 表示不缓存任何条目；负数或非法值会记录警告并回退默认值；
    实际生效值为与 ``LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_BYTES`` 的较小值。
    """
    return _parse_int_env(name="LIGHTLLM_MODEL_GRAMMAR_CACHE_MAX_ENTRY_BYTES", default=32 * 1024 * 1024, min_value=0)


@lru_cache(maxsize=None)
def get_lightllm_url_pool_maxsize() -> int:
    return int(os.getenv("LIGHTLLM_URL_POOL_MAXSIZE", 512))


def _parse_int_env(name: str, default: int, min_value: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using default %d", name, raw, default)
        return default
    if value < min_value:
        logger.warning("Ignoring %s=%d (< %d); using default %d", name, value, min_value, default)
        return default
    return value
