import math
import os
from typing import Optional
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
def get_grammar_cache_max_total_shm_bytes() -> int:
    """节点级共享 XGrammar 预分配 SHM 池容量上限（默认 512 MiB，至少 4096 字节，向下按 4 KiB 页对齐，重启生效）。

    作用：控制服务端启动时预分配的单块 4 KiB 分页 POSIX SHM 池大小；
    空闲页不足时按 LRU 淘汰旧条目，仍不足则跳过写入共享缓存，当前请求仍可继续使用本地编译结果。
    价值：多 HTTP worker 共享同一份产物池，消除运行期频繁创建/删除小段 SHM 文件的开销与碎片问题，并限制 ``/dev/shm`` 占用。
    约束：单位为字节，至少为 4096；小于 4096 或非法值会记录警告并回退默认值 512 MiB。
    """
    return _parse_int_env(name="LIGHTLLM_GRAMMAR_CACHE_MAX_TOTAL_SHM_BYTES", default=512 * 1024 * 1024, min_value=4096)


@lru_cache(maxsize=None)
def get_grammar_cache_max_entry_bytes() -> int:
    """节点级共享 XGrammar 缓存池允许写入的单条序列化语法字节上限（默认 32 MiB，正整数，重启生效）。

    作用：超限语法跳过共享缓存池，直接返回给当前请求写入请求槽 SHM（按槽复用）。
    价值：防止单条超大语法驱逐高频中小语法或长期占用 ``/dev/shm``。
    约束：单位为字节，必须为正整数；小于 1 或非法值会记录警告并回退默认值 32 MiB；
    实际生效值为与 ``LIGHTLLM_GRAMMAR_CACHE_MAX_TOTAL_SHM_BYTES`` 的较小值。
    """
    return _parse_int_env(name="LIGHTLLM_GRAMMAR_CACHE_MAX_ENTRY_BYTES", default=32 * 1024 * 1024, min_value=1)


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


def get_flashinfer_gin_fp4_mode() -> Optional[str]:
    """解析 ``LIGHTLLM_FLASHINFER_GIN_FP4`` 环境变量，返回 ``'mxfp4'``、``'nvfp4'`` 或 ``None``（默认关闭，重启生效）。

    作用：配合 ``LIGHTLLM_FLASHINFER_GIN=1`` 在 Hopper 单机 EP2/4/8 上将 FP8-B128 路由专家在加载期
    流式转换为紧凑 E2M1 FP4（MXFP4 block-32 UE8M0 或 NVFP4 block-16 E4M3 + global scale）。
    价值：在 8×H100 80GB EP8 下将路由专家权重显存由 ~68 GB/卡降至 ~36.1 GB/卡（MXFP4），释放更多 KV Cache 空间。
    约束：合法取值为空/``0``/``false``/``off``/``none``（关闭）、``mxfp4``/``1``/``true``/``on``、``nvfp4``，非法值抛出 ``ValueError``。
    """
    raw = os.getenv("LIGHTLLM_FLASHINFER_GIN_FP4", "").strip().lower()
    if raw in ("", "0", "false", "off", "none"):
        return None
    if raw in ("mxfp4", "1", "true", "on"):
        return "mxfp4"
    if raw == "nvfp4":
        return "nvfp4"
    raise ValueError(f"Unsupported LIGHTLLM_FLASHINFER_GIN_FP4={raw!r}; expected one of 'mxfp4', 'nvfp4', or unset.")


def get_flashinfer_gin_prefill_cluster_scale() -> float:
    """Prefill 阶段 SM90 FP4 MegaMoE 集群占用比例（默认 ``0.95``，取值范围 ``(0, 1]``，重启生效）。

    作用：通过 ``LIGHTLLM_FI_GIN_PREFILL_CLUSTER_SCALE`` 控制 Prefill 阶段持久 MegaMoE kernel 占用的 SM 集群比例。
    价值：在 Prefill 阶段为并发 KV cache 传输与辅助流预留少量 SM，降低跨流争用并保持高吞吐。
    约束：须为有限浮点数且满足 ``0 < value <= 1.0``；未设置或空白返回默认 ``0.95``；非法或越界值抛出 ``ValueError``。
    """
    raw = os.getenv("LIGHTLLM_FI_GIN_PREFILL_CLUSTER_SCALE", "").strip()
    if not raw:
        return 0.95
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"LIGHTLLM_FI_GIN_PREFILL_CLUSTER_SCALE must be a float in (0, 1], got {raw!r}") from exc
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValueError(f"LIGHTLLM_FI_GIN_PREFILL_CLUSTER_SCALE must be in (0, 1], got {val}")
    return val


def get_flashinfer_moe_tree() -> Optional[str]:
    """可选覆盖 SM90 FlashInfer MegaMoE 包搜索路径（默认 None 不覆盖，重启生效）。

    作用：通过 ``LIGHTLLM_FLASHINFER_MOE_TREE`` 将外部 SM90 FlashInfer MegaMoE 包目录插入
    ``flashinfer.__path__`` 首位，而不替换主环境已安装的 FlashInfer sampling 组件。
    价值：支持在不覆盖容器全局 FlashInfer wheel 的前提下启用 SM90 CuTeDSL MegaMoE 后端。
    约束：未设置或为空白字符串时返回 ``None``；仅在 ``LIGHTLLM_FLASHINFER_GIN`` 启用时生效。
    """
    raw = os.getenv("LIGHTLLM_FLASHINFER_MOE_TREE", "").strip()
    return raw or None


def get_flashinfer_gin_symm_arena_mb() -> Optional[int]:
    """单机无 nvshmem4py 时，PyTorch ``_symmetric_memory`` NVLink 对称内存池容量（MB，默认 None 按容量自动选择，重启生效）。

    作用：通过 ``LIGHTLLM_FI_GIN_SYMM_ARENA_MB`` 显式指定单机 NVLink 对称内存 slab 大小，
    供 SM90 FlashInfer MegaMoE 跨 rank 共享统一 ``peer_offsets``。
    价值：在缺少 ``nvshmem4py`` 的单机环境下避免对称内存池过小导致 OOM 或过大挤占 KV cache。
    约束：单位为 MB，须为正整数（> 0）；未设置或空白返回 ``None``（自动按容量选用 256/512/1024 MB）；
    非整数或 <= 0 时抛出 ``ValueError``。
    """
    raw = os.getenv("LIGHTLLM_FI_GIN_SYMM_ARENA_MB", "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"LIGHTLLM_FI_GIN_SYMM_ARENA_MB must be a positive integer, got {raw!r}") from exc
    if val <= 0:
        raise ValueError(f"LIGHTLLM_FI_GIN_SYMM_ARENA_MB must be > 0, got {val}")
    return val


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
