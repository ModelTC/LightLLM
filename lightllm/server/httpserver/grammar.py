import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading
from typing import Any, Optional, Sequence

from lightllm.server.grammar_cache import GrammarMetadataClient
from lightllm.server.grammar_cache.server import MetaKey
from lightllm.utils.config_utils import get_eos_token_ids, get_vocab_size
from lightllm.utils.grammar_utils import create_tokenizer_info
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


def create_output_grammar_compiler(args: Any, tokenizer: Any) -> Optional["OutputGrammarCompiler"]:
    """创建语法编译器；``pd_master`` 仅做本地校验，推理节点共享 SHM 缓存池。"""
    # 阶段 1：未启用 xgrammar 时跳过编译器初始化
    if args.output_constraint_mode != "xgrammar":
        return None
    # 阶段 2：解析词表终止符与运行模式（PD master 未加载模型时从配置回退读取 eos_id）
    eos_ids = args.eos_id if args.eos_id is not None else get_eos_token_ids(args.model_dir)
    validate_only = args.run_mode == "pd_master"
    metadata_backend = GrammarMetadataClient() if args.run_mode in ("normal", "prefill", "decode") else None
    # 阶段 3：构建编译器实例
    return OutputGrammarCompiler(
        tokenizer=tokenizer,
        vocab_size=get_vocab_size(args.model_dir),
        eos_ids=eos_ids,
        timeout=args.grammar_compile_timeout,
        validate_only=validate_only,
        metadata_backend=metadata_backend,
    )


class OutputGrammarCompiler:
    """在请求进入推理流水线前编译并序列化输出语法约束。"""

    def __init__(
        self,
        tokenizer: Any,
        vocab_size: int,
        eos_ids: Sequence[int],
        timeout: float = 30.0,
        cache_size: int = 512,
        validate_only: bool = False,
        metadata_backend: Optional[GrammarMetadataClient] = None,
    ):
        import xgrammar as xgr

        # 阶段 1：初始化基础配置与 tokenizer 信息
        self.timeout = float(timeout)
        self.vocab_size = vocab_size
        self.validate_only = bool(validate_only)
        self.tokenizer_info = create_tokenizer_info(
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            eos_ids=list(eos_ids),
        )
        # 阶段 2：创建 XGrammar 编译器与独立编译线程池
        self._compiler = xgr.GrammarCompiler(self.tokenizer_info, max_threads=2, cache_enabled=False)
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="grammar-compile")
        # 阶段 3：初始化 pd_master 本地校验结果 LRU（None 表示通过，str 表示失败错误信息）
        assert cache_size >= 1, f"cache_size must be >= 1, got {cache_size}"
        self._cache_size = int(cache_size)
        self._validated_keys: OrderedDict[MetaKey, Optional[str]] = OrderedDict()

        # 阶段 4：绑定共享缓存客户端（仅校验模式不挂载远端服务）
        if self.validate_only:
            self._cache_client = None
        else:
            assert metadata_backend is not None, "metadata_backend is required when validate_only is False"
            self._cache_client = metadata_backend

    async def validate(self, kind: str, value: str) -> None:
        """在仅校验模式下验证语法合法性，仅缓存通过结果和明确的参数错误。"""
        # 阶段 1：查询本地校验结果 LRU，命中则直接放行或抛出缓存的错误信息
        key = self._make_key(kind, value)
        if key in self._validated_keys:
            error = self._validated_keys[key]
            self._validated_keys.move_to_end(key)
            if error is not None:
                raise ValueError(error)
            return
        # 阶段 2：在后台线程池执行语法编译校验（不进行 JSON 序列化）
        loop = asyncio.get_running_loop()
        error: Optional[str] = None
        try:
            await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._compile_grammar, kind, value),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError as exc:
            # 超时可能是瞬时负载抖动所致，不写入缓存以免误杀合法语法
            raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s") from exc
        except ValueError as exc:
            error = str(exc)
        except RuntimeError as exc:
            # XGrammar 的语法错误与运行时故障均可能是 RuntimeError，不能据此缓存失败。
            raise ValueError(f"Failed to compile {kind} grammar: {exc}") from exc
        # 阶段 3：写入校验结果并按 LRU 淘汰，失败时向调用方抛出 ValueError
        self._validated_keys[key] = error
        if len(self._validated_keys) > self._cache_size:
            self._validated_keys.popitem(last=False)
        if error is not None:
            raise ValueError(error)

    async def compile(self, kind: str, value: str) -> bytes:
        """编译并序列化语法约束；优先命中共享 SHM 缓存，读复核失败或未命中时回退本地编译。"""
        # 阶段 1：拦截仅校验模式并查询远端共享缓存
        if self.validate_only or self._cache_client is None:
            raise ValueError("Cannot compile serialized grammar in validate_only mode")
        key = self._make_key(kind, value)
        entry = await asyncio.to_thread(self._cache_client.query, key)
        # 阶段 2：命中时从本地 SHM 读取并复核 alloc_mark_id，复核失败则降级回退重编
        if entry.exists:
            try:
                return await asyncio.to_thread(self._cache_client.read, entry)
            except ValueError as exc:
                logger.warning("Grammar cache read verification failed; recompiling locally: %s", exc)

        # 阶段 3：在后台线程池独立执行编译与序列化
        cancelled = threading.Event()
        try:
            loop = asyncio.get_running_loop()
            # 与原编译流程一致：每次未命中独立提交任务，避免单个请求超时或取消影响其他请求
            payload = await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._compile, kind, value, cancelled),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError as exc:
            cancelled.set()
            raise ValueError(f"{kind} grammar compilation timed out after {self.timeout:g}s") from exc
        except asyncio.CancelledError:
            cancelled.set()
            raise
        except ValueError:
            raise
        except Exception as exc:
            logger.exception("Failed to compile %s output grammar", kind)
            raise ValueError(f"Failed to compile {kind} grammar: {exc}") from exc

        # 阶段 4：校验产物非空并尽力写入共享 SHM 缓存（池满或超限时由服务端拦截跳过）
        if not payload:
            raise ValueError("Compiled grammar payload is empty")
        await asyncio.to_thread(self._cache_client.write, key, payload)
        return payload

    def shutdown(self) -> None:
        """关闭编译线程池及共享缓存 RPyC 客户端连接。"""
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self._cache_client is not None:
            self._cache_client.close()

    def _make_key(self, kind: str, value: str) -> MetaKey:
        """生成 ``(kind, value_sha256)`` 形式的缓存逻辑键。"""
        return (kind, hashlib.sha256(value.encode("utf-8")).hexdigest())

    def _compile_grammar(self, kind: str, value: str):
        """按约束类型调用 XGrammar 编译为未序列化的语法对象。"""
        if kind == "json":
            return self._compiler.compile_json_schema(value)
        if kind == "regex":
            return self._compiler.compile_regex(value)
        if kind == "grammar":
            if value == "json":
                return self._compiler.compile_json_schema('{"type":"object"}')
            return self._compiler.compile_grammar(value)
        raise ValueError(f"Unsupported constraint kind: {kind}")

    def _compile(self, kind: str, value: str, cancelled: threading.Event) -> bytes:
        """编译语法并序列化为 UTF-8 JSON 字节流。"""
        if cancelled.is_set():
            return b""
        grammar = self._compile_grammar(kind, value)
        # 超时或取消后跳过可能数百 MB 的 JSON 序列化，避免后台线程白耗 CPU 与内存
        if cancelled.is_set():
            return b""
        return grammar.serialize_json().encode("utf-8")
