"""按 AttConfig 和阶段选出 attention 实现。

命令行写成 --att_backend FAMILY.PHASE=NAME，例如 gqa.prefill=fa3。
一个名字可以挂同一族的多个类，按登记顺序试，第一个接受这份配置且构造成功的留下。
未量化 GQA、分组 int8/int4、FP8 是不同的 AttConfig，家族名都是 gqa。
写了某个实现名时，只在这份 AttConfig 登记过它才会构造；分组整数只有 triton。
Native 与 Replay 的 GDN、KDA 也是不同的 AttConfig，各自有一份登记。
"""

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Union

import torch.distributed as dist

from lightllm.common.attention.backend.runtime_check import runtime_is_available
from lightllm.utils.log_utils import init_logger
from .backend import (
    AttentionBackend,
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from .backends.gqa.gqa_noquant import GQAAttConfig
from .backends.gqa.gqa_noquant.fa3_decode import FA3GQADecodeBackend
from .backends.gqa.gqa_noquant.fa3_prefill import FA3GQAPrefillBackend
from .backends.gqa.gqa_noquant.flashinfer_decode import FlashInferGQADecodeBackend
from .backends.gqa.gqa_noquant.flashinfer_prefill import FlashInferGQAPrefillBackend
from .backends.gqa.gqa_noquant.triton_decode import TritonGQADecodeBackend
from .backends.gqa.gqa_noquant.triton_prefill import TritonGQAPrefillBackend
from .backends.gqa.gqa_nvfp4 import NVFP4AttConfig
from .backends.gqa.gqa_nvfp4.fa3_prefill import NVFP4FA3PrefillBackend
from .backends.gqa.gqa_nvfp4.flashinfer_decode import NVFP4FlashInferDecodeBackend
from .backends.gqa.gqa_nvfp4.flashinfer_prefill import NVFP4FlashInferPrefillBackend
from .backends.gqa.gqa_nvfp4.triton_decode import NVFP4TritonDecodeBackend
from .backends.gqa.gqa_nvfp4.triton_prefill import NVFP4TritonPrefillBackend
from .backends.gqa.gqa_fp8kv import FP8KVAttConfig
from .backends.gqa.gqa_intxkv import IntXKVAttConfig
from .backends.gqa.gqa_fp8kv.fa3_decode import FP8FA3GQADecodeBackend
from .backends.gqa.gqa_fp8kv.fa3_prefill import FP8FA3GQAPrefillBackend
from .backends.gqa.gqa_fp8kv.flashinfer_decode import FP8FlashInferGQADecodeBackend
from .backends.gqa.gqa_fp8kv.flashinfer_prefill import FP8FlashInferGQAPrefillBackend
from .backends.gqa.gqa_intxkv.triton_decode import TritonQuantGQADecodeBackend
from .backends.gqa.gqa_intxkv.triton_prefill import TritonQuantGQAPrefillBackend
from .backends.mla import MLADecodeAttConfig, MLAPrefillAttConfig
from .backends.mla.fa3_decode import FA3MLADecodeBackend
from .backends.mla.fa3_prefill import FA3MLAPrefillBackend
from .backends.mla.flashinfer_decode import FlashInferMLADecodeBackend
from .backends.mla.flashinfer_prefill import FlashInferMLAPrefillBackend
from .backends.mla.triton_decode import TritonMLADecodeBackend
from .backends.mla.triton_prefill import TritonMLAPrefillBackend
from .backends.sparse_mla.nope import NopeSparseMLAAttConfig
from .backends.sparse_mla.nope.fa3_decode import NopeFA3SparseMLADecodeBackend
from .backends.sparse_mla.nope.fa3_prefill import NopeFA3SparseMLAPrefillBackend
from .backends.sparse_mla.nope.flashmla_decode import NopeFP8SparseMLADecodeBackend
from .backends.sparse_mla.nope.flashmla_prefill import NopeFlashMLASparsePrefillBackend
from .backends.sparse_mla.rope import RopeSparseMLAAttConfig
from .backends.sparse_mla.rope.fa3_decode import RopeFA3SparseMLADecodeBackend
from .backends.sparse_mla.rope.flashmla_decode import RopeFP8SparseMLADecodeBackend
from .backends.sparse_mla.rope.flashmla_prefill import RopeFlashMLASparsePrefillBackend
from .backends.cx_swa import CxSWAAttConfig, NVFP4CxSWAAttConfig
from .backends.cx_swa.flashmla_decode import FlashMLACxSWADecodeBackend
from .backends.cx_swa.flashmla_prefill import FlashMLACxSWAPrefillBackend
from .backends.cx_swa.nvfp4_fa3_decode import NVFP4CxSWADecodeBackend
from .backends.cx_swa.nvfp4_fa3_prefill import NVFP4CxSWAPrefillBackend
from .backends.gdn import NativeGDNAttConfig, ReplayGDNAttConfig
from .backends.gdn.native.flashqla_prefill import FlashQLAGDNPrefillBackend
from .backends.gdn.native.triton_decode import TritonGDNDecodeBackend
from .backends.gdn.native.triton_prefill import TritonGDNPrefillBackend
from .backends.gdn.replay.flashqla_prefill import ReplayFlashQLAGDNPrefillBackend
from .backends.gdn.replay.triton_decode import ReplayGDNDecodeBackend
from .backends.gdn.replay.triton_prefill import ReplayGDNPrefillBackend
from .backends.kda import NativeKDAAttConfig, ReplayKDAAttConfig
from .backends.kda.native.flashkda_prefill import FlashKDAPrefillBackend
from .backends.kda.replay.flashkda_prefill import ReplayFlashKDAPrefillBackend
from .backends.kda.native.triton_prefill import KDAPrefillBackend
from .backends.kda.native.triton_decode import TritonKDADecodeBackend
from .backends.kda.replay.triton_decode import ReplayKDADecodeBackend
from .backends.kda.replay.triton_prefill import ReplayKDAPrefillBackend
from .backends.qsa.qsa_noquant import QSAAttConfig
from .backends.qsa.qsa_noquant.fa3_decode import FA3QSADecodeBackend
from .backends.qsa.qsa_noquant.fa3_prefill import FA3QSAPrefillBackend
from .backends.qsa.qsa_fp8_per_tensor import FP8PerTensorQSAAttConfig
from .backends.qsa.qsa_fp8_per_tensor.fa3_decode import FP8PerTensorFA3QSADecodeBackend
from .backends.qsa.qsa_fp8_per_tensor.fa3_prefill import FP8PerTensorFA3QSAPrefillBackend
from .backends.qsa.qsa_fp8_per_head import FP8PerHeadQSAAttConfig
from .backends.qsa.qsa_fp8_per_head.fa3_decode import FP8PerHeadFA3QSADecodeBackend
from .backends.qsa.qsa_fp8_per_head.fa3_prefill import FP8PerHeadFA3QSAPrefillBackend

logger = init_logger(__name__)

PHASES = ("prefill", "decode")


# 一项 auto 顺序：固定元组，或按这份 config 算出元组的函数。
AutoPriority = Union[tuple[str, ...], Callable[[Any], tuple[str, ...]]]


@dataclass(frozen=True)
class Family:
    """一种 AttConfig 登记的实现。"""

    # --att_backend 里的家族名，例如 gqa.prefill=fa3 中的 gqa。
    # 同一算法的多份配置共用这个名字。未量化、intx、FP8 都叫 gqa；MLA 的 prefill 和 decode 都叫 mla。
    name: str
    # 阶段 → 实现名 → 实现类。一个名字下的类按顺序试。算子在这些类的函数里导入。
    backend_paths: dict[str, dict[str, tuple[type, ...]]]
    # 靠前的优先。没实现的阶段是空元组。只有顺序要看 config 时才写成函数。
    prefill_auto_priority: AutoPriority
    decode_auto_priority: AutoPriority
    # mtp_step > 0 时替换 decode 顺序。None 表示仍用 decode_auto_priority。
    mtp_decode_auto_priority: Optional[AutoPriority] = None


_REGISTRY: dict[type, Family] = {
    # 未量化、分组整数、FP8 的命令行都是 gqa.prefill / gqa.decode。
    GQAAttConfig: Family(
        "gqa",
        {
            "prefill": {
                "triton": (TritonGQAPrefillBackend,),
                "fa3": (FA3GQAPrefillBackend,),
                "flashinfer": (FlashInferGQAPrefillBackend,),
            },
            "decode": {
                "triton": (TritonGQADecodeBackend,),
                "fa3": (FA3GQADecodeBackend,),
                "flashinfer": (FlashInferGQADecodeBackend,),
            },
        },
        prefill_auto_priority=GQAAttConfig.prefill_auto_priority,
        decode_auto_priority=("flashinfer", "fa3", "triton"),
        mtp_decode_auto_priority=("fa3", "flashinfer", "triton"),
    ),
    IntXKVAttConfig: Family(
        "gqa",
        {
            "prefill": {"triton": (TritonQuantGQAPrefillBackend,)},
            "decode": {"triton": (TritonQuantGQADecodeBackend,)},
        },
        prefill_auto_priority=("triton",),
        decode_auto_priority=("triton",),
    ),
    NVFP4AttConfig: Family(
        "gqa",
        {
            "prefill": {
                "triton": (NVFP4TritonPrefillBackend,),
                "fa3": (NVFP4FA3PrefillBackend,),
                "flashinfer": (NVFP4FlashInferPrefillBackend,),
            },
            "decode": {
                "triton": (NVFP4TritonDecodeBackend,),
                "flashinfer": (NVFP4FlashInferDecodeBackend,),
            },
        },
        prefill_auto_priority=("fa3", "flashinfer", "triton"),
        decode_auto_priority=("flashinfer", "triton"),
        mtp_decode_auto_priority=("triton",),
    ),
    FP8KVAttConfig: Family(
        "gqa",
        {
            "prefill": {
                "fa3": (FP8FA3GQAPrefillBackend,),
                "flashinfer": (FP8FlashInferGQAPrefillBackend,),
            },
            "decode": {
                "fa3": (FP8FA3GQADecodeBackend,),
                "flashinfer": (FP8FlashInferGQADecodeBackend,),
            },
        },
        prefill_auto_priority=("fa3", "flashinfer"),
        decode_auto_priority=("flashinfer", "fa3"),
        mtp_decode_auto_priority=("fa3", "flashinfer"),
    ),
    MLAPrefillAttConfig: Family(
        "mla",
        {
            "prefill": {
                "triton": (TritonMLAPrefillBackend,),
                "fa3": (FA3MLAPrefillBackend,),
                "flashinfer": (FlashInferMLAPrefillBackend,),
            }
        },
        prefill_auto_priority=("fa3", "flashinfer", "triton"),
        decode_auto_priority=(),
    ),
    MLADecodeAttConfig: Family(
        "mla",
        {
            "decode": {
                "triton": (TritonMLADecodeBackend,),
                "fa3": (FA3MLADecodeBackend,),
                "flashinfer": (FlashInferMLADecodeBackend,),
            }
        },
        prefill_auto_priority=(),
        decode_auto_priority=("flashinfer", "fa3", "triton"),
        mtp_decode_auto_priority=("fa3", "flashinfer", "triton"),
    ),
    RopeSparseMLAAttConfig: Family(
        "sparse_mla",
        {
            "prefill": {
                "flashmla": (RopeFlashMLASparsePrefillBackend,),
                "flashmla_sparse": (RopeFlashMLASparsePrefillBackend,),
            },
            "decode": {
                "flashmla": (RopeFP8SparseMLADecodeBackend,),
                "fa3": (RopeFA3SparseMLADecodeBackend,),
                "flashmla_sparse": (RopeFA3SparseMLADecodeBackend, RopeFP8SparseMLADecodeBackend),
            },
        },
        # origin/main 只选 flashmla_sparse，所以这个名字排在最前。
        prefill_auto_priority=("flashmla_sparse", "flashmla"),
        decode_auto_priority=("flashmla_sparse", "fa3", "flashmla"),
    ),
    NopeSparseMLAAttConfig: Family(
        "sparse_mla",
        {
            "prefill": {
                "flashmla": (NopeFlashMLASparsePrefillBackend,),
                "fa3": (NopeFA3SparseMLAPrefillBackend,),
                "flashmla_sparse": (NopeFlashMLASparsePrefillBackend, NopeFA3SparseMLAPrefillBackend),
            },
            "decode": {
                "flashmla": (NopeFP8SparseMLADecodeBackend,),
                "fa3": (NopeFA3SparseMLADecodeBackend,),
                "flashmla_sparse": (NopeFA3SparseMLADecodeBackend, NopeFP8SparseMLADecodeBackend),
            },
        },
        prefill_auto_priority=("flashmla_sparse", "flashmla", "fa3"),
        decode_auto_priority=("flashmla_sparse", "fa3", "flashmla"),
    ),
    # CxSWA：x 是 compress_ratio。命令行用 cx_swa.prefill / cx_swa.decode。
    NVFP4CxSWAAttConfig: Family(
        "cx_swa",
        {
            "prefill": {
                "fa3": (NVFP4CxSWAPrefillBackend,),
            },
            "decode": {
                "fa3": (NVFP4CxSWADecodeBackend,),
            },
        },
        prefill_auto_priority=("fa3",),
        decode_auto_priority=("fa3",),
    ),
    CxSWAAttConfig: Family(
        "cx_swa",
        {
            "prefill": {
                "flashmla": (FlashMLACxSWAPrefillBackend,),
            },
            "decode": {
                "flashmla": (FlashMLACxSWADecodeBackend,),
            },
        },
        prefill_auto_priority=("flashmla",),
        decode_auto_priority=("flashmla",),
    ),
    NativeGDNAttConfig: Family(
        "gdn",
        {
            "prefill": {
                "flashqla": (FlashQLAGDNPrefillBackend,),
                "triton": (TritonGDNPrefillBackend,),
            },
            "decode": {
                "triton": (TritonGDNDecodeBackend,),
            },
        },
        prefill_auto_priority=("flashqla", "triton"),
        decode_auto_priority=("triton",),
    ),
    ReplayGDNAttConfig: Family(
        "gdn",
        {
            "prefill": {
                "flashqla": (ReplayFlashQLAGDNPrefillBackend,),
                "triton": (ReplayGDNPrefillBackend,),
            },
            "decode": {
                "triton": (ReplayGDNDecodeBackend,),
            },
        },
        prefill_auto_priority=("flashqla", "triton"),
        decode_auto_priority=("triton",),
    ),
    # flashkda 独占自己的 prefill。选中之后每步都走 FlashKDA，triton prefill 不会再加载它。
    NativeKDAAttConfig: Family(
        "kda",
        {
            "prefill": {
                "triton": (KDAPrefillBackend,),
                "flashkda": (FlashKDAPrefillBackend,),
            },
            "decode": {
                "triton": (TritonKDADecodeBackend,),
            },
        },
        prefill_auto_priority=("flashkda", "triton"),
        decode_auto_priority=("triton",),
    ),
    ReplayKDAAttConfig: Family(
        "kda",
        {
            "prefill": {
                "triton": (ReplayKDAPrefillBackend,),
                "flashkda": (ReplayFlashKDAPrefillBackend,),
            },
            "decode": {
                "triton": (ReplayKDADecodeBackend,),
            },
        },
        prefill_auto_priority=("flashkda", "triton"),
        decode_auto_priority=("triton",),
    ),
    # 未量化、per-tensor FP8 与 per-head FP8 的命令行都是 qsa.prefill / qsa.decode。
    QSAAttConfig: Family(
        "qsa",
        {
            "prefill": {"fa3": (FA3QSAPrefillBackend,)},
            "decode": {"fa3": (FA3QSADecodeBackend,)},
        },
        prefill_auto_priority=("fa3",),
        decode_auto_priority=("fa3",),
    ),
    FP8PerTensorQSAAttConfig: Family(
        "qsa",
        {
            "prefill": {"fa3": (FP8PerTensorFA3QSAPrefillBackend,)},
            "decode": {"fa3": (FP8PerTensorFA3QSADecodeBackend,)},
        },
        prefill_auto_priority=("fa3",),
        decode_auto_priority=("fa3",),
    ),
    FP8PerHeadQSAAttConfig: Family(
        "qsa",
        {
            "prefill": {"fa3": (FP8PerHeadFA3QSAPrefillBackend,)},
            "decode": {"fa3": (FP8PerHeadFA3QSADecodeBackend,)},
        },
        prefill_auto_priority=("fa3",),
        decode_auto_priority=("fa3",),
    ),
}


class BackendSelector:
    """登记一个角色时，按命令行为每份配置构造一份 backend。"""

    def __init__(self, args, build_info: AttentionBuildInfo, role: str = "main"):
        # 启动参数。auto 会读 --att_backend、mtp_step 和 enable_ep_moe。
        self.args = args
        # 这个角色已经固定的容量。
        self.build_info = build_info
        # "main"，或 "draft0" .. "draft35"。
        self.role = role
        if args.enable_ep_moe:
            logger.info("Expert parallelism with MoE enabled, excluding flashinfer from auto-selection")

    def select(self, att_config: Any, phase: str, microbatch_index: int) -> AttentionBackend:
        """这个配置、阶段和 microbatch 的一份新实例。

        manager 先按 AttConfig 把层归到一组，再对每个 (阶段, microbatch, 配置) 调用一次。
        同组的层共用 manager 记下来的那一份。这里不缓存，overlap 的 index 1 会再走一遍。
        """
        # 按配置的精确类型取家族名，读 --att_backend 的 FAMILY.PHASE。没有这项就是 auto。
        # Native 和 Replay 家族名相同，所以命令行键一样，例如都是 gdn.prefill。
        registered = _REGISTRY.get(type(att_config))
        assert registered is not None
        backend_name = self.args.att_backend.get(f"{registered.name}.{phase}", "auto")
        # 显式名字不看 auto 的顺序。mtp_step > 0 且写了 MTP 顺序时用它。元组直接用，函数再看 config。
        # EP MoE 不试 flashinfer。
        if backend_name == "auto":
            assert phase in PHASES
            if phase == "prefill":
                chosen = registered.prefill_auto_priority
            else:
                chosen = registered.decode_auto_priority
                if self.args.mtp_step > 0 and registered.mtp_decode_auto_priority is not None:
                    chosen = registered.mtp_decode_auto_priority
            priority = chosen(att_config=att_config) if callable(chosen) else chosen
            excluded = ("flashinfer",) if self.args.enable_ep_moe else ()
        else:
            priority = ()
            excluded = ()
        return self._choose(
            att_config=att_config,
            phase=phase,
            backend_name=backend_name,
            build_info=self.build_info,
            role=self.role,
            microbatch_index=microbatch_index,
            priority=priority,
            excluded=excluded,
        )

    # --- 辅助函数 ---
    @staticmethod
    def _choose(
        att_config: Any,
        phase: str,
        backend_name: str,
        build_info: AttentionBuildInfo,
        role: str,
        microbatch_index: int,
        priority: Sequence[str],
        excluded: Sequence[str],
    ) -> AttentionBackend:
        """按已经定好的名字或优先级构造。命令行和 mtp 的调整由调用方做完。"""
        assert phase in PHASES
        # 按 AttConfig 的精确类型取这张阶段表。基类不会命中 Native 或 Replay。
        registered = _REGISTRY.get(type(att_config))
        assert registered is not None
        backend_paths = registered.backend_paths.get(phase)
        assert backend_paths is not None
        if backend_name != "auto":
            # 显式名字只构造这一个实现。失败直接报错，不改试别的名字，也不退回 triton。
            if backend_name not in backend_paths:
                raise ValueError(
                    f"{phase} attention {backend_name!r} is not available for {att_config}; "
                    f"choose from {tuple(backend_paths)}"
                )
            # 所有 rank 都确认构造成功后，才能进入机器检查广播。
            backend, reasons = BackendSelector._construct(
                backend_classes=backend_paths[backend_name],
                att_config=att_config,
                phase=phase,
                build_info=build_info,
                role=role,
                microbatch_index=microbatch_index,
            )
            if backend is None:
                raise ValueError(
                    f"{phase} attention {backend_name!r} does not support {att_config}: {'; '.join(reasons)}"
                )
            # 构造成功后再确认这台机器能跑。失败同样直接报错。
            if not runtime_is_available(
                backend_cls=type(backend),
                role=backend.role,
                att_config=att_config,
                build_info=build_info,
            ):
                raise ValueError(
                    f"{phase} attention {backend_name!r} is not available on this machine for {att_config}"
                )
            return backend
        # auto：按优先级试。候选都过不了机器检查时，退回能构造出来的 triton。
        return BackendSelector._select_auto(
            backend_paths=backend_paths,
            att_config=att_config,
            phase=phase,
            build_info=build_info,
            role=role,
            microbatch_index=microbatch_index,
            priority=priority,
            excluded=excluded,
        )

    @staticmethod
    def _construct(
        backend_classes: Sequence[type],
        att_config: Any,
        phase: str,
        build_info: AttentionBuildInfo,
        role: str,
        microbatch_index: int,
    ) -> tuple[Optional[AttentionBackend], list[str]]:
        """按登记顺序试这些类，先校验配置支持再构造实例，返回第一个留下来的实例，以及它前面失败的原因。

        一个名字可以挂多个类，按顺序试。类在登记表里，
        算子仍在函数里导入。阶段对不上抛 TypeError，不当成可跳过的失败。
        配置检查或构造阶段抛出的异常均记录原因并继续尝试后续实现。
        """
        reasons: list[str] = []
        for backend_cls in backend_classes:
            backend = None
            reason = None
            label = backend_cls.__name__
            expected = PrefillAttentionBackend if phase == "prefill" else DecodeAttentionBackend
            if not issubclass(backend_cls, expected):
                if issubclass(backend_cls, PrefillAttentionBackend):
                    actual = "prefill"
                elif issubclass(backend_cls, DecodeAttentionBackend):
                    actual = "decode"
                else:
                    actual = backend_cls.__name__
                raise TypeError(f"{label} is a {actual} backend, registered for {phase}")
            try:
                backend_cls.check_att_config_supported(role, att_config, build_info)
                backend = backend_cls(
                    role=role,
                    microbatch_index=microbatch_index,
                    att_config=att_config,
                    build_info=build_info,
                )
            except BaseException as error:
                reason = f"{label}: {error}"
            # 任一 rank 构造失败时一起放弃这一实现，避免其他 rank 等待机器检查广播。
            if dist.is_initialized() and dist.get_world_size() > 1:
                reports = [None] * dist.get_world_size()
                dist.all_gather_object(reports, reason)
                if all(report == reports[0] for report in reports):
                    failures = [reports[0]] if reports[0] else []
                else:
                    failures = [f"rank {rank}: {report}" for rank, report in enumerate(reports) if report]
            else:
                failures = [reason] if reason else []
            if not failures:
                return backend, reasons
            reasons.extend(failures)
        return None, reasons

    @staticmethod
    def _select_auto(
        backend_paths: dict,
        att_config: Any,
        phase: str,
        build_info: AttentionBuildInfo,
        role: str,
        microbatch_index: int,
        priority: Sequence[str],
        excluded: Sequence[str],
    ) -> AttentionBackend:
        """按 priority 试候选，都不通过时退回能构造出来的 triton。"""
        # 只留下这张表里有、且没有被排除的名字，先后不变。
        candidates = [name for name in priority if name in backend_paths and name not in excluded]
        reasons: list[str] = []
        triton_fallback: Optional[AttentionBackend] = None
        for name in candidates:
            # 各 rank 先对齐构造失败，再做机器检查。第一个两者都通过的留下。
            backend, failures = BackendSelector._construct(
                backend_classes=backend_paths[name],
                att_config=att_config,
                phase=phase,
                build_info=build_info,
                role=role,
                microbatch_index=microbatch_index,
            )
            reasons.extend(failures)
            if backend is None:
                continue
            # triton 即使机器检查没过也留着，作为最后的退路。它在候选里会先按候选检查一次。
            if name == "triton":
                triton_fallback = backend
            if runtime_is_available(
                backend_cls=type(backend),
                role=backend.role,
                att_config=att_config,
                build_info=build_info,
            ):
                logger.info(f"Auto-selected {name} for {phase} attention")
                return backend
            reasons.append(f"{name}: runtime check failed")
        # priority 里没有 triton 时补构造一次，不再做机器检查。Triton 用基类空检查，检查也会直接通过。
        if "triton" not in candidates:
            triton_fallback, failures = BackendSelector._construct(
                backend_classes=backend_paths.get("triton", ()),
                att_config=att_config,
                phase=phase,
                build_info=build_info,
                role=role,
                microbatch_index=microbatch_index,
            )
            reasons.extend(failures)
        # 候选都没通过。triton 能构造出来就退回它，否则把收集到的原因抛出去。
        if triton_fallback is None:
            raise ValueError(f"no {phase} attention implementation supports {att_config}: {'; '.join(reasons)}")
        logger.warning(
            f"No {phase} attention implementation passed its runtime check for {att_config}; falling back to triton"
        )
        return triton_fallback


def register_attention_backend(
    *,
    att_config_cls: type,
    phase: str,
    name: str,
    backend_classes: Union[type, Sequence[type]],
    prepend_auto_priority: bool = False,
    prepend_mtp_decode_auto_priority: bool = False,
    replace: bool = False,
) -> None:
    """向现有 AttConfig 族动态注册额外或硬件平台专属的 attention backend。

    设计初衷：复用 ``BackendSelector`` 既有的 ``AttConfig`` 分族、多实现回退、配置兼容性检查与
    子进程 runtime 检查体系，避免在 ``lightllm/platform`` 中维护第二套割裂的注意力注册表。
    外部硬件平台插件或 ``--extra_plugins`` 插件可调用本函数向 ``_REGISTRY`` 注入新的 prefill/decode
    实现，使模型无需修改代码即可通过 ``auto`` 或 ``--att_backend FAMILY.PHASE=NAME`` 选中它。

    实现契约：
    - 写入时复制阶段字典并重建不可变 ``Family``，避免原地修改已有条目；
    - 登记期即校验阶段基类（``PrefillAttentionBackend`` / ``DecodeAttentionBackend``），提前暴露误配；
    - 置顶 auto 优先级时同时兼容固定元组与按 ``att_config`` 动态计算的 ``Callable`` 优先级函数。
    """
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    family: Optional[Family] = _REGISTRY.get(att_config_cls)
    if family is None:
        raise KeyError(f"AttConfig class {att_config_cls!r} is not registered in BackendSelector.")
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError(f"attention backend name must be a non-empty trimmed string, got {name!r}")
    if name == "auto":
        raise ValueError("attention backend name cannot be 'auto'")
    if prepend_mtp_decode_auto_priority and phase != "decode":
        raise ValueError("prepend_mtp_decode_auto_priority is only valid when phase == 'decode'")

    classes: tuple[type, ...] = (backend_classes,) if isinstance(backend_classes, type) else tuple(backend_classes)
    if not classes:
        raise ValueError(f"backend_classes must be non-empty when registering {name!r}")
    expected_base: type = PrefillAttentionBackend if phase == "prefill" else DecodeAttentionBackend
    for backend_cls in classes:
        if not isinstance(backend_cls, type) or not issubclass(backend_cls, expected_base):
            raise TypeError(
                f"backend class {backend_cls!r} must be a subclass of {expected_base.__name__} for phase {phase!r}"
            )

    existing_phase: dict[str, tuple[type, ...]] = family.backend_paths.get(phase, {})
    if name in existing_phase and not replace:
        raise ValueError(
            f"{phase} attention backend {name!r} is already registered for {att_config_cls.__name__}; "
            "pass replace=True to override it."
        )

    new_backend_paths: dict[str, dict[str, tuple[type, ...]]] = {
        phase_key: dict(impls) for phase_key, impls in family.backend_paths.items()
    }
    new_backend_paths.setdefault(phase, {})[name] = classes

    prefill_priority: AutoPriority = family.prefill_auto_priority
    decode_priority: AutoPriority = family.decode_auto_priority
    mtp_decode_priority: Optional[AutoPriority] = family.mtp_decode_auto_priority

    if prepend_auto_priority:
        if phase == "prefill":
            prefill_priority = _prepend_auto_priority(priority=prefill_priority, name=name)
        else:
            decode_priority = _prepend_auto_priority(priority=decode_priority, name=name)

    if prepend_mtp_decode_auto_priority:
        base_mtp_priority = mtp_decode_priority if mtp_decode_priority is not None else decode_priority
        mtp_decode_priority = _prepend_auto_priority(priority=base_mtp_priority, name=name)

    _REGISTRY[att_config_cls] = Family(
        name=family.name,
        backend_paths=new_backend_paths,
        prefill_auto_priority=prefill_priority,
        decode_auto_priority=decode_priority,
        mtp_decode_auto_priority=mtp_decode_priority,
    )


def validate_backend_overrides(overrides: dict[str, str]) -> None:
    """拒绝登记表里没有的 --att_backend 键，以及该 FAMILY.PHASE 不能选的实现名。

    命令行解析时调用。每个键都接受 auto，其余名字按登记顺序。
    """
    choices: dict[str, dict[str, None]] = {}
    for family in _REGISTRY.values():
        for phase, implementations in family.backend_paths.items():
            names = choices.setdefault(f"{family.name}.{phase}", {"auto": None})
            names.update(dict.fromkeys(implementations))
    offered = {key: tuple(names) for key, names in sorted(choices.items())}
    for key, name in overrides.items():
        if key not in offered:
            raise ValueError(f"unknown attention backend key {key!r}; choose from {', '.join(offered)}")
        if name not in offered[key]:
            raise ValueError(f"invalid attention backend {name!r} for {key}; choose from {', '.join(offered[key])}")


def _prepend_auto_priority(priority: AutoPriority, name: str) -> AutoPriority:
    if callable(priority):

        def wrapped(att_config: Any) -> tuple[str, ...]:
            items = priority(att_config=att_config)
            return (name, *(item for item in items if item != name))

        return wrapped
    return (name, *(item for item in priority if item != name))
