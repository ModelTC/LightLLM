"""按 AttConfig 和阶段选出 attention 实现。

命令行写成 --att_backend FAMILY.PHASE=NAME，例如 gqa.prefill=fa3、gdn.prefill=flashqla。
一个名字可以挂同一族的多个类，按登记顺序试，第一个构造函数接受这份配置的留下。
Native 与 Replay 的 GDN、KDA 是不同的 AttConfig，各自有一份登记。
"""

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch.distributed as dist

from lightllm.common.attention.runtime_check import runtime_is_available
from lightllm.utils.log_utils import init_logger
from .backend import (
    AttentionBackend,
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from .backends.gqa import GQAAttConfig
from .backends.gqa.fa3 import FA3GQADecodeBackend, FA3GQAPrefillBackend
from .backends.gqa.flashinfer import FlashInferGQADecodeBackend, FlashInferGQAPrefillBackend
from .backends.gqa.triton import TritonGQADecodeBackend, TritonGQAPrefillBackend
from .backends.gqa.triton_quant import TritonQuantGQADecodeBackend, TritonQuantGQAPrefillBackend
from .backends.mla import MLADecodeAttConfig, MLAPrefillAttConfig
from .backends.mla.fa3 import FA3MLADecodeBackend, FA3MLAPrefillBackend
from .backends.mla.flashinfer import FlashInferMLADecodeBackend, FlashInferMLAPrefillBackend
from .backends.mla.triton import TritonMLADecodeBackend, TritonMLAPrefillBackend
from .backends.sparse_mla import SparseMLAAttConfig, SWASparseMLAAttConfig
from .backends.sparse_mla.fa3 import FA3SparseMLADecodeBackend, FA3SparseMLAPrefillBackend
from .backends.sparse_mla.flashmla import FlashMLASparsePrefillBackend, FP8SparseMLADecodeBackend
from .backends.sparse_mla.flashmla_swa import FlashMLASWADecodeBackend, FlashMLASWAPrefillBackend
from .backends.gdn import NativeGDNAttConfig, ReplayGDNAttConfig
from .backends.gdn.native.flashqla import FlashQLAGDNPrefillBackend
from .backends.gdn.native.triton import TritonGDNDecodeBackend, TritonGDNPrefillBackend
from .backends.gdn.replay.triton import ReplayGDNDecodeBackend
from .backends.kda import NativeKDAAttConfig, ReplayKDAAttConfig
from .backends.kda.native.flashkda import FlashKDAPrefillBackend
from .backends.kda.native.triton import KDAPrefillBackend, TritonKDADecodeBackend
from .backends.kda.replay.triton import ReplayKDADecodeBackend, ReplayKDAPrefillBackend
from .backends.qsa.config import QSAAttConfig
from .backends.qsa.fa3 import QSADecodeBackend, QSAPrefillBackend

logger = init_logger(__name__)

PHASES = ("prefill", "decode")


@dataclass(frozen=True)
class Family:
    """一种 AttConfig 登记的实现。"""

    # --att_backend 里的家族名，例如 gqa.prefill=fa3 中的 gqa。
    # 同一算法的多份配置可以共用这个名字，MLA 的 prefill 和 decode 都叫 mla。
    name: str
    # 阶段 → 实现名 → 实现类。一个名字下的类按顺序试。算子在这些类的函数里导入。
    backend_paths: dict[str, dict[str, tuple[type, ...]]]
    # 阶段 → auto 的尝试顺序，靠前的优先。每个家族自己写。
    auto_priority: dict[str, tuple[str, ...]]


_REGISTRY: dict[type, Family] = {
    GQAAttConfig: Family(
        "gqa",
        {
            "prefill": {
                "triton": (TritonGQAPrefillBackend, TritonQuantGQAPrefillBackend),
                "fa3": (FA3GQAPrefillBackend,),
                "flashinfer": (FlashInferGQAPrefillBackend,),
            },
            "decode": {
                "triton": (TritonGQADecodeBackend, TritonQuantGQADecodeBackend),
                "fa3": (FA3GQADecodeBackend,),
                "flashinfer": (FlashInferGQADecodeBackend,),
            },
        },
        auto_priority={
            "prefill": ("fa3", "flashinfer", "triton"),
            "decode": ("flashinfer", "fa3", "triton"),
        },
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
        auto_priority={"prefill": ("fa3", "flashinfer", "triton")},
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
        auto_priority={"decode": ("flashinfer", "fa3", "triton")},
    ),
    SparseMLAAttConfig: Family(
        "sparse_mla",
        {
            "prefill": {
                "flashmla": (FlashMLASparsePrefillBackend,),
                "fa3": (FA3SparseMLAPrefillBackend,),
                "flashmla_sparse": (FlashMLASparsePrefillBackend, FA3SparseMLAPrefillBackend),
            },
            "decode": {
                "flashmla": (FP8SparseMLADecodeBackend,),
                "fa3": (FA3SparseMLADecodeBackend,),
                "flashmla_sparse": (FA3SparseMLADecodeBackend, FP8SparseMLADecodeBackend),
            },
        },
        # auto 只走 flashmla_sparse，按上面的顺序在 FlashMLA 和 FA3 之间试。
        # 显式的 flashmla / fa3 不会在两者之间切换。
        auto_priority={"prefill": ("flashmla_sparse",), "decode": ("flashmla_sparse",)},
    ),
    SWASparseMLAAttConfig: Family(
        "sparse_mla",
        {
            "prefill": {name: (FlashMLASWAPrefillBackend,) for name in ("flashmla", "flashmla_sparse")},
            "decode": {name: (FlashMLASWADecodeBackend,) for name in ("flashmla", "flashmla_sparse")},
        },
        auto_priority={"prefill": ("flashmla_sparse",), "decode": ("flashmla_sparse",)},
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
        auto_priority={"prefill": ("flashqla", "triton"), "decode": ("triton",)},
    ),
    ReplayGDNAttConfig: Family(
        "gdn",
        {
            "prefill": {
                "flashqla": (FlashQLAGDNPrefillBackend,),
                "triton": (TritonGDNPrefillBackend,),
            },
            "decode": {
                "triton": (ReplayGDNDecodeBackend,),
            },
        },
        auto_priority={"prefill": ("flashqla", "triton"), "decode": ("triton",)},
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
        auto_priority={"prefill": ("flashkda", "triton"), "decode": ("triton",)},
    ),
    ReplayKDAAttConfig: Family(
        "kda",
        {
            "prefill": {
                "triton": (ReplayKDAPrefillBackend,),
                "flashkda": (FlashKDAPrefillBackend,),
            },
            "decode": {
                "triton": (ReplayKDADecodeBackend,),
            },
        },
        auto_priority={"prefill": ("flashkda", "triton"), "decode": ("triton",)},
    ),
    QSAAttConfig: Family(
        "qsa",
        {
            "prefill": {"fa3": (QSAPrefillBackend,)},
            "decode": {"fa3": (QSADecodeBackend,)},
        },
        auto_priority={"prefill": ("fa3",), "decode": ("fa3",)},
    ),
}


class BackendSelector:
    """登记一个角色时，按命令行为每份配置构造一份 backend。"""

    def __init__(self, args, build_info: AttentionBuildInfo, *, role: str = "main"):
        # 启动参数。auto 会读 --att_backend、mtp_step 和 enable_ep_moe。
        self.args = args
        # 这个角色已经固定的容量。
        self.build_info = build_info
        # "main"，或 "draft0" .. "draft35"。
        self.role = role
        if args.enable_ep_moe:
            logger.info("Expert parallelism with MoE enabled, excluding flashinfer from auto-selection")

    def select(self, att_config: Any, phase: str, *, microbatch_index: int) -> AttentionBackend:
        """这个配置、阶段和 microbatch 的一份新实例。

        manager 先按 AttConfig 把层归到一组，再对每个 (阶段, microbatch, 配置) 调用一次。
        同组的层共用 manager 记下来的那一份。这里不缓存，overlap 的 index 1 会再走一遍。
        """
        # 按配置的精确类型取家族名，读 --att_backend 的 FAMILY.PHASE。没有这项就是 auto。
        # Native 和 Replay 家族名相同，所以命令行键一样，例如都是 gdn.prefill。
        registered = _REGISTRY.get(type(att_config))
        assert registered is not None
        backend_name = (getattr(self.args, "att_backend", None) or {}).get(f"{registered.name}.{phase}", "auto")
        # 显式名字不看 auto 的顺序。auto 在 decode 且 mtp_step > 0 时把 fa3 提前，EP MoE 不试 flashinfer。
        if backend_name == "auto":
            priority = auto_priority(att_config, phase, self.args.mtp_step)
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
        *,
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
            # 不做跨 rank 汇总。某个 rank 缺库时，其余 rank 仍会进入下面的机器检查广播。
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
        *,
        role: str,
        microbatch_index: int,
        sync_across_ranks: bool = False,
    ) -> tuple[Optional[AttentionBackend], list[str]]:
        """按登记顺序试这些类，返回第一个留下来的实例，以及它前面失败的原因。

        一个名字可以挂多个类，例如 gqa 的 triton 先普通实现，再量化 KV。类在登记表里，
        算子仍在函数里导入。阶段对不上抛 TypeError，不当成可跳过的失败。
        可跳过的只有三种：配置不支持时的 NotImplementedError，以及缺库时的 ImportError、OSError。
        """
        reasons: list[str] = []
        for backend_cls in backend_classes:
            backend = None
            reason = None
            label = backend_cls.__name__
            try:
                expected = PrefillAttentionBackend if phase == "prefill" else DecodeAttentionBackend
                if not issubclass(backend_cls, expected):
                    if issubclass(backend_cls, PrefillAttentionBackend):
                        actual = "prefill"
                    elif issubclass(backend_cls, DecodeAttentionBackend):
                        actual = "decode"
                    else:
                        actual = backend_cls.__name__
                    raise TypeError(f"{label} is a {actual} backend, registered for {phase}")
                backend = backend_cls(
                    role=role,
                    microbatch_index=microbatch_index,
                    att_config=att_config,
                    build_info=build_info,
                )
            except (NotImplementedError, ImportError, OSError) as error:
                reason = f"{label}: {error}"
            # 显式名字只看本 rank。auto 先 all_gather：有人构造失败就全体放弃这个类，
            # 否则成功的 rank 会停在后面的机器检查广播上。单进程只看自己的 reason。
            if sync_across_ranks and dist.is_initialized() and dist.get_world_size() > 1:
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
        *,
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
                sync_across_ranks=True,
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
                sync_across_ranks=True,
            )
            reasons.extend(failures)
        # 候选都没通过。triton 能构造出来就退回它，否则把收集到的原因抛出去。
        if triton_fallback is None:
            raise ValueError(f"no {phase} attention implementation supports {att_config}: {'; '.join(reasons)}")
        logger.warning(
            f"No {phase} attention implementation passed its runtime check for {att_config}; falling back to triton"
        )
        return triton_fallback


def backend_choices() -> dict[str, tuple[str, ...]]:
    """每个 FAMILY.PHASE 接受的实现名，auto 排在最前。"""
    choices: dict[str, dict[str, None]] = {}
    for family in _REGISTRY.values():
        for phase, implementations in family.backend_paths.items():
            names = choices.setdefault(f"{family.name}.{phase}", {"auto": None})
            names.update(dict.fromkeys(implementations))
    return {key: tuple(names) for key, names in sorted(choices.items())}


def validate_backend_overrides(overrides: dict[str, str]) -> None:
    """拒绝登记表里没有的 --att_backend 键或实现名。"""
    choices = backend_choices()
    for key, name in overrides.items():
        if key not in choices:
            raise ValueError(f"unknown attention backend key {key!r}; choose from {', '.join(choices)}")
        if name not in choices[key]:
            raise ValueError(f"invalid attention backend {name!r} for {key}; choose from {', '.join(choices[key])}")


def auto_priority(att_config: Any, phase: str, mtp_step: int = 0) -> tuple[str, ...]:
    """auto 尝试这个家族、这个阶段的顺序，靠前的先试。

    顺序来自这份 AttConfig 类型自己的 Family.auto_priority，不是全局默认表。
    decode 且 mtp_step > 0 时，若顺序里有 fa3，把它提到最前：MTP 的 decode 用 FA3
    更能吃满 Tensor Core。稀疏家族的顺序里没有 fa3 这个名字，这条提前不会作用到它。
    """
    registered = _REGISTRY.get(type(att_config))
    assert registered is not None
    priority = registered.auto_priority[phase]
    if phase == "decode" and mtp_step > 0 and "fa3" in priority:
        priority = ("fa3",) + tuple(name for name in priority if name != "fa3")
    return priority
