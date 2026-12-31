"""按 AttConfig 和阶段选出 attention 实现。

命令行写成 --att_backend FAMILY.PHASE=NAME，例如 gqa.prefill=fa3。
一个名字可以挂同一族的多个类，按登记顺序试，第一个接受这份配置且构造成功的留下。
未量化 GQA、分组 int8/int4、FP8 是不同的 AttConfig，家族名都是 gqa。
写了某个实现名时，只在这份 AttConfig 登记过它才会构造；分组整数只有 triton。
Native 与 Replay 的 GDN、KDA 也是不同的 AttConfig，各自有一份登记。
"""

from typing import Any, Optional, Sequence

import torch.distributed as dist

from lightllm.common.attention.backend.runtime_check import runtime_is_available
from lightllm.utils.log_utils import init_logger
from .backend import (
    AttentionBackend,
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from .registries import Family, get_platform_registry

logger = init_logger(__name__)

PHASES = ("prefill", "decode")


class BackendSelector:
    """登记一个角色时，按命令行为每份配置构造一份 backend。"""

    def __init__(self, args, build_info: AttentionBuildInfo, role: str = "main"):
        # 启动参数。auto 会读 --att_backend、mtp_step 和 enable_ep_moe。
        self.args = args
        # 这个角色已经固定的容量。
        self.build_info = build_info
        # "main"，或 "draft0" .. "draft35"。
        self.role = role
        self._registry: dict[type, Family] = get_platform_registry(platform_name=args.hardware_platform)
        if args.enable_ep_moe:
            logger.info("Expert parallelism with MoE enabled, excluding flashinfer from auto-selection")

    def select(self, att_config: Any, phase: str, microbatch_index: int) -> AttentionBackend:
        """这个配置、阶段和 microbatch 的一份新实例。

        manager 先按 AttConfig 把层归到一组，再对每个 (阶段, microbatch, 配置) 调用一次。
        同组的层共用 manager 记下来的那一份。这里不缓存，overlap 的 index 1 会再走一遍。
        """
        # 按配置的精确类型取家族名，读 --att_backend 的 FAMILY.PHASE。没有这项就是 auto。
        # Native 和 Replay 家族名相同，所以命令行键一样，例如都是 gdn.prefill。
        registered: Optional[Family] = self._registry.get(type(att_config))
        assert registered is not None, (
            f"No attention backend registered for {type(att_config).__name__} "
            f"on platform {self.args.hardware_platform!r}"
        )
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
            registered=registered,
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
        registered: Family,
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
            # 未定义机器检查的 triton 留作最后退路；自定义了机器检查且未通过的 triton（如 SM89+ NVFP4）不可退回。
            if (
                name == "triton"
                and type(backend).check_runtime_available.__func__ is AttentionBackend.check_runtime_available.__func__
            ):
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


def validate_backend_overrides(overrides: dict[str, str], *, platform_name: str = "cuda") -> None:
    """拒绝目标平台登记表里没有的 ``--att_backend`` 键，以及该 ``FAMILY.PHASE`` 不能选的实现名。

    由 ``StartArgs.__post_init__`` 在跨参数校验阶段调用；每个键均接受 ``auto``，其余名字按登记顺序。

    Args:
        overrides: 解析后的 ``{"FAMILY.PHASE": "BACKEND"}`` 覆写映射。
        platform_name: 目标硬件平台名（对应 ``--hardware_platform``）。

    Raises:
        ValueError: 存在未知 ``FAMILY.PHASE`` 键、平台未登记任何实现，或指定实现名不在候选列表中。
    """
    choices: dict[str, dict[str, None]] = {}
    registry: dict[type, Family] = get_platform_registry(platform_name=platform_name)
    for family in registry.values():
        for phase, implementations in family.backend_paths.items():
            names = choices.setdefault(f"{family.name}.{phase}", {"auto": None})
            names.update(dict.fromkeys(implementations))
    offered = {key: tuple(names) for key, names in sorted(choices.items())}
    for key, name in overrides.items():
        if key not in offered:
            if not offered:
                raise ValueError(
                    f"unknown attention backend key {key!r}; "
                    f"no attention backends are registered for platform {platform_name!r}"
                )
            raise ValueError(f"unknown attention backend key {key!r}; choose from {', '.join(offered)}")
        if name not in offered[key]:
            raise ValueError(f"invalid attention backend {name!r} for {key}; choose from {', '.join(offered[key])}")
