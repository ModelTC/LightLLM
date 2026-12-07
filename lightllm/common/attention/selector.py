"""Choose the attention implementation for an AttConfig and phase.

Implementations are named as on the command line, --att_backend FAMILY.PHASE=NAME (for example
gqa.prefill=fa3 or gdn.prefill=flashqla): "triton", "fa3", "flashinfer" for GQA and MLA,
"flashmla" or "fa3" for sparse MLA, and "triton", "flashqla" or "flashkda" for linear attention. One
name can cover several backends of a family, such as the plain and quantized-KV Triton GQA backends;
the first whose constructor accepts the AttConfig is used. GDN and KDA choose the native or replay
class from AttConfig.use_ssm_replay.
"""

from dataclasses import dataclass, field
from importlib import import_module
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
from .backends.mla import MLADecodeAttConfig, MLAPrefillAttConfig
from .backends.sparse_mla import SparseMLAAttConfig, SWASparseMLAAttConfig
from .backends.gdn import GDNAttConfig
from .backends.kda import KDAAttConfig
from .backends.qsa.config import QSAAttConfig

logger = init_logger(__name__)

PHASES = ("prefill", "decode")

# Auto-selection order, best first.
DEFAULT_PRIORITY = {
    "prefill": ("fa3", "flashinfer", "triton"),
    "decode": ("flashinfer", "fa3", "triton"),
}


@dataclass(frozen=True)
class Family:
    """The implementations registered for one AttConfig type."""

    # The family's name in --att_backend keys ("gqa" in gqa.prefill=fa3); AttConfig types of one
    # algorithm, such as MLA's prefill and decode configs, share it.
    name: str
    # phase -> implementation name -> backend_paths ("module:Class"), tried in order.
    backend_paths: dict[str, dict[str, tuple[str, ...]]]
    # phase -> auto-selection order, best first.
    priority: dict[str, tuple[str, ...]] = field(default_factory=lambda: dict(DEFAULT_PRIORITY))
    # The value of the deprecated --llm_{prefill,decode}_att_backend flags that names its
    # implementation: 0 for full-attention families, 1 for linear-attention families.
    legacy_arg_index: int = 0
    # Each implementation lists (native class, replay class). Selection reads AttConfig.use_ssm_replay.
    by_replay_state: bool = False


_GQA = "lightllm.common.attention.backends.gqa"
_MLA = "lightllm.common.attention.backends.mla"
_SPARSE = "lightllm.common.attention.backends.sparse_mla"
_GDN = "lightllm.common.attention.backends.gdn"
_KDA = "lightllm.common.attention.backends.kda"
_QSA = "lightllm.common.attention.backends.qsa"


def _layouts(native: str, replay: Optional[str] = None) -> tuple[str, str]:
    """The native class and the replay class. One class serves both layouts when replay is omitted."""
    return (native, native if replay is None else replay)

# Keep the legacy mixed-provider selection and its validation behavior for auto.
# Explicit flashmla/fa3 selections below never switch between FlashMLA and FA3.
# Sparse MLA has one name: each phase runs FlashMLA where it supports the cache format and FA3
# elsewhere, and auto-selection validates FlashMLA's sparse kernels.
_SPARSE_PRIORITY = {"prefill": ("flashmla_sparse",), "decode": ("flashmla_sparse",)}

_REGISTRY: dict[type, Family] = {
    GQAAttConfig: Family(
        "gqa",
        {
            "prefill": {
                "triton": (
                    f"{_GQA}.triton:TritonGQAPrefillBackend",
                    f"{_GQA}.triton_quant:TritonQuantGQAPrefillBackend",
                ),
                "fa3": (f"{_GQA}.fa3:FA3GQAPrefillBackend",),
                "flashinfer": (f"{_GQA}.flashinfer:FlashInferGQAPrefillBackend",),
            },
            "decode": {
                "triton": (
                    f"{_GQA}.triton:TritonGQADecodeBackend",
                    f"{_GQA}.triton_quant:TritonQuantGQADecodeBackend",
                ),
                "fa3": (f"{_GQA}.fa3:FA3GQADecodeBackend",),
                "flashinfer": (f"{_GQA}.flashinfer:FlashInferGQADecodeBackend",),
            },
        },
    ),
    MLAPrefillAttConfig: Family(
        "mla",
        {
            "prefill": {
                "triton": (f"{_MLA}.triton:TritonMLAPrefillBackend",),
                "fa3": (f"{_MLA}.fa3:FA3MLAPrefillBackend",),
                "flashinfer": (f"{_MLA}.flashinfer:FlashInferMLAPrefillBackend",),
            }
        },
    ),
    MLADecodeAttConfig: Family(
        "mla",
        {
            "decode": {
                "triton": (f"{_MLA}.triton:TritonMLADecodeBackend",),
                "fa3": (f"{_MLA}.fa3:FA3MLADecodeBackend",),
                "flashinfer": (f"{_MLA}.flashinfer:FlashInferMLADecodeBackend",),
            }
        },
    ),
    SparseMLAAttConfig: Family(
        "sparse_mla",
        {
            "prefill": {
                "flashmla": (f"{_SPARSE}.flashmla:FlashMLASparsePrefillBackend",),
                "fa3": (f"{_SPARSE}.fa3:FA3SparseMLAPrefillBackend",),
                "flashmla_sparse": (
                    f"{_SPARSE}.flashmla:FlashMLASparsePrefillBackend",
                    f"{_SPARSE}.fa3:FA3SparseMLAPrefillBackend",
                ),
            },
            "decode": {
                "flashmla": (f"{_SPARSE}.flashmla:FP8SparseMLADecodeBackend",),
                "fa3": (f"{_SPARSE}.fa3:FA3SparseMLADecodeBackend",),
                "flashmla_sparse": (
                    f"{_SPARSE}.fa3:FA3SparseMLADecodeBackend",
                    f"{_SPARSE}.flashmla:FP8SparseMLADecodeBackend",
                ),
            },
        },
        priority=_SPARSE_PRIORITY,
    ),
    SWASparseMLAAttConfig: Family(
        "sparse_mla",
        {
            "prefill": {
                name: (f"{_SPARSE}.flashmla_swa:FlashMLASWAPrefillBackend",) for name in ("flashmla", "flashmla_sparse")
            },
            "decode": {
                name: (f"{_SPARSE}.flashmla_swa:FlashMLASWADecodeBackend",) for name in ("flashmla", "flashmla_sparse")
            },
        },
        priority=_SPARSE_PRIORITY,
    ),
    # Linear attention: native or replay state, chosen by the AttConfig's use_ssm_replay.
    GDNAttConfig: Family(
        "gdn",
        {
            "prefill": {
                "flashqla": _layouts(f"{_GDN}.native.flashqla:FlashQLAGDNPrefillBackend"),
                "triton": _layouts(f"{_GDN}.native.triton:TritonGDNPrefillBackend"),
            },
            "decode": {
                "triton": _layouts(
                    f"{_GDN}.native.triton:TritonGDNDecodeBackend",
                    f"{_GDN}.replay.triton:ReplayGDNDecodeBackend",
                )
            },
        },
        priority={"prefill": ("flashqla", "triton"), "decode": ("triton",)},
        legacy_arg_index=1,
        by_replay_state=True,
    ),
    # flashkda owns its prefill. Once selected, every step runs FlashKDA. triton prefill never loads it.
    KDAAttConfig: Family(
        "kda",
        {
            "prefill": {
                "triton": _layouts(
                    f"{_KDA}.native.triton:KDAPrefillBackend",
                    f"{_KDA}.replay.triton:ReplayKDAPrefillBackend",
                ),
                "flashkda": _layouts(f"{_KDA}.native.flashkda:FlashKDAPrefillBackend"),
            },
            "decode": {
                "triton": _layouts(
                    f"{_KDA}.native.triton:TritonKDADecodeBackend",
                    f"{_KDA}.replay.triton:ReplayKDADecodeBackend",
                )
            },
        },
        priority={"prefill": ("flashkda", "triton"), "decode": ("triton",)},
        legacy_arg_index=1,
        by_replay_state=True,
    ),
    QSAAttConfig: Family(
        "qsa",
        {
            "prefill": {"fa3": (f"{_QSA}.fa3:QSAPrefillBackend",)},
            "decode": {"fa3": (f"{_QSA}.fa3:QSADecodeBackend",)},
        },
        priority={"prefill": ("fa3",), "decode": ("fa3",)},
    ),
}


class BackendSelector:
    """Select and reuse backend instances while registering one model role."""

    def __init__(self, args, build_info: AttentionBuildInfo, *, role: str = "main"):
        # Startup args, including --att_backend and the flags that change auto-selection.
        self.args = args
        # Capacities already fixed for this model role.
        self.build_info = build_info
        # "main", or "draft0" .. "draft35".
        self.role = role
        # (phase, att_config, backend_name) → the class chosen after one machine check.
        self._classes: dict[tuple, type] = {}
        # (phase, att_config, backend_name, microbatch_index) → that microbatch's instance.
        self._instances: dict[tuple, AttentionBackend] = {}
        if args.enable_ep_moe:
            logger.info("Expert parallelism with MoE enabled, excluding flashinfer from auto-selection")

    def select(self, att_config: Any, phase: str, *, microbatch_index: int) -> AttentionBackend:
        """The instance for this AttConfig, phase and microbatch. The machine check runs once per class."""
        backend_name = requested_backend_name(self.args, phase, att_config)
        instance_key = (phase, att_config, backend_name, microbatch_index)
        cached = self._instances.get(instance_key)
        if cached is not None:
            return cached
        class_key = (phase, att_config, backend_name)
        backend_cls = self._classes.get(class_key)
        if backend_cls is None:
            instance = select(
                att_config,
                phase,
                backend_name,
                build_info=self.build_info,
                role=self.role,
                microbatch_index=microbatch_index,
                priority=auto_priority(att_config, phase, self.args.mtp_step),
                excluded=("flashinfer",) if self.args.enable_ep_moe else (),
            )
            self._classes[class_key] = type(instance)
            self._instances[instance_key] = instance
            return instance
        instance = backend_cls(
            role=self.role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=self.build_info,
        )
        self._instances[instance_key] = instance
        return instance


def requested_attention_backends(args) -> set[str]:
    """Backend names the command line can select.

    An --att_backend entry for a phase replaces that phase's deprecated flag.
    """
    att_backend = getattr(args, "att_backend", None) or {}
    overridden_phases = {key.split(".", 1)[1] for key in att_backend if "." in key}
    names = set(att_backend.values())
    if "prefill" not in overridden_phases:
        names.update(getattr(args, "llm_prefill_att_backend", None) or ())
    if "decode" not in overridden_phases:
        names.update(getattr(args, "llm_decode_att_backend", None) or ())
    return names


def _named_family(name: str) -> Family:
    for family in _REGISTRY.values():
        if family.name == name:
            return family
    raise ValueError(f"no attention family is named {name!r}")


def _family(att_config: Any) -> Family:
    family = _REGISTRY.get(type(att_config))
    if family is None:
        raise NotImplementedError(f"no attention implementations are registered for {type(att_config).__name__}")
    return family


def requested_backend_name(args, phase: str, family: Any) -> str:
    """The implementation the command line requests for a family in phase.

    family is a family name ("gqa", "kda", ...) or an AttConfig of the family. --att_backend
    FAMILY.PHASE=NAME takes precedence; otherwise the deprecated --llm_{prefill,decode}_att_backend
    flags give full-attention families their first value and linear-attention families their second.
    """
    family = _named_family(family) if isinstance(family, str) else _family(family)
    override = (getattr(args, "att_backend", None) or {}).get(f"{family.name}.{phase}")
    if override is not None:
        return override
    values = (args.llm_prefill_att_backend if phase == "prefill" else args.llm_decode_att_backend) or ()
    return values[family.legacy_arg_index] if family.legacy_arg_index < len(values) else "auto"


def backend_choices() -> dict[str, tuple[str, ...]]:
    """The names --att_backend accepts for each FAMILY.PHASE key, "auto" first."""
    choices: dict[str, dict[str, None]] = {}
    for family in _REGISTRY.values():
        for phase, implementations in family.backend_paths.items():
            names = choices.setdefault(f"{family.name}.{phase}", {"auto": None})
            names.update(dict.fromkeys(implementations))
    return {key: tuple(names) for key, names in sorted(choices.items())}


def validate_backend_overrides(overrides: dict[str, str]) -> None:
    """Reject --att_backend entries whose key or implementation name the registry does not know."""
    choices = backend_choices()
    for key, name in overrides.items():
        if key not in choices:
            raise ValueError(f"unknown attention backend key {key!r}; choose from {', '.join(choices)}")
        if name not in choices[key]:
            raise ValueError(f"invalid attention backend {name!r} for {key}; choose from {', '.join(choices[key])}")


def auto_priority(att_config: Any, phase: str, mtp_step: int = 0) -> tuple[str, ...]:
    """The order in which "auto" tries the implementations of att_config's family in this phase.

    With MTP, decode tries FA3 first, which makes better use of Tensor Cores.
    """
    priority = _family(att_config).priority[phase]
    if phase == "decode" and mtp_step > 0 and "fa3" in priority:
        priority = ("fa3",) + tuple(name for name in priority if name != "fa3")
    return priority


def _gather_construction_failures(reason: Optional[str]) -> list[str]:
    """Agree on each candidate before any rank enters the validation broadcast."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return [reason] if reason else []
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, reason)
    if all(report == reports[0] for report in reports):
        return [reports[0]] if reports[0] else []
    return [f"rank {rank}: {report}" for rank, report in enumerate(reports) if report]


def _candidate_paths(family: Family, att_config: Any, paths: Sequence[str]) -> tuple[str, ...]:
    """The classes to try. A replay-state family lists (native, replay) and the AttConfig picks one."""
    if not paths or not family.by_replay_state:
        return tuple(paths)
    native, replay = paths
    return (replay if att_config.use_ssm_replay else native,)


def _construct(
    paths: Sequence[str],
    att_config: Any,
    phase: str,
    build_info: AttentionBuildInfo,
    *,
    role: str,
    microbatch_index: int,
    sync_across_ranks: bool = False,
) -> tuple[Optional[AttentionBackend], list[str]]:
    """Return the first backend in paths ("module:Class") whose constructor accepts att_config, and why
    the others did not. A backend registered for a phase it does not run in raises TypeError.
    """
    reasons = []
    for path in paths:
        reason = backend = None
        label = path
        try:
            module_name, class_name = path.split(":")
            backend_cls = getattr(import_module(module_name), class_name)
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
            backend = backend_cls(
                role=role,
                microbatch_index=microbatch_index,
                att_config=att_config,
                build_info=build_info,
            )
        except (NotImplementedError, ImportError, OSError) as error:
            reason = f"{label}: {error}"
        failures = _gather_construction_failures(reason) if sync_across_ranks else ([reason] if reason else [])
        if not failures:
            return backend, reasons
        reasons.extend(failures)
    return None, reasons


def _runtime_available(backend: AttentionBackend, att_config: Any, build_info: AttentionBuildInfo) -> bool:
    """Whether this constructed backend can run here. Triton has no machine check."""
    if type(backend).check_runtime_available.__func__ is AttentionBackend.check_runtime_available.__func__:
        return True
    return runtime_is_available(
        backend_cls=type(backend),
        role=backend.role,
        att_config=att_config,
        build_info=build_info,
        label=type(backend).__name__,
    )


def select(
    att_config: Any,
    phase: str,
    backend_name: str,
    *,
    build_info: AttentionBuildInfo,
    role: str = "main",
    microbatch_index: int,
    priority: Optional[Sequence[str]] = None,
    excluded: Sequence[str] = (),
) -> AttentionBackend:
    """Construct the backend for att_config in phase ("prefill" or "decode").

    backend_name is an implementation name or "auto". A named implementation that does not accept
    the AttConfig, or whose check_runtime_available fails, raises ValueError. "auto" takes the first
    name in priority (default auto_priority(att_config, phase)) outside excluded whose constructor
    accepts the AttConfig and whose check_runtime_available passes; if none does, it falls back to
    Triton. Triton keeps the empty base check and does not start a child process.
    """
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    family = _family(att_config)
    backend_paths = family.backend_paths.get(phase)
    if backend_paths is None:
        raise ValueError(f"{type(att_config).__name__} has no {phase} attention implementations")
    if backend_name != "auto":
        if backend_name not in backend_paths:
            raise ValueError(
                f"{phase} attention {backend_name!r} is not available for {att_config}; "
                f"choose from {tuple(backend_paths)}"
            )
        backend, reasons = _construct(
            _candidate_paths(family, att_config, backend_paths[backend_name]),
            att_config,
            phase,
            build_info,
            role=role,
            microbatch_index=microbatch_index,
        )
        if backend is None:
            raise ValueError(f"{phase} attention {backend_name!r} does not support {att_config}: {'; '.join(reasons)}")
        if not _runtime_available(backend=backend, att_config=att_config, build_info=build_info):
            raise ValueError(f"{phase} attention {backend_name!r} is not available on this machine for {att_config}")
        return backend

    priority = auto_priority(att_config, phase) if priority is None else tuple(priority)
    candidates = [name for name in priority if name in backend_paths and name not in excluded]
    reasons = []
    fallback = None
    for name in dict.fromkeys([*candidates, "triton"]):
        backend, failures = _construct(
            _candidate_paths(family, att_config, backend_paths.get(name, ())),
            att_config,
            phase,
            build_info,
            role=role,
            microbatch_index=microbatch_index,
            sync_across_ranks=True,
        )
        reasons.extend(failures)
        if backend is None:
            continue
        if name == "triton":
            fallback = backend
        if name not in candidates:
            continue
        if _runtime_available(backend=backend, att_config=att_config, build_info=build_info):
            logger.info(f"Auto-selected {name} for {phase} attention")
            return backend
        reasons.append(f"{name}: runtime check failed")
    if fallback is None:
        raise ValueError(f"no {phase} attention implementation supports {att_config}: {'; '.join(reasons)}")
    logger.warning(
        f"No {phase} attention implementation passed its runtime check for {att_config}; falling back to triton"
    )
    return fallback
