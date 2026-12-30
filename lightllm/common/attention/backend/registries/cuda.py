"""NVIDIA CUDA 平台静态 Attention Backend 登记表。"""

from __future__ import annotations

from ..backends.cx_swa import CxSWAAttConfig, NVFP4CxSWAAttConfig
from ..backends.cx_swa.flashmla_decode import FlashMLACxSWADecodeBackend
from ..backends.cx_swa.flashmla_prefill import FlashMLACxSWAPrefillBackend
from ..backends.cx_swa.nvfp4_fa3_decode import NVFP4CxSWADecodeBackend
from ..backends.cx_swa.nvfp4_fa3_prefill import NVFP4CxSWAPrefillBackend
from ..backends.gdn import NativeGDNAttConfig, ReplayGDNAttConfig
from ..backends.gdn.native.flashqla_prefill import FlashQLAGDNPrefillBackend
from ..backends.gdn.native.triton_decode import TritonGDNDecodeBackend
from ..backends.gdn.native.triton_prefill import TritonGDNPrefillBackend
from ..backends.gdn.replay.flashqla_prefill import ReplayFlashQLAGDNPrefillBackend
from ..backends.gdn.replay.triton_decode import ReplayGDNDecodeBackend
from ..backends.gdn.replay.triton_prefill import ReplayGDNPrefillBackend
from ..backends.gqa.gqa_fp8kv import FP8KVAttConfig
from ..backends.gqa.gqa_fp8kv.fa3_decode import FP8FA3GQADecodeBackend
from ..backends.gqa.gqa_fp8kv.fa3_prefill import FP8FA3GQAPrefillBackend
from ..backends.gqa.gqa_fp8kv.flashinfer_decode import FP8FlashInferGQADecodeBackend
from ..backends.gqa.gqa_fp8kv.flashinfer_prefill import FP8FlashInferGQAPrefillBackend
from ..backends.gqa.gqa_intxkv import IntXKVAttConfig
from ..backends.gqa.gqa_intxkv.triton_decode import TritonQuantGQADecodeBackend
from ..backends.gqa.gqa_intxkv.triton_prefill import TritonQuantGQAPrefillBackend
from ..backends.gqa.gqa_noquant import GQAAttConfig
from ..backends.gqa.gqa_noquant.fa3_decode import FA3GQADecodeBackend
from ..backends.gqa.gqa_noquant.fa3_prefill import FA3GQAPrefillBackend
from ..backends.gqa.gqa_noquant.flashinfer_decode import FlashInferGQADecodeBackend
from ..backends.gqa.gqa_noquant.flashinfer_prefill import FlashInferGQAPrefillBackend
from ..backends.gqa.gqa_noquant.triton_decode import TritonGQADecodeBackend
from ..backends.gqa.gqa_noquant.triton_prefill import TritonGQAPrefillBackend
from ..backends.gqa.gqa_nvfp4 import NVFP4AttConfig
from ..backends.gqa.gqa_nvfp4.fa3_prefill import NVFP4FA3PrefillBackend
from ..backends.gqa.gqa_nvfp4.flashinfer_decode import NVFP4FlashInferDecodeBackend
from ..backends.gqa.gqa_nvfp4.flashinfer_prefill import NVFP4FlashInferPrefillBackend
from ..backends.gqa.gqa_nvfp4.triton_decode import NVFP4TritonDecodeBackend
from ..backends.gqa.gqa_nvfp4.triton_prefill import NVFP4TritonPrefillBackend
from ..backends.kda import NativeKDAAttConfig, ReplayKDAAttConfig
from ..backends.kda.native.flashkda_prefill import FlashKDAPrefillBackend
from ..backends.kda.native.triton_decode import TritonKDADecodeBackend
from ..backends.kda.native.triton_prefill import KDAPrefillBackend
from ..backends.kda.replay.flashkda_prefill import ReplayFlashKDAPrefillBackend
from ..backends.kda.replay.triton_decode import ReplayKDADecodeBackend
from ..backends.kda.replay.triton_prefill import ReplayKDAPrefillBackend
from ..backends.mla import MLADecodeAttConfig, MLAPrefillAttConfig, NVFP4MLAAttConfig
from ..backends.mla.fa3_decode import FA3MLADecodeBackend
from ..backends.mla.fa3_prefill import FA3MLAPrefillBackend
from ..backends.mla.flashinfer_decode import FlashInferMLADecodeBackend
from ..backends.mla.flashinfer_prefill import FlashInferMLAPrefillBackend
from ..backends.mla.nvfp4_triton_decode import NVFP4MLADecodeBackend
from ..backends.mla.nvfp4_triton_prefill import NVFP4MLAPrefillBackend
from ..backends.mla.triton_decode import TritonMLADecodeBackend
from ..backends.mla.triton_prefill import TritonMLAPrefillBackend
from ..backends.qsa.qsa_fp8_per_head import FP8PerHeadQSAAttConfig
from ..backends.qsa.qsa_fp8_per_head.fa3_decode import FP8PerHeadFA3QSADecodeBackend
from ..backends.qsa.qsa_fp8_per_head.fa3_prefill import FP8PerHeadFA3QSAPrefillBackend
from ..backends.qsa.qsa_fp8_per_tensor import FP8PerTensorQSAAttConfig
from ..backends.qsa.qsa_fp8_per_tensor.fa3_decode import FP8PerTensorFA3QSADecodeBackend
from ..backends.qsa.qsa_fp8_per_tensor.fa3_prefill import FP8PerTensorFA3QSAPrefillBackend
from ..backends.qsa.qsa_noquant import QSAAttConfig
from ..backends.qsa.qsa_noquant.fa3_decode import FA3QSADecodeBackend
from ..backends.qsa.qsa_noquant.fa3_prefill import FA3QSAPrefillBackend
from ..backends.sparse_mla.nope import NopeSparseMLAAttConfig
from ..backends.sparse_mla.nope.fa3_decode import NopeFA3SparseMLADecodeBackend
from ..backends.sparse_mla.nope.fa3_prefill import NopeFA3SparseMLAPrefillBackend
from ..backends.sparse_mla.nope.flashmla_decode import NopeFP8SparseMLADecodeBackend
from ..backends.sparse_mla.nope.flashmla_prefill import NopeFlashMLASparsePrefillBackend
from ..backends.sparse_mla.rope import RopeSparseMLAAttConfig
from ..backends.sparse_mla.rope.fa3_decode import RopeFA3SparseMLADecodeBackend
from ..backends.sparse_mla.rope.flashmla_decode import RopeFP8SparseMLADecodeBackend
from ..backends.sparse_mla.rope.flashmla_prefill import RopeFlashMLASparsePrefillBackend
from . import Family

REGISTRY: dict[type, Family] = {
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
    NVFP4MLAAttConfig: Family(
        "mla",
        {
            "prefill": {"triton": (NVFP4MLAPrefillBackend,)},
            "decode": {"triton": (NVFP4MLADecodeBackend,)},
        },
        prefill_auto_priority=("triton",),
        decode_auto_priority=("triton",),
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

__all__ = ["REGISTRY"]
