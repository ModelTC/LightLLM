import os
import torch

from lightllm.common.basemodel.layer_weights.meta_weights import (
    ROWMMWeight,
    RMSNormWeight,
    ParameterWeight,
)
from lightllm.models.deepseek_v4.layer_weights.transformer_layer_weight import DeepseekV4TransformerLayerWeight
from ..engram import EngramEmbeddingWeight
from ..prefill_cp import get_effective_attn_tp, is_deepseek_v41_prefill_cp_enabled


def is_sm103_fused_attn_woa_enabled() -> bool:
    if os.getenv("LIGHTLLM_SM103_FUSED_ATTN_WOA", "0").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        return False
    try:
        import deep_gemm
        from flash_mla import fused_norm_rope_attn_rope_cast as _fnr

        return hasattr(_fnr, "decode") and hasattr(_fnr, "permute_q_b_proj") and hasattr(_fnr, "permute_wv_proj") and hasattr(deep_gemm, "fp8_einsum")
    except Exception:
        return False


def _pack_ue8m0_32x32_mn_major(scale_2d: torch.Tensor) -> torch.Tensor:
    s_u8 = scale_2d.view(torch.uint8).repeat_interleave(32, dim=0)
    n, k32 = s_u8.shape
    s_i32 = s_u8.contiguous().view(n, k32 // 4, 4)
    packed = (
        s_i32[..., 0].to(torch.int32)
        | (s_i32[..., 1].to(torch.int32) << 8)
        | (s_i32[..., 2].to(torch.int32) << 16)
        | (s_i32[..., 3].to(torch.int32) << 24)
    )
    return packed.transpose(0, 1).contiguous().transpose(0, 1)


class DeepseekV41TransformerLayerWeight(DeepseekV4TransformerLayerWeight):
    def _get_attn_tp_params(self):
        if "draft_layer_start_id" in self.network_config_:
            return self.tp_rank_, self.tp_world_size_
        return get_effective_attn_tp(tp_rank=self.tp_rank_, tp_world_size=self.tp_world_size_)

    def _parse_config(self):
        super()._parse_config()
        self.has_compressor = self.layer_num_ in self.network_config_["kv_source_layer_ids"]
        self.has_indexer = self.layer_num_ in self.network_config_["index_source_layer_ids"]
        self.has_engram = self.layer_num_ in self.network_config_["engram_layer_ids"]

    def _init_weight(self):
        super()._init_weight()
        _, attn_tp_world_size = self._get_attn_tp_params()
        wq_b_qm = getattr(self.wq_b_, "quant_method", None)
        self._sm103_fused_attn_woa_eligible = (
            is_sm103_fused_attn_woa_enabled()
            and attn_tp_world_size == 1
            and not self.o_proj_use_mm
            and self.n_heads == 64
            and self.head_dim == 512
            and self.rope_dim == 64
            and self.o_groups == 8
            and self.o_lora_rank == 1024
            and wq_b_qm is not None
            and getattr(wq_b_qm, "method_name", None) == "fp8w8a8-b32-deepgemm"
            and bool(getattr(wq_b_qm, "use_packed_ue8m0", False))
        )
        self._pending_sm103_wo_a = {}
        self._sm103_wo_a_fp8 = None
        self._sm103_wo_a_sf = None
        self._sm103_wqb_permuted = False

        if self.has_engram:
            cfg = self.network_config_
            prefix = f"{self.prefix}.engram"
            index = cfg["engram_layer_ids"].index(self.layer_num_)
            cp_enabled = is_deepseek_v41_prefill_cp_enabled(dp_world_size=self.tp_world_size_)
            self.engram_embed_ = EngramEmbeddingWeight(
                f"{prefix}.embed",
                cfg["engram_num_embeddings"][index],
                cfg["engram_head_dim"],
                tp_rank=0 if cp_enabled else None,
                tp_world_size=1 if cp_enabled else None,
                force_shared_shm=cp_enabled,
            )
            self.engram_wkv_ = ROWMMWeight(
                in_dim=(cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"] * cfg["engram_head_dim"],
                out_dims=[(self.hc_mult + 1) * self.hidden],
                weight_names=f"{prefix}.wkv.weight",
                data_type=self.data_type_,
                quant_method=self.get_quant_method("engram_wkv"),
                tp_rank=0,
                tp_world_size=1,
            )
            self.engram_q_ = ParameterWeight(f"{prefix}.q_weight", self.data_type_, (self.hc_mult, self.hidden))
            self.engram_k_ = ParameterWeight(f"{prefix}.k_weight", self.data_type_, (self.hc_mult, self.hidden))

    def load_hf_weights(self, weights):
        if getattr(self, "_sm103_fused_attn_woa_eligible", False) and self._sm103_wo_a_fp8 is None:
            woa = f"{self.prefix}.attn.wo_a.weight"
            woa_scale = f"{self.prefix}.attn.wo_a.scale"
            w_present = woa in weights
            s_present = woa_scale in weights
            if w_present or s_present:
                with self.lock:
                    if w_present and weights[woa].dtype == torch.float8_e4m3fn and tuple(weights[woa].shape) == (8192, 4096):
                        self._pending_sm103_wo_a[woa] = weights.pop(woa)
                    if s_present and weights[woa_scale].dtype in (torch.float8_e8m0fnu, torch.uint8) and tuple(weights[woa_scale].shape) == (256, 128):
                        self._pending_sm103_wo_a[woa_scale] = weights.pop(woa_scale)
                    if woa in self._pending_sm103_wo_a and woa_scale in self._pending_sm103_wo_a:
                        from flash_mla import fused_norm_rope_attn_rope_cast as fnr

                        dev = self.wo_a_.weight.device
                        with torch.cuda.device(dev):
                            w_fp8 = self._pending_sm103_wo_a.pop(woa).to(device=dev).view(8, 1024, 4096).contiguous()
                            s_e8m0 = self._pending_sm103_wo_a.pop(woa_scale).to(device=dev).view(8, 32, 128)
                            sf_packed = (
                                torch.stack([_pack_ue8m0_32x32_mn_major(s_e8m0[g]) for g in range(8)], dim=0)
                                .transpose(1, 2)
                                .contiguous()
                                .transpose(1, 2)
                            )
                            w_perm, sf_perm = fnr.permute_wv_proj((w_fp8, sf_packed), 8, 512)
                        self._sm103_wo_a_fp8 = w_perm
                        self._sm103_wo_a_sf = sf_perm
                        # Free the unused 64 MiB BF16 wo_a buffer while keeping verify_load() happy.
                        self.wo_a_.weight = torch.empty((0,), dtype=self.data_type_, device=dev)
                        self.wo_a_.weight.load_ok = True
        return super().load_hf_weights(weights)

    def verify_load(self):
        super().verify_load()
        if (
            getattr(self, "_sm103_fused_attn_woa_eligible", False)
            and self._sm103_wo_a_fp8 is not None
            and not self._sm103_wqb_permuted
        ):
            from flash_mla import fused_norm_rope_attn_rope_cast as fnr

            mm_param = self.wq_b_.mm_param
            with torch.cuda.device(mm_param.weight.device):
                w_p, sf_p = fnr.permute_q_b_proj((mm_param.weight, mm_param.weight_scale), self.n_heads, self.head_dim)
                mm_param.weight.copy_(w_p)
                mm_param.weight_scale.copy_(sf_p)
            if hasattr(mm_param, "_fi_cute_scale"):
                mm_param._fi_cute_scale = None
            self._sm103_wqb_permuted = True
            if self.layer_num_ == 0:
                from lightllm.utils.log_utils import init_logger

                init_logger(__name__).info(
                    "SM103 fused Q-RoPE+Attn+O-invRoPE+FP8-cast + fp8_einsum wo_a ACTIVE (prefix=%s)",
                    self.prefix,
                )

    def _init_compressor(self):
        prefix = f"{self.prefix}.attn.compressor"
        names = [f"{prefix}.wkv.weight"]
        if self.compress_ratio == 2:
            names.append(f"{prefix}.wgate.weight")
        self.compressor_wkv_gate_ = ROWMMWeight(
            in_dim=self.hidden,
            out_dims=[self.head_dim] * len(names),
            weight_names=names,
            data_type=self.data_type_,
            quant_method=None,
            tp_rank=0,
            tp_world_size=1,
        )
        self.compressor_norm_ = RMSNormWeight(self.head_dim, f"{prefix}.norm.weight", self.data_type_)

    def _init_indexer_k(self):
        p = f"{self.prefix}.attn.indexer"
        if self.has_compressor:
            self.idx_wk_ = ROWMMWeight(
                in_dim=self.head_dim,
                out_dims=[self.index_head_dim],
                weight_names=f"{p}.wk.weight",
                data_type=self.data_type_,
                quant_method=None,
                tp_rank=0,
                tp_world_size=1,
            )
            self.idx_k_norm_ = RMSNormWeight(self.index_head_dim, f"{p}.k_norm.weight", self.data_type_)
