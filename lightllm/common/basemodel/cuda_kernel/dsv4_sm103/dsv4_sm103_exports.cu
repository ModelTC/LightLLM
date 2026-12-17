#include <sgl_kernel/ffi.h>
#include "csrc/deepseek_v4/mhc_post_combine_norm_sm103.cuh"
#include "csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh"
#include "csrc/deepseek_v4/wo_a_fused.cuh"
#include "csrc/deepseek_v4/mega_moe_pre_dispatch.cuh"
#include "csrc/deepseek_v4/paged_mqa_metadata.cuh"

TVM_FFI_DLL_EXPORT_TYPED_FUNC(mhc_post_combine_norm_sm103, sglang::MhcPostCombineNormSm103::run_decode);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(wo_a_fused_g8_m16, (sglang::wo_a_fused_run<16, 8>));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(wo_a_fused_g8_m32, (sglang::wo_a_fused_run<32, 8>));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(wo_a_fused_g4_m16, (sglang::wo_a_fused_run<16, 4>));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(wo_a_fused_g4_m32, (sglang::wo_a_fused_run<32, 4>));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(wo_a_fused_g2_m16, (sglang::wo_a_fused_run<16, 2>));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(wo_a_fused_g2_m32, (sglang::wo_a_fused_run<32, 2>));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mega_moe_pre_dispatch_32, (sglang::MegaMoEPreDispatchKernel<32, true, false, true, false>::run));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mega_moe_pre_dispatch_32_shared, (sglang::MegaMoEPreDispatchKernel<32, true, true, true, false>::run));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mhc_post_combine_norm_prefill, (sglang::MhcPostCombineNormPrefill<128>::run));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(paged_mqa_metadata, sglang::IndexerMetadataKernel::run);
