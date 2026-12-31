#pragma once

namespace leanlab {
namespace ops {

// Compile-time geometry contract for fused register-state Gated DeltaNet (GDN)
// and Gated DeltaProduct (GDP) mixers.
//
// Qwen4 GDN: Q4_SSM_NK=16, Q4_SSM_HD=128, Q4_SSM_NV=32, CONV_K=4
//   -> GdnDeltaConfig<16, 128, 32, 128, 4>, one delta step per token.
// Dory 2 GDP: D2_GDP_HK=8, D2_GDP_DK=64, D2_GDP_HV=96, D2_GDP_DV=32, CONV_K=4
//   -> GdnDeltaConfig<8, 64, 96, 32, 4>, extended by D2_GDP_M=3 Householder
//      steps per token.
//
// The recurrence math is intentionally NOT unified: the two kernels are not
// bit-identical, so Dory 2 keeps its own inner loop while both models share
// this geometry contract.
//
// Exact mathematical differences (Phase 2 audit):
//  - Qwen4 GDN (k_gdn_conv_l2_batch + k_gdn_state_update_ro):
//      conv: w0*h0 + w1*h1 + w2*h2 + w3*x (left-to-right FP32), then SiLU;
//      Q/K L2-normalised per DK=128 head (eps=Q4_RMS_EPS), Q scaled by
//      1/sqrt(DK); decay = exp(softplus(ba[HV+h] + dt_bias[h]) * ssm_a[h])
//      (ssm_a already carries -exp(A_log)); single delta step
//      delta = sigmoid(beta) * (v - S^T k), S = S*decay + k*delta,
//      o = (S^T q), RMSNorm over DV * norm_w * sigmoid(z).
//  - Dory 2 GDP (k_gdp, kept separate):
//      M=3 sequential Householder/delta updates per token (separate k_m/v_m/
//      beta_m, shared decay and shared q); decay = exp(-exp(A_log[h]) *
//      softplus_guarded(a + dt_bias)), softplus guards ax > 20; Q/K L2 norm
//      over DK=64 groups (eps=D2_L2_EPS) and Q multiplied by 0.125=1/sqrt(64)
//      inside k_l2norm; conv accumulation starts from w3*x then h2/h1/h0,
//      so the FP32 association differs from Qwen4.
template <int HK_, int DK_, int HV_, int DV_, int CONV_K_>
struct GdnDeltaConfig {
    static constexpr int HK = HK_;
    static constexpr int DK = DK_;
    static constexpr int HV = HV_;
    static constexpr int DV = DV_;
    static constexpr int CONV_K = CONV_K_;
    static constexpr int kGroups = HV / HK;
    static constexpr int kConvHist = CONV_K - 1;
    static constexpr int kKeyDim = HK * DK;
    static constexpr int kValDim = HV * DV;
    static constexpr int kConvCh = 2 * kKeyDim + kValDim; // M=1 GDN conv layout
    static constexpr int kStateElems = HV * DK * DV;
    static_assert(HK > 0 && DK > 0 && HV > 0 && DV > 0 && CONV_K > 1,
                  "invalid GDN/GDP geometry");
    static_assert(HV % HK == 0, "HV must be a multiple of HK");
};

} // namespace ops
} // namespace leanlab
