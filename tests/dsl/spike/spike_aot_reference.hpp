#pragma once

// Reference for the B234 subplan-12 NVRTC spike. Exposes a single launch of the
// scalar GPE reference so the spike can compare the JIT variants against a
// fixed reference on identical geometry/data. Since subplan 15 the reference is
// a standalone CUDA kernel (spike_aot_reference.cu) mirroring the retired
// production `gp_scalar` scalar branch (D-22) — test-local only, kept in its
// own nvcc TU because the old solver-header dependency chain is gone.

#include <cstdint>

namespace PHOENIX::DSL::Spike {

// Geometry + the 7 physics constants used identically by every spike variant.
struct AotConfig {
    int N_c = 256;            // interior subgrid columns
    int N_r = 256;            // interior subgrid rows
    int halo = 1;             // halo size (K1 stage -> ch = 0)
    float m_eff_scaled = 1.0f;
    float m2_over_dx2_p_dy2 = -0.5f;
    float one_over_dy2 = 1.0f;
    float one_over_dx2 = 1.0f;
    float one_over_h_bar_s = 1.0f;
    float g_c = 3e-6f;
    float gamma_c = 0.15f;
};

// Launch the scalar reference into `out`. `in`/`out` are device pointers to the
// padded subgrid buffer ((N_c+2*halo)*(N_r+2*halo) complex<float> elements).
// `stream` is a cudaStream_t (passed as void* to keep the header host-safe).
void launchAotReference( const AotConfig& cfg, const void* in, void* out, void* stream );

} // namespace PHOENIX::DSL::Spike
