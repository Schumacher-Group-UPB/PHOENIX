/**
 * @file spike_aot_reference.hpp
 * @brief Fixed scalar GPE reference that the NVRTC spike measures against.
 *
 * Built as part of the PHOENIX_dsl_nvrtc_spike executable; it is not part of the
 * solver's kernel path.
 */

#pragma once

#include <cstdint>

namespace PHOENIX::DSL::Spike {

/**
 * @brief Geometry and the 7 physics constants used identically by every spike variant.
 */
struct AotConfig {
    int N_c = 256;            ///< interior subgrid columns
    int N_r = 256;            ///< interior subgrid rows
    int halo = 1;             ///< halo rings per side; the K1 stage runs with ch = 0
    float m_eff_scaled = 1.0f;       ///< effective-mass scale factor
    float m2_over_dx2_p_dy2 = -0.5f; ///< on-site Laplacian coefficient
    float one_over_dy2 = 1.0f;       ///< 1 / dy^2
    float one_over_dx2 = 1.0f;       ///< 1 / dx^2
    float one_over_h_bar_s = 1.0f;   ///< 1 / h_bar_s
    float g_c = 3e-6f;               ///< nonlinear coupling
    float gamma_c = 0.15f;           ///< decay rate
};

/**
 * @brief Launch the scalar GPE reference into @p out.
 *
 * @param cfg     geometry and physics constants shared by every variant.
 * @param in      device pointer to the padded subgrid buffer
 *                ((N_c+2*halo)*(N_r+2*halo) complex<float> elements).
 * @param out     device pointer to the output buffer of the same size.
 * @param stream  cudaStream_t passed as void* to keep the header host-safe.
 */
void launchAotReference( const AotConfig& cfg, const void* in, void* out, void* stream );

}
