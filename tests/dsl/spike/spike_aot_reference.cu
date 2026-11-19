/**
 * @file spike_aot_reference.cu
 * @brief Fixed scalar GPE reference kernel for the NVRTC spike comparison.
 *
 * Test-local: the spike measures its JIT variants against this, and it is not part
 * of the solver's kernel path.
 */

#include "spike_aot_reference.hpp"

#include <cuda_runtime.h>
#include <thrust/complex.h>

#include <cstdint>

namespace PHOENIX::DSL::Spike {

namespace {

/**
 * @brief One scalar subgrid cell of the GPE reference step.
 * The K1 stage runs with @c ch = 0, so the thread-to-padded-index mapping is the
 * subgrid-index form with no current halo.
 * @param[in] N_c [unsigned] Interior subgrid columns.
 * @param[in] N_r [unsigned] Interior subgrid rows.
 * @param[in] halo [unsigned] Halo rings per side.
 * @param[in] in [const thrust::complex<float>* __restrict__] Padded input state.
 * @param[out] out [thrust::complex<float>* __restrict__] Padded output state.
 * @param[in] m_eff_scaled [float] Effective-mass scale factor.
 * @param[in] m2_over_dx2_p_dy2 [float] On-site Laplacian coefficient.
 * @param[in] one_over_dy2 [float] 1 / dy^2.
 * @param[in] one_over_dx2 [float] 1 / dx^2.
 * @param[in] one_over_h_bar_s [float] 1 / h_bar_s.
 * @param[in] g_c [float] Nonlinear coupling.
 * @param[in] gamma_c [float] Decay rate.
 */
__global__ void spike_ref_scalar( int, unsigned N_c, unsigned N_r, unsigned halo,
                                  const thrust::complex<float>* __restrict__ in,
                                  thrust::complex<float>* __restrict__ out,
                                  float m_eff_scaled, float m2_over_dx2_p_dy2, float one_over_dy2,
                                  float one_over_dx2, float one_over_h_bar_s, float g_c, float gamma_c ) {
    const unsigned ch = 0;
    const unsigned i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i0 >= ( N_c + 2 * ch ) * ( N_r + 2 * ch ) ) return;
    const unsigned r = i0 / ( N_c + 2 * ch );
    const unsigned c = i0 % ( N_c + 2 * ch );
    const unsigned row_offset = N_c + 2 * halo;
    const int i = int( row_offset ) * int( r + halo - ch ) + int( halo - ch ) + int( c );

    const thrust::complex<float> in_wf = in[i];
    const thrust::complex<float> in_wf_mi( in_wf.imag(), -in_wf.real() );
    const float in_psi_norm = in_wf.real() * in_wf.real() + in_wf.imag() * in_wf.imag();

    thrust::complex<float> wf_plus = m_eff_scaled * ( m2_over_dx2_p_dy2 * in_wf
        + ( in[i + int( row_offset )] + in[i - int( row_offset )] ) * one_over_dy2
        + ( in[i + 1] + in[i - 1] ) * one_over_dx2 );
    wf_plus = thrust::complex<float>( wf_plus.imag(), -wf_plus.real() ) * one_over_h_bar_s;
    wf_plus += one_over_h_bar_s * g_c * in_psi_norm * in_wf_mi;
    wf_plus -= 0.5f * gamma_c * in_wf;
    out[i] = wf_plus;
}

}

/**
 * @brief Launches the reference kernel over the interior cells of @p cfg.
 * @param[in] cfg [const AotConfig&] Geometry and physical constants.
 * @param[in] in [const void*] Device pointer to the padded input.
 * @param[out] out [void*] Device pointer to the padded output.
 * @param[in,out] stream [void*] CUDA stream to launch on.
 */
void launchAotReference( const AotConfig& cfg, const void* in, void* out, void* stream ) {
    const dim3 block( 256, 1, 1 );
    const dim3 grid( ( cfg.N_c * cfg.N_r + int( block.x ) - 1 ) / int( block.x ), 1, 1 );

    spike_ref_scalar<<<grid, block, 0, static_cast<cudaStream_t>( stream )>>>(
        0, unsigned( cfg.N_c ), unsigned( cfg.N_r ), unsigned( cfg.halo ),
        static_cast<const thrust::complex<float>*>( in ), static_cast<thrust::complex<float>*>( out ),
        cfg.m_eff_scaled, cfg.m2_over_dx2_p_dy2, cfg.one_over_dy2, cfg.one_over_dx2,
        cfg.one_over_h_bar_s, cfg.g_c, cfg.gamma_c );
}

}
