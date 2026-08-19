// spike_aot_reference.cu — self-contained scalar reference for the B234
// subplan-12 NVRTC spike (see spike_aot_reference.hpp).
//
// NOTE (subplan 15): this used to launch the production AOT `gp_scalar` kernel
// (include/kernel/kernel_gp_compute.cuh). That kernel is retired (D-22: JIT
// replaces AOT), so the reference is now a standalone CUDA kernel mirroring the
// retired scalar branch op-for-op — the DSL variants are still validated
// against a fixed reference on identical geometry/data. Test-local only; it is
// NOT part of the solver's kernel path.

#include "spike_aot_reference.hpp"

#include <cuda_runtime.h>
#include <thrust/complex.h>

#include <cstdint>

namespace PHOENIX::DSL::Spike {

namespace {

// Mirror of the retired gp_scalar scalar branch (non-reservoir, no features).
// K1 stage (ch = 0): the thread->padded-index mapping is GENERATE_SUBGRID_INDEX
// with current_halo = 0.
__global__ void spike_ref_scalar( int /*i*/, unsigned N_c, unsigned N_r, unsigned halo,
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

} // namespace

void launchAotReference( const AotConfig& cfg, const void* in, void* out, void* stream ) {
    const dim3 block( 256, 1, 1 );
    const dim3 grid( ( cfg.N_c * cfg.N_r + int( block.x ) - 1 ) / int( block.x ), 1, 1 );

    spike_ref_scalar<<<grid, block, 0, static_cast<cudaStream_t>( stream )>>>(
        0, unsigned( cfg.N_c ), unsigned( cfg.N_r ), unsigned( cfg.halo ),
        static_cast<const thrust::complex<float>*>( in ), static_cast<thrust::complex<float>*>( out ),
        cfg.m_eff_scaled, cfg.m2_over_dx2_p_dy2, cfg.one_over_dy2, cfg.one_over_dx2,
        cfg.one_over_h_bar_s, cfg.g_c, cfg.gamma_c );
}

} // namespace PHOENIX::DSL::Spike
