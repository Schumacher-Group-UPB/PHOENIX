#include <omp.h>
#include "cuda/typedef.cuh"
#include "kernel/kernel_compute.cuh"
#include "kernel/kernel_summation.cuh"
#include "kernel/kernel_halo.cuh"
#include "system/system_parameters.hpp"
#include "cuda/cuda_matrix.cuh"
#include "solver/iterator/ssfm.cuh"
#include "solver/solver_factory.hpp"
#include "cuda/dispatch.cuh"

namespace PHOENIX {

SSFM::SSFM( SystemParameters& system ) : Solver( system ) {
    k_max_ = 0;
    halo_size_ = 0;
    is_adaptive_ = false;
    name_ = "SSFM";
    description_ = "Split Step Fourier Method";
    butcher_tableau_ = "Not a Runge-Kutta method";
}

/**
 * Split Step Fourier Method
 */
void SSFM::step( bool variable_time_step ) {
    auto kernel_arguments = generateKernelArguments();
    auto [block_size, grid_size] = getLaunchParameters( system.p.N_c, system.p.N_r );
    // Liner Half Step
    // Calculate the FFT of Psi
    fft_->transform_2d( kernel_arguments.dev_ptrs.wavefunction_plus, kernel_arguments.dev_ptrs.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    if ( system.use_twin_mode )
        fft_->transform_2d( kernel_arguments.dev_ptrs.wavefunction_minus, kernel_arguments.dev_ptrs.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    if ( system.use_twin_mode ) {
        CALL_FULL_KERNEL( Kernel::Compute::gp_scalar_linear_fourier<true>, "linear_half_step", grid_size, block_size, 0, kernel_arguments, { kernel_arguments.dev_ptrs.fft_plus, kernel_arguments.dev_ptrs.fft_minus, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.wavefunction_plus, kernel_arguments.dev_ptrs.wavefunction_minus, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.discard } );
    } else {
        CALL_FULL_KERNEL( Kernel::Compute::gp_scalar_linear_fourier<false>, "linear_half_step", grid_size, block_size, 0, kernel_arguments, { kernel_arguments.dev_ptrs.fft_plus, kernel_arguments.dev_ptrs.fft_minus, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.wavefunction_plus, kernel_arguments.dev_ptrs.wavefunction_minus, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.discard } );
    }
    // Transform back. WF now holds the half-stepped wavefunction.
    fft_->transform_2d( kernel_arguments.dev_ptrs.wavefunction_plus, kernel_arguments.dev_ptrs.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::inverse );
    if ( system.use_twin_mode )
        fft_->transform_2d( kernel_arguments.dev_ptrs.wavefunction_minus, kernel_arguments.dev_ptrs.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::inverse );

    // Nonlinear Full Step
    PHOENIX::Dispatch::dispatch(
        [&]( auto tetm_t, auto res_t ) {
            constexpr bool use_tetm = decltype( tetm_t )::value;
            constexpr bool use_res  = decltype( res_t )::value;
            CALL_FULL_KERNEL( ( Kernel::Compute::gp_scalar_nonlinear<use_tetm, use_res> ), "nonlinear_full_step", grid_size, block_size, 0, kernel_arguments, { kernel_arguments.dev_ptrs.fft_plus, kernel_arguments.dev_ptrs.fft_minus, kernel_arguments.dev_ptrs.reservoir_plus, kernel_arguments.dev_ptrs.reservoir_minus, kernel_arguments.dev_ptrs.wavefunction_plus, kernel_arguments.dev_ptrs.wavefunction_minus, kernel_arguments.dev_ptrs.buffer_reservoir_plus, kernel_arguments.dev_ptrs.buffer_reservoir_minus } );
        },
        system.use_twin_mode, system.use_reservoir );
    // WF now holds the nonlinearly evolved wavefunction.

    // Liner Half Step
    // Calculate the FFT of Psi
    fft_->transform_2d( kernel_arguments.dev_ptrs.wavefunction_plus, kernel_arguments.dev_ptrs.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    if ( system.use_twin_mode )
        fft_->transform_2d( kernel_arguments.dev_ptrs.wavefunction_minus, kernel_arguments.dev_ptrs.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    if ( system.use_twin_mode ) {
        CALL_FULL_KERNEL( Kernel::Compute::gp_scalar_linear_fourier<true>, "linear_half_step", grid_size, block_size, 0, kernel_arguments, { kernel_arguments.dev_ptrs.fft_plus, kernel_arguments.dev_ptrs.fft_minus, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.wavefunction_plus, kernel_arguments.dev_ptrs.wavefunction_minus, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.discard } );
    } else {
        CALL_FULL_KERNEL( Kernel::Compute::gp_scalar_linear_fourier<false>, "linear_half_step", grid_size, block_size, 0, kernel_arguments, { kernel_arguments.dev_ptrs.fft_plus, kernel_arguments.dev_ptrs.fft_minus, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.wavefunction_plus, kernel_arguments.dev_ptrs.wavefunction_minus, kernel_arguments.dev_ptrs.discard, kernel_arguments.dev_ptrs.discard } );
    }
    // Transform back. WF now holds the half-stepped wavefunction.
    fft_->transform_2d( kernel_arguments.dev_ptrs.wavefunction_plus, kernel_arguments.dev_ptrs.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::inverse );
    if ( system.use_twin_mode )
        fft_->transform_2d( kernel_arguments.dev_ptrs.wavefunction_minus, kernel_arguments.dev_ptrs.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::inverse );

    PHOENIX::Dispatch::dispatch(
        [&]( auto tetm_t, auto res_t ) {
            constexpr bool use_tetm = decltype( tetm_t )::value;
            constexpr bool use_res  = decltype( res_t )::value;
            CALL_FULL_KERNEL( ( Kernel::Compute::gp_scalar_independent<use_tetm, use_res> ), "independent", grid_size, block_size, 0, kernel_arguments, { kernel_arguments.dev_ptrs.fft_plus, kernel_arguments.dev_ptrs.fft_minus, kernel_arguments.dev_ptrs.buffer_reservoir_plus, kernel_arguments.dev_ptrs.buffer_reservoir_minus, kernel_arguments.dev_ptrs.wavefunction_plus, kernel_arguments.dev_ptrs.wavefunction_minus, kernel_arguments.dev_ptrs.reservoir_plus, kernel_arguments.dev_ptrs.reservoir_minus } );
        },
        system.use_twin_mode, system.use_reservoir );
    // WF now holds the new result
}

REGISTER_SOLVER( "SSFM", SSFM, false, "Split Step Fourier Method" );

} // namespace PHOENIX