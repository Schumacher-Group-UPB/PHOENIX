#include <omp.h>
#include "cuda/typedef.cuh"
#include "cuda/cuda_macro.cuh"
#include "kernel/kernel_halo.cuh"
#include "system/system_parameters.hpp"
#include "cuda/cuda_matrix.cuh"
#include "solver/iterator/ssfm.cuh"
#include "solver/solver_factory.hpp"
#include "backend/cuda/dispatcher_cuda.hpp"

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
 *
 * The three physics kernels (linear half-step, nonlinear full-step, pulse/
 * stochastic independent step) are the DSL-generated full-grid kernels
 * (subplan 15); the FFT stays a library (cuFFT, D-32). Matrix bindings mirror
 * the retired AOT io layout per kernel.
 */
void SSFM::step( bool variable_time_step ) {
    auto [block_size, grid_size] = getLaunchParameters( system.p.N_c, system.p.N_r );
    MatrixContainer::Pointers dp = matrix.pointers( 0 );
    auto& jit = dispatcher().jit();
    const size_t full = size_t( system.p.N_c ) * system.p.N_r;
    const size_t n_potentials = dev_potential_oscillation.amp.size();
    const size_t n_pulses = dev_pulse_oscillation.amp.size();
    const size_t n_pumps = dev_pump_oscillation.amp.size();

    auto linearKey = [&]() {
        JitRuntime::Key key;
        key.family = JitRuntime::Family::LinearFourier;
        key.tetm = system.use_twin_mode;
        return key;
    };
    auto nonlinearKey = [&]() {
        JitRuntime::Key key;
        key.family = JitRuntime::Family::Nonlinear;
        key.tetm = system.use_twin_mode;
        key.reservoir = system.use_reservoir;
        return key;
    };
    auto independentKey = [&]() {
        JitRuntime::Key key;
        key.family = JitRuntime::Family::Independent;
        key.tetm = system.use_twin_mode;
        key.reservoir = system.use_reservoir;
        return key;
    };
    auto linearBindings = [&]() {
        JitRuntime::MatrixBindings m;
        m.emplace( "in_wf_plus", DSL::SlangBuffer{ dp.fft_plus, full } );
        m.emplace( "in_wf_minus", DSL::SlangBuffer{ dp.fft_minus, full } );
        m.emplace( "out_wf_plus", DSL::SlangBuffer{ dp.wavefunction_plus, full } );
        m.emplace( "out_wf_minus", DSL::SlangBuffer{ dp.wavefunction_minus, full } );
        return m;
    };
    auto nonlinearBindings = [&]() {
        JitRuntime::MatrixBindings m;
        m.emplace( "in_wf_plus", DSL::SlangBuffer{ dp.fft_plus, full } );
        m.emplace( "in_wf_minus", DSL::SlangBuffer{ dp.fft_minus, full } );
        m.emplace( "in_rv_plus", DSL::SlangBuffer{ dp.reservoir_plus, full } );
        m.emplace( "in_rv_minus", DSL::SlangBuffer{ dp.reservoir_minus, full } );
        m.emplace( "out_wf_plus", DSL::SlangBuffer{ dp.wavefunction_plus, full } );
        m.emplace( "out_wf_minus", DSL::SlangBuffer{ dp.wavefunction_minus, full } );
        m.emplace( "out_rv_plus", DSL::SlangBuffer{ dp.buffer_reservoir_plus, full } );
        m.emplace( "out_rv_minus", DSL::SlangBuffer{ dp.buffer_reservoir_minus, full } );
        m.emplace( "potential_plus", DSL::SlangBuffer{ dp.potential_plus, n_potentials * full } );
        m.emplace( "potential_minus", DSL::SlangBuffer{ dp.potential_minus, n_potentials * full } );
        m.emplace( "potential_amp", DSL::SlangBuffer{ GET_RAW_PTR( dev_potential_oscillation.amp ), n_potentials } );
        m.emplace( "pump_plus", DSL::SlangBuffer{ dp.pump_plus, n_pumps * full } );
        m.emplace( "pump_minus", DSL::SlangBuffer{ dp.pump_minus, n_pumps * full } );
        m.emplace( "pump_amp", DSL::SlangBuffer{ GET_RAW_PTR( dev_pump_oscillation.amp ), n_pumps } );
        m.emplace( "random_number", DSL::SlangBuffer{ dp.random_number, full } );
        return m;
    };
    auto independentBindings = [&]() {
        JitRuntime::MatrixBindings m;
        m.emplace( "in_wf_plus", DSL::SlangBuffer{ dp.fft_plus, full } );
        m.emplace( "in_wf_minus", DSL::SlangBuffer{ dp.fft_minus, full } );
        m.emplace( "in_rv_plus", DSL::SlangBuffer{ dp.buffer_reservoir_plus, full } );
        m.emplace( "in_rv_minus", DSL::SlangBuffer{ dp.buffer_reservoir_minus, full } );
        m.emplace( "out_wf_plus", DSL::SlangBuffer{ dp.wavefunction_plus, full } );
        m.emplace( "out_wf_minus", DSL::SlangBuffer{ dp.wavefunction_minus, full } );
        m.emplace( "out_rv_plus", DSL::SlangBuffer{ dp.reservoir_plus, full } );
        m.emplace( "out_rv_minus", DSL::SlangBuffer{ dp.reservoir_minus, full } );
        m.emplace( "pulse_plus", DSL::SlangBuffer{ dp.pulse_plus, n_pulses * full } );
        m.emplace( "pulse_minus", DSL::SlangBuffer{ dp.pulse_minus, n_pulses * full } );
        m.emplace( "pulse_amp", DSL::SlangBuffer{ GET_RAW_PTR( dev_pulse_oscillation.amp ), n_pulses } );
        m.emplace( "random_number", DSL::SlangBuffer{ dp.random_number, full } );
        return m;
    };

    // Linear Half Step
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    jit.launch( linearKey(), linearBindings(), 0, grid_size, block_size, "linear_half_step", 0, 0 );
    // Transform back. WF now holds the half-stepped wavefunction.
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::inverse );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::inverse );

    // Nonlinear Full Step
    jit.launch( nonlinearKey(), nonlinearBindings(), 0, grid_size, block_size, "nonlinear_full_step", 0, 0 );
    // WF now holds the nonlinearly evolved wavefunction.

    // Linear Half Step
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    jit.launch( linearKey(), linearBindings(), 0, grid_size, block_size, "linear_half_step", 0, 0 );
    // Transform back. WF now holds the half-stepped wavefunction.
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::inverse );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::inverse );

    // Independent pulse / stochastic step (and reservoir swap)
    jit.launch( independentKey(), independentBindings(), 0, grid_size, block_size, "independent", 0, 0 );
    // WF now holds the new result
}

REGISTER_SOLVER( "SSFM", SSFM, false, "Split Step Fourier Method" );

} // namespace PHOENIX
