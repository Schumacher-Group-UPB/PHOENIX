#include <omp.h>
#include "core/types.hpp"
#include "backend/cuda/cuda_macro.cuh"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "solver/iterator/ssfm.cuh"
#include "solver/solver_factory.hpp"
#include "backend/dispatcher_steps.hpp"
// SSFM launches the full-grid DSL kernels itself, so it needs the dim3 ->
// LaunchShape convertor the neutral step verbs no longer use.
#include "backend/cuda/launch_shape_cuda.hpp"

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
 * stochastic independent step) are the DSL-generated full-grid kernels; the
 * FFT stays a library (cuFFT). Matrix bindings mirror the retired AOT io
 * layout per kernel.
 */
void SSFM::step( bool variable_time_step ) {
    auto [block_size, grid_size] = getLaunchParameters( system.p.N_c, system.p.N_r );
    MatrixContainer::Pointers dp = matrix.pointers( 0 );
    auto& jit = dispatcher().jit();
    const size_t full = size_t( system.p.N_c ) * system.p.N_r;
    const size_t n_potentials = dev_potential_oscillation.amp.count();
    const size_t n_pulses = dev_pulse_oscillation.amp.count();
    const size_t n_pumps = dev_pump_oscillation.amp.count();

    auto linearKey = [&]() {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::LinearFourier;
        key.tetm = system.use_twin_mode;
        return key;
    };
    auto nonlinearKey = [&]() {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::Nonlinear;
        key.tetm = system.use_twin_mode;
        key.reservoir = system.use_reservoir;
        return key;
    };
    auto independentKey = [&]() {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::Independent;
        key.tetm = system.use_twin_mode;
        key.reservoir = system.use_reservoir;
        return key;
    };
    auto linearBindings = [&]() {
        KernelRuntime::MatrixBindings m;
        m.emplace( "in_wf_plus", DSL::SlangBuffer{ dp.fft_plus, full, matrix.fft_plus.elemSize() } );
        m.emplace( "in_wf_minus", DSL::SlangBuffer{ dp.fft_minus, full, matrix.fft_minus.elemSize() } );
        m.emplace( "out_wf_plus", matrix.wavefunction_plus.binding( dp.wavefunction_plus, full ) );
        m.emplace( "out_wf_minus", matrix.wavefunction_minus.binding( dp.wavefunction_minus, full ) );
        return m;
    };
    auto nonlinearBindings = [&]() {
        KernelRuntime::MatrixBindings m;
        m.emplace( "in_wf_plus", DSL::SlangBuffer{ dp.fft_plus, full, matrix.fft_plus.elemSize() } );
        m.emplace( "in_wf_minus", DSL::SlangBuffer{ dp.fft_minus, full, matrix.fft_minus.elemSize() } );
        m.emplace( "in_rv_plus", matrix.reservoir_plus.binding( dp.reservoir_plus, full ) );
        m.emplace( "in_rv_minus", matrix.reservoir_minus.binding( dp.reservoir_minus, full ) );
        m.emplace( "out_wf_plus", matrix.wavefunction_plus.binding( dp.wavefunction_plus, full ) );
        m.emplace( "out_wf_minus", matrix.wavefunction_minus.binding( dp.wavefunction_minus, full ) );
        m.emplace( "out_rv_plus", matrix.buffer_reservoir_plus.binding( dp.buffer_reservoir_plus, full ) );
        m.emplace( "out_rv_minus", matrix.buffer_reservoir_minus.binding( dp.buffer_reservoir_minus, full ) );
        m.emplace( "potential_plus", matrix.potential_plus.binding( dp.potential_plus, n_potentials * full ) );
        m.emplace( "potential_minus", matrix.potential_minus.binding( dp.potential_minus, n_potentials * full ) );
        m.emplace( "potential_amp", DSL::SlangBuffer{ dev_potential_oscillation.amp.devicePtr(), n_potentials, dev_potential_oscillation.amp.elemSize() } );
        m.emplace( "pump_plus", matrix.pump_plus.binding( dp.pump_plus, n_pumps * full ) );
        m.emplace( "pump_minus", matrix.pump_minus.binding( dp.pump_minus, n_pumps * full ) );
        m.emplace( "pump_amp", DSL::SlangBuffer{ dev_pump_oscillation.amp.devicePtr(), n_pumps, dev_pump_oscillation.amp.elemSize() } );
        m.emplace( "random_number", DSL::SlangBuffer{ dp.random_number, full } );
        return m;
    };
    auto independentBindings = [&]() {
        KernelRuntime::MatrixBindings m;
        m.emplace( "in_wf_plus", DSL::SlangBuffer{ dp.fft_plus, full, matrix.fft_plus.elemSize() } );
        m.emplace( "in_wf_minus", DSL::SlangBuffer{ dp.fft_minus, full, matrix.fft_minus.elemSize() } );
        m.emplace( "in_rv_plus", matrix.buffer_reservoir_plus.binding( dp.buffer_reservoir_plus, full ) );
        m.emplace( "in_rv_minus", matrix.buffer_reservoir_minus.binding( dp.buffer_reservoir_minus, full ) );
        m.emplace( "out_wf_plus", matrix.wavefunction_plus.binding( dp.wavefunction_plus, full ) );
        m.emplace( "out_wf_minus", matrix.wavefunction_minus.binding( dp.wavefunction_minus, full ) );
        m.emplace( "out_rv_plus", matrix.reservoir_plus.binding( dp.reservoir_plus, full ) );
        m.emplace( "out_rv_minus", matrix.reservoir_minus.binding( dp.reservoir_minus, full ) );
        m.emplace( "pulse_plus", matrix.pulse_plus.binding( dp.pulse_plus, n_pulses * full ) );
        m.emplace( "pulse_minus", matrix.pulse_minus.binding( dp.pulse_minus, n_pulses * full ) );
        m.emplace( "pulse_amp", DSL::SlangBuffer{ dev_pulse_oscillation.amp.devicePtr(), n_pulses, dev_pulse_oscillation.amp.elemSize() } );
        m.emplace( "random_number", DSL::SlangBuffer{ dp.random_number, full } );
        return m;
    };

    // Linear Half Step
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    jit.launch( linearKey(), linearBindings(), 0, toShape( grid_size, block_size ), "linear_half_step", 0, 0 );
    // Transform back. WF now holds the half-stepped wavefunction.
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::inverse );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::inverse );

    // Nonlinear Full Step
    jit.launch( nonlinearKey(), nonlinearBindings(), 0, toShape( grid_size, block_size ), "nonlinear_full_step", 0, 0 );
    // WF now holds the nonlinearly evolved wavefunction.

    // Linear Half Step
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    jit.launch( linearKey(), linearBindings(), 0, toShape( grid_size, block_size ), "linear_half_step", 0, 0 );
    // Transform back. WF now holds the half-stepped wavefunction.
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::inverse );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::inverse );

    // Independent pulse / stochastic step (and reservoir swap)
    jit.launch( independentKey(), independentBindings(), 0, toShape( grid_size, block_size ), "independent", 0, 0 );
    // WF now holds the new result
}

REGISTER_SOLVER( "SSFM", SSFM, false, "Split Step Fourier Method" );

} // namespace PHOENIX
