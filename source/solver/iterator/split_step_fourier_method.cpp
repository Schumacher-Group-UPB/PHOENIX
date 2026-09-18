#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "solver/iterator/ssfm.cuh"
#include "solver/solver_factory.hpp"
#include "backend/dispatcher_steps.hpp"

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
    const LaunchShape shape = getLaunchParameters( system.p.N_c, system.p.N_r );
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
    // Accessor resolution (subplan 06): the SSFM kernels come from the system
    // document, so their bindings are `in_<component>` / `out_<component>` over
    // the declared state list. The reservoir input/output pair differs per
    // stage: nonlinear reads the current reservoir and writes the advanced
    // buffer; independent reads the advanced buffer and writes the current
    // reservoir (the swap). Wavefunctions always read the FFT spectrum and
    // write the spatial result.
    auto ssfmBindings = [&]( bool input_from_buffer_reservoir, bool output_to_buffer_reservoir ) {
        KernelRuntime::MatrixBindings m;
        for ( int ci : matrix.registry().stateComponents() ) {
            const std::string& n = matrix.registry().slot( (std::size_t)ci ).name;
            const bool minus = StateBindings::isMinus( n );
            if ( StateBindings::isReservoir( n ) ) {
                DeviceMatrix<Type::complex>& in_rv = input_from_buffer_reservoir
                    ? ( minus ? matrix.buffer_reservoir_minus : matrix.buffer_reservoir_plus )
                    : ( minus ? matrix.reservoir_minus : matrix.reservoir_plus );
                void* in_p = input_from_buffer_reservoir
                    ? ( minus ? dp.buffer_reservoir_minus : dp.buffer_reservoir_plus )
                    : ( minus ? dp.reservoir_minus : dp.reservoir_plus );
                m.emplace( StateBindings::in( n ), in_rv.binding( in_p, full ) );
                DeviceMatrix<Type::complex>& out_rv = output_to_buffer_reservoir
                    ? ( minus ? matrix.buffer_reservoir_minus : matrix.buffer_reservoir_plus )
                    : ( minus ? matrix.reservoir_minus : matrix.reservoir_plus );
                void* out_p = output_to_buffer_reservoir
                    ? ( minus ? dp.buffer_reservoir_minus : dp.buffer_reservoir_plus )
                    : ( minus ? dp.reservoir_minus : dp.reservoir_plus );
                m.emplace( StateBindings::out( n ), out_rv.binding( out_p, full ) );
            } else {
                m.emplace( StateBindings::in( n ),
                           DSL::SlangBuffer{ minus ? dp.fft_minus : dp.fft_plus, full,
                                             ( minus ? matrix.fft_minus : matrix.fft_plus ).elemSize() } );
                DeviceMatrix<Type::complex>& wf = minus ? matrix.wavefunction_minus : matrix.wavefunction_plus;
                m.emplace( StateBindings::out( n ), wf.binding( minus ? dp.wavefunction_minus : dp.wavefunction_plus, full ) );
            }
        }
        bindEnvelopeInputs( m, *this, matrix, dp, n_pumps, n_pulses, n_potentials, full, dp.random_number, full );
        return m;
    };
    auto linearBindings = [&]() { return ssfmBindings( false, false ); };
    auto nonlinearBindings = [&]() { return ssfmBindings( false, true ); };
    auto independentBindings = [&]() { return ssfmBindings( true, false ); };

    // Linear Half Step
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    jit.launch( linearKey(), linearBindings(), 0, shape, "linear_half_step", 0, 0 );
    // Transform back. WF now holds the half-stepped wavefunction.
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::inverse );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::inverse );

    // Nonlinear Full Step
    jit.launch( nonlinearKey(), nonlinearBindings(), 0, shape, "nonlinear_full_step", 0, 0 );
    // WF now holds the nonlinearly evolved wavefunction.

    // Linear Half Step
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::forward );
    jit.launch( linearKey(), linearBindings(), 0, shape, "linear_half_step", 0, 0 );
    // Transform back. WF now holds the half-stepped wavefunction.
    fft_->transform_2d( dp.wavefunction_plus, dp.fft_plus, system.p.N_c, system.p.N_r, FFTDirection::inverse );
    if ( system.use_twin_mode )
        fft_->transform_2d( dp.wavefunction_minus, dp.fft_minus, system.p.N_c, system.p.N_r, FFTDirection::inverse );

    // Independent pulse / stochastic step (and reservoir swap)
    jit.launch( independentKey(), independentBindings(), 0, shape, "independent", 0, 0 );
    // WF now holds the new result
}

REGISTER_SOLVER( "SSFM", SSFM, false, "Split Step Fourier Method" );

} // namespace PHOENIX
