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

    auto linearKey = [&]() {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::LinearFourier;
        key.tetm = system.use_twin_mode;
        key.components = int( matrix.declaredStateComponents().size() );
        return key;
    };
    auto nonlinearKey = [&]() {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::Nonlinear;
        key.tetm = system.use_twin_mode;
        key.reservoir = system.use_reservoir;
        key.components = int( matrix.declaredStateComponents().size() );
        return key;
    };
    auto independentKey = [&]() {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::Independent;
        key.tetm = system.use_twin_mode;
        key.reservoir = system.use_reservoir;
        key.components = int( matrix.declaredStateComponents().size() );
        return key;
    };
    // Accessor resolution (subplan 11): the SSFM kernels come from the system
    // document, so their bindings are `in_<component>` / `out_<component>` over
    // the declared state list. A component carrying an FFT scratch reads the
    // spectrum and writes its spatial result; every other component (a
    // reservoir) reads/writes its current<->buffer pair per stage. The input and
    // output roles differ per stage: nonlinear reads the current reservoir and
    // writes the advanced buffer; independent reads the advanced buffer and
    // writes the current reservoir (the swap).
    auto ssfmBindings = [&]( BufferRole in_role, BufferRole out_role ) {
        KernelRuntime::MatrixBindings m;
        for ( const std::string& n : matrix.declaredStateComponents() ) {
            const MatrixContainer::StateComponent* c = matrix.component( n );
            if ( c && c->has_fft ) {
                m.emplace( StateBindings::in( n ),
                           DSL::SlangBuffer{ c->fft->devicePtr(), full, c->fft->elemSize() } );
                DeviceMatrix<Type::complex>& wf = *c->current;
                m.emplace( StateBindings::out( n ), wf.binding( wf.getDevicePtr( 0 ), full ) );
            } else if ( c ) {
                DeviceMatrix<Type::complex>& in_rv = c->matrixFor( in_role );
                DeviceMatrix<Type::complex>& out_rv = c->matrixFor( out_role );
                m.emplace( StateBindings::in( n ), in_rv.binding( in_rv.getDevicePtr( 0 ), full ) );
                m.emplace( StateBindings::out( n ), out_rv.binding( out_rv.getDevicePtr( 0 ), full ) );
            } else {
                // Gated-off component: the kernel declares the accessor but the
                // guard's #if removes every use, so a null placeholder is safe.
                m.emplace( StateBindings::in( n ), DSL::SlangBuffer{ nullptr, full } );
                m.emplace( StateBindings::out( n ), DSL::SlangBuffer{ nullptr, full } );
            }
        }
        bindEnvelopeInputs( m, *this, matrix, dp, full, dp.random_number, full );
        return m;
    };
    auto linearBindings = [&]() { return ssfmBindings( BufferRole::Current, BufferRole::Current ); };
    auto nonlinearBindings = [&]() { return ssfmBindings( BufferRole::Current, BufferRole::Buffer ); };
    auto independentBindings = [&]() { return ssfmBindings( BufferRole::Buffer, BufferRole::Current ); };

    // Transform every declared FFT-capable component between its spatial state
    // and its spectrum buffer.
    auto transformSpectra = [&]( FFTDirection dir ) {
        for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
            if ( !c.has_fft ) continue;
            fft_->transform_2d( c.current->getDevicePtr( 0 ), c.fft->devicePtr(), system.p.N_c, system.p.N_r, dir );
        }
    };

    // Linear Half Step
    transformSpectra( FFTDirection::forward );
    jit.launch( linearKey(), linearBindings(), 0, shape, "linear_half_step", 0, 0 );
    // Transform back. WF now holds the half-stepped wavefunction.
    transformSpectra( FFTDirection::inverse );

    // Nonlinear Full Step
    jit.launch( nonlinearKey(), nonlinearBindings(), 0, shape, "nonlinear_full_step", 0, 0 );
    // WF now holds the nonlinearly evolved wavefunction.

    // Linear Half Step
    transformSpectra( FFTDirection::forward );
    jit.launch( linearKey(), linearBindings(), 0, shape, "linear_half_step", 0, 0 );
    // Transform back. WF now holds the half-stepped wavefunction.
    transformSpectra( FFTDirection::inverse );

    // Independent pulse / stochastic step (and reservoir swap)
    jit.launch( independentKey(), independentBindings(), 0, shape, "independent", 0, 0 );
    // WF now holds the new result
}

REGISTER_SOLVER( "SSFM", SSFM, false, "Split Step Fourier Method" );

} // namespace PHOENIX
