/**
 * @file split_step_fourier_method.cpp
 * @brief The Split-Step Fourier Method stepper and its three physics kernel launches.
 */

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

void SSFM::step( bool variable_time_step ) {
    dispatcher().solverSequence( [this] { recordStep(); } );
}

void SSFM::recordStep() {
    Dispatcher& dsp = dispatcher();
    const LaunchShape shape = getLaunchParameters( system.p.N_c, system.p.N_r );
    const size_t full = size_t( system.p.N_c ) * system.p.N_r;

    auto keyFor = [&]( KernelRuntime::Family family ) {
        KernelRuntime::Key key;
        key.family = family;
        key.components = int( matrix.declaredStateComponents().size() );
        return key;
    };
    const KernelRuntime::Key linear_key = keyFor( KernelRuntime::Family::LinearFourier );
    const KernelRuntime::Key nonlinear_key = keyFor( KernelRuntime::Family::Nonlinear );
    const KernelRuntime::Key independent_key = keyFor( KernelRuntime::Family::Independent );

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
                m.emplace( StateBindings::in( n ), DSL::SlangBuffer{ nullptr, full } );
                m.emplace( StateBindings::out( n ), DSL::SlangBuffer{ nullptr, full } );
            }
        }
        bindEnvelopeInputs( m, *this, matrix, 0, full );
        return m;
    };
    const auto linear_bindings = ssfmBindings( BufferRole::Current, BufferRole::Current );
    const auto nonlinear_bindings = ssfmBindings( BufferRole::Current, BufferRole::Buffer );
    const auto independent_bindings = ssfmBindings( BufferRole::Buffer, BufferRole::Current );

    auto transformSpectra = [&]( FFTDirection dir ) {
        for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
            if ( !c.has_fft ) continue;
            dsp.transformFFT( *fft_, c.current->getDevicePtr( 0 ), c.fft->devicePtr(), system.p.N_c, system.p.N_r, dir );
        }
    };

    transformSpectra( FFTDirection::forward );
    dsp.launchInPlan( linear_key, linear_bindings, 0, shape, "linear_half_step" );
    transformSpectra( FFTDirection::inverse );

    dsp.launchInPlan( nonlinear_key, nonlinear_bindings, 0, shape, "nonlinear_full_step" );

    transformSpectra( FFTDirection::forward );
    dsp.launchInPlan( linear_key, linear_bindings, 0, shape, "linear_half_step" );
    transformSpectra( FFTDirection::inverse );

    dsp.launchInPlan( independent_key, independent_bindings, 0, shape, "independent" );
}

REGISTER_SOLVER( "SSFM", SSFM, false, "Split Step Fourier Method" );

}
