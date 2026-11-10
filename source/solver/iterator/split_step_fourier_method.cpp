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
    const LaunchShape shape = getLaunchParameters( system.p.N_c, system.p.N_r );
    auto& jit = dispatcher().jit();
    const size_t full = size_t( system.p.N_c ) * system.p.N_r;

    auto linearKey = [&]() {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::LinearFourier;
        key.components = int( matrix.declaredStateComponents().size() );
        return key;
    };
    auto nonlinearKey = [&]() {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::Nonlinear;
        key.components = int( matrix.declaredStateComponents().size() );
        return key;
    };
    auto independentKey = [&]() {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::Independent;
        key.components = int( matrix.declaredStateComponents().size() );
        return key;
    };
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
    auto linearBindings = [&]() { return ssfmBindings( BufferRole::Current, BufferRole::Current ); };
    auto nonlinearBindings = [&]() { return ssfmBindings( BufferRole::Current, BufferRole::Buffer ); };
    auto independentBindings = [&]() { return ssfmBindings( BufferRole::Buffer, BufferRole::Current ); };

    auto transformSpectra = [&]( FFTDirection dir ) {
        for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
            if ( !c.has_fft ) continue;
            fft_->transform_2d( c.current->getDevicePtr( 0 ), c.fft->devicePtr(), system.p.N_c, system.p.N_r, dir );
        }
    };

    transformSpectra( FFTDirection::forward );
    jit.launch( linearKey(), linearBindings(), 0, shape, "linear_half_step", 0, 0 );
    transformSpectra( FFTDirection::inverse );

    jit.launch( nonlinearKey(), nonlinearBindings(), 0, shape, "nonlinear_full_step", 0, 0 );

    transformSpectra( FFTDirection::forward );
    jit.launch( linearKey(), linearBindings(), 0, shape, "linear_half_step", 0, 0 );
    transformSpectra( FFTDirection::inverse );

    jit.launch( independentKey(), independentBindings(), 0, shape, "independent", 0, 0 );
}

REGISTER_SOLVER( "SSFM", SSFM, false, "Split Step Fourier Method" );

}
