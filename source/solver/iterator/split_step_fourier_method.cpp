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
    const SpectralGrid grid = spectralGrid( system.p.boundary_x, system.p.boundary_y, system.p.N_c, system.p.N_r );
    const bool reflected = grid.extended();
    const size_t spectral_count = size_t( grid.cols ) * grid.rows;
    const LaunchShape spectral_shape = reflected ? getLaunchParameters( grid.cols, grid.rows ) : shape;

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
    auto linear_bindings = ssfmBindings( BufferRole::Current, BufferRole::Current );
    if ( reflected ) {
        for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
            if ( !c.has_fft ) continue;
            const size_t elem = c.spectral[0]->elemSize();
            linear_bindings.insert_or_assign( StateBindings::in( c.name ), DSL::SlangBuffer{ c.spectral[1]->devicePtr(), spectral_count, elem } );
            linear_bindings.insert_or_assign( StateBindings::out( c.name ), DSL::SlangBuffer{ c.spectral[0]->devicePtr(), spectral_count, elem } );
        }
    }
    const auto nonlinear_bindings = ssfmBindings( BufferRole::Current, BufferRole::Buffer );
    const auto independent_bindings = ssfmBindings( BufferRole::Buffer, BufferRole::Current );

    const auto launchShape1d = []( size_t count ) {
        return defaultLaunchShape( Type::uint32( 256 ), Type::uint32( count ) );
    };

    auto toSpectrum = [&]() {
        for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
            if ( !c.has_fft ) continue;
            if ( !reflected ) {
                dsp.transformFFT( *fft_, c.current->getDevicePtr( 0 ), c.fft->devicePtr(), system.p.N_r, system.p.N_c, FFTDirection::forward );
                continue;
            }
            KernelRuntime::Key extend_key;
            extend_key.family = KernelRuntime::Family::SpectralExtend;
            extend_key.n = int( spectral_count );
            KernelRuntime::MatrixBindings m;
            m.emplace( "in", c.current->binding( c.current->getDevicePtr( 0 ), full ) );
            m.emplace( "out", DSL::SlangBuffer{ c.spectral[0]->devicePtr(), spectral_count, c.spectral[0]->elemSize() } );
            dsp.launchInPlan( extend_key, m, 0, launchShape1d( spectral_count ), "spectral_extend" );
            dsp.transformFFT( *fft_, c.spectral[0]->devicePtr(), c.spectral[1]->devicePtr(), grid.rows, grid.cols, FFTDirection::forward );
        }
    };
    auto fromSpectrum = [&]() {
        for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
            if ( !c.has_fft ) continue;
            if ( !reflected ) {
                dsp.transformFFT( *fft_, c.current->getDevicePtr( 0 ), c.fft->devicePtr(), system.p.N_r, system.p.N_c, FFTDirection::inverse );
                continue;
            }
            dsp.transformFFT( *fft_, c.spectral[0]->devicePtr(), c.spectral[1]->devicePtr(), grid.rows, grid.cols, FFTDirection::inverse );
            KernelRuntime::Key restrict_key;
            restrict_key.family = KernelRuntime::Family::Gather;
            restrict_key.n = int( full );
            restrict_key.gather_x0 = int( spectralOffset( grid.x ) );
            restrict_key.gather_y0 = int( spectralOffset( grid.y ) );
            restrict_key.gather_out_w = int( grid.n_c );
            restrict_key.gather_full_w = int( grid.cols );
            KernelRuntime::MatrixBindings m;
            m.emplace( "data", DSL::SlangBuffer{ c.spectral[1]->devicePtr(), spectral_count, c.spectral[1]->elemSize() } );
            m.emplace( "out", DSL::SlangBuffer{ c.fft->devicePtr(), full, c.fft->elemSize() } );
            dsp.launchInPlan( restrict_key, m, 0, launchShape1d( full ), "spectral_restrict" );
        }
    };

    toSpectrum();
    dsp.launchInPlan( linear_key, linear_bindings, 0, spectral_shape, "linear_half_step" );
    fromSpectrum();

    dsp.launchInPlan( nonlinear_key, nonlinear_bindings, 0, shape, "nonlinear_full_step" );

    toSpectrum();
    dsp.launchInPlan( linear_key, linear_bindings, 0, spectral_shape, "linear_half_step" );
    fromSpectrum();

    dsp.launchInPlan( independent_key, independent_bindings, 0, shape, "independent" );
}

REGISTER_SOLVER( "SSFM", SSFM, false, "Split Step Fourier Method" );

}
