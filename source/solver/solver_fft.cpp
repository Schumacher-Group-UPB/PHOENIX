/**
 * @file solver_fft.cpp
 * @brief The optional k-space mask filter applied through the FFT scratch buffers.
 */

#include <string>
#include <vector>

#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/level_transfer.hpp"
#include "solver/solver.hpp"

void PHOENIX::Solver::applyFFTFilter( bool apply_mask ) {
    const size_t full = size_t( system.p.N_c ) * system.p.N_r;
    const LaunchShape shape = getLaunchParameters( system.p.N_c, system.p.N_r );

    std::vector<std::string> masked;
    if ( level_transfer_ && apply_mask )
        for ( const MatrixContainer::StateComponent& c : matrix.components() )
            if ( c.has_fft && c.fft_mask ) masked.push_back( c.name );
    if ( !masked.empty() ) level_transfer_->snapshotBase( masked );

    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( !c.has_fft ) continue;
        c.current->toFull( c.fft->devicePtr() );
        fft_->transform_2d( c.fft->devicePtr(), c.fft->devicePtr(), system.p.N_r, system.p.N_c, FFTDirection::forward );
    }

    if ( not apply_mask )
        return;

    auto mask = [&]( const char* name, void* data, void* mask_data ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::FftMask;
        KernelRuntime::MatrixBindings m;
        m.emplace( "data", DSL::SlangBuffer{ data, full } );
        m.emplace( "mask", DSL::SlangBuffer{ mask_data, full } );
        dispatcher().jit().launch( key, m, 0, shape, name, 0, 0 );
    };

    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( !c.has_fft || !c.fft_mask ) continue;
        const std::string label = "FFT Mask " + c.name;
        mask( label.c_str(), c.fft->devicePtr(), c.fft_mask->devicePtr() );
        fft_->transform_2d( c.fft->devicePtr(), c.current->fullMatrixPointer(), system.p.N_r, system.p.N_c, FFTDirection::inverse );
        c.current->toSubgrids();
    }

    if ( !masked.empty() ) level_transfer_->propagateBaseChange( masked );
}
