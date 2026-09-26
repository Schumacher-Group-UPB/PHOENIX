#include <string>

#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/solver.hpp"

// Forward-FFTs every declared state component that carries an FFT filter (a
// `fft filter_by <mask>` slot bound to it), saves the result in the component's
// fft scratch buffer, applies the cached k-space mask and transforms back. The
// forward transform happens unconditionally because the fft buffers are also
// the GUI's k-space display; only the mask/inverse half is conditional.

void PHOENIX::Solver::applyFFTFilter( bool apply_mask ) {
    const size_t full = size_t( system.p.N_c ) * system.p.N_r;
    const LaunchShape shape = getLaunchParameters( system.p.N_c, system.p.N_r );

    // Forward transform every FFT-capable component (also the visualization).
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( !c.has_fft ) continue;
        c.current->toFull( c.fft->devicePtr() );
        fft_->transform_2d( c.fft->devicePtr(), c.fft->devicePtr(), system.p.N_c, system.p.N_r, FFTDirection::forward );
    }

    if ( not apply_mask )
        return;

    // Apply the FFT Mask Filter (JIT path: the DSL fft_mask kernel).
    auto mask = [&]( const char* name, void* data, void* mask_data ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::FftMask;
        KernelRuntime::MatrixBindings m;
        m.emplace( "data", DSL::SlangBuffer{ data, full } );
        m.emplace( "mask", DSL::SlangBuffer{ mask_data, full } );
        dispatcher().jit().launch( key, m, 0, shape, name, 0, 0 );
    };

    // Mask and transform back, one component at a time. A component with no
    // mask (plain `& fft`, or a named mask whose envelope is empty) is left
    // UNCHANGED in real space — the forward transform above is display-only, so
    // no inverse runs for it. Only a masked component is filtered in place.
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( !c.has_fft || !c.fft_mask ) continue;
        const std::string label = "FFT Mask " + c.name;
        mask( label.c_str(), c.fft->devicePtr(), c.fft_mask->devicePtr() );
        fft_->transform_2d( c.fft->devicePtr(), c.current->fullMatrixPointer(), system.p.N_c, system.p.N_r, FFTDirection::inverse );
        c.current->toSubgrids();
    }
}
