#ifdef SFML_RENDER

#include "source/gui/sfml/windows/tracked_cuts.hpp"

#include <algorithm>
#include "solver/solver.hpp"
#include "source/gui/sfml/core/gui_context.hpp"
#include "source/gui/sfml/core/matrix_registry.hpp"
#include "source/gui/sfml/core/solver_control.hpp"

namespace PHOENIX::Gui {

void TrackedCutSeries::sample( GuiContext& ctx ) {
    if ( cuts.empty() ) return;

    auto& sys = ctx.solver.system;
    const float t   = (float)sys.p.t;
    const int   N_c = (int)sys.p.N_c;
    const int   N_r = (int)sys.p.N_r;

    auto lock = ctx.solver_ctl.displayLock();

    for ( auto& tc : cuts ) {
        if ( !tc.enabled ) continue;
        if ( !ctx.matrices.validIndex( tc.matrix_idx ) ) continue;
        const auto& desc = ctx.matrices[tc.matrix_idx];
        if ( !desc.available ) continue;

        const int slice_len = ( tc.slice_axis == 0 ) ? N_r : N_c;
        if ( slice_len != tc.slice_len ) continue; // grid size changed – skip

        const Type::complex* cdata = ( tc.is_complex && desc.complex_mat )
            ? desc.complex_mat->getHostData().data() : nullptr;
        const Type::real* rdata = ( !tc.is_complex && desc.real_mat )
            ? desc.real_mat->getHostData().data() : nullptr;
        if ( !cdata && !rdata ) continue;

        std::vector<float> abs_f( slice_len ), re_f( slice_len ),
                           im_f( slice_len ),  arg_f( slice_len );

        for ( int i = 0; i < slice_len; i++ ) {
            // axis==0: fixed column (slice_index), vary row i  → data[i * N_c + slice_index]
            // axis==1: fixed row (slice_index),   vary col i  → data[slice_index * N_c + i]
            const int didx = ( tc.slice_axis == 0 )
                ? ( i * N_c + tc.slice_index )
                : ( tc.slice_index * N_c + i );
            if ( cdata ) {
                abs_f[i] = (float)CUDA::sqrt( CUDA::abs2( cdata[didx] ) );
                re_f[i]  = (float)CUDA::real( cdata[didx] );
                im_f[i]  = (float)CUDA::imag( cdata[didx] );
                arg_f[i] = (float)CUDA::arg( cdata[didx] );
            } else {
                abs_f[i] = re_f[i] = (float)rdata[didx];
                im_f[i]  = 0.f;
                arg_f[i] = 0.f;
            }
        }

        tc.times.push_back( t );
        tc.frames_abs.push_back( std::move( abs_f ) );
        tc.frames_re.push_back( std::move( re_f ) );
        tc.frames_im.push_back( std::move( im_f ) );
        tc.frames_arg.push_back( std::move( arg_f ) );

        const int max_h = std::max( 10, max_hist );
        while ( (int)tc.times.size() > max_h ) {
            tc.times.pop_front();
            tc.frames_abs.pop_front();
            tc.frames_re.pop_front();
            tc.frames_im.pop_front();
            tc.frames_arg.pop_front();
        }
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
