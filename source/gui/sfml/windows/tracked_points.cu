#ifdef SFML_RENDER

#include "source/gui/sfml/windows/tracked_points.hpp"

#include <algorithm>
#include "solver/solver.hpp"
#include "source/gui/sfml/core/gui_context.hpp"
#include "source/gui/sfml/core/matrix_registry.hpp"
#include "source/gui/sfml/core/solver_control.hpp"

namespace PHOENIX::Gui {

void TrackedPointSeries::add( TrackedPoint tp ) {
    float r, g, b;
    ImGui::ColorConvertHSVtoRGB(
        (float)( points.size() % 8 ) / 8.0f, 0.85f, 1.0f, r, g, b );
    tp.color = ImVec4( r, g, b, 1.f );
    points.push_back( std::move( tp ) );
}

void TrackedPointSeries::sample( GuiContext& ctx ) {
    if ( points.empty() ) return;

    auto lock = ctx.solver_ctl.displayLock();

    const float t = (float)ctx.solver.system.p.t;
    const int   W = (int)ctx.solver.system.p.N_c;
    const int   H = (int)ctx.solver.system.p.N_r;

    for ( auto& tp : points ) {
        if ( !tp.enabled ) continue;
        if ( !tp.times.empty() && tp.times.back() == t ) continue;
        if ( !ctx.matrices.validIndex( tp.matrix_idx ) ) continue;
        const auto& desc = ctx.matrices[tp.matrix_idx];
        if ( !desc.available ) continue;
        if ( tp.col < 0 || tp.col >= W || tp.row < 0 || tp.row >= H ) continue;
        const int idx = tp.row * W + tp.col;

        float v_abs = 0.f, v_re = 0.f, v_im = 0.f, v_arg = 0.f;
        if ( desc.complex_mat ) {
            const auto& hd = desc.complex_mat->getHostData();
            if ( idx < (int)hd.size() ) {
                const auto& cv = hd[idx];
                v_abs = (float)CUDA::sqrt( CUDA::abs2( cv ) );
                v_re  = (float)CUDA::real( cv );
                v_im  = (float)CUDA::imag( cv );
                v_arg = (float)CUDA::arg( cv );
            } else { continue; }
        } else if ( desc.real_mat ) {
            const auto& hd = desc.real_mat->getHostData();
            if ( idx < (int)hd.size() ) {
                v_abs = v_re = (float)hd[idx];
            } else { continue; }
        } else { continue; }

        tp.times.push_back( t );
        tp.values_abs.push_back( v_abs );
        tp.values_re.push_back( v_re );
        tp.values_im.push_back( v_im );
        tp.values_arg.push_back( v_arg );

        const int tp_max = std::max( 10, max_hist );
        while ( (int)tp.times.size() > tp_max ) {
            tp.times.pop_front();
            tp.values_abs.pop_front();
            tp.values_re.pop_front();
            tp.values_im.pop_front();
            tp.values_arg.pop_front();
        }
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
