#ifdef SFML_RENDER

#include "gui/windows/tracked_points.hpp"

#include <algorithm>
#include "solver/solver.hpp"
#include "analysis/series.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/widgets/gui_widgets.hpp"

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

    const float t = (float)ctx.system().p.t;
    const int   W = (int)ctx.system().p.N_c;
    const int   H = (int)ctx.system().p.N_r;

    for ( auto& tp : points ) {
        if ( !tp.enabled ) continue;
        if ( !tp.times.empty() && tp.times.back() == t ) continue;
        if ( !ctx.matrices.validIndex( tp.matrix_idx ) ) continue;
        const auto& desc = ctx.matrices[tp.matrix_idx];
        if ( !desc.available ) continue;
        if ( tp.col < 0 || tp.col >= W || tp.row < 0 || tp.row >= H ) continue;
        const int idx = tp.row * W + tp.col;

        PHOENIX::Analysis::ScalarComponents c;
        if ( desc.complex_mat ) {
            const auto& hd = desc.complex_mat->getDisplayData();
            if ( idx >= (int)hd.size() ) continue;
            c = PHOENIX::Analysis::decomposeComplex( hd[idx] );
        } else if ( desc.real_mat ) {
            const auto& hd = desc.real_mat->getDisplayData();
            if ( idx >= (int)hd.size() ) continue;
            c = PHOENIX::Analysis::decomposeReal( (float)hd[idx] );
        } else { continue; }

        tp.times.push_back( t );
        tp.values_abs.push_back( c.abs );
        tp.values_re.push_back( c.re );
        tp.values_im.push_back( c.im );
        tp.values_arg.push_back( c.arg );

        const int tp_max = std::max( 10, max_hist );
        trimFront( tp.times,       tp_max );
        trimFront( tp.values_abs,  tp_max );
        trimFront( tp.values_re,   tp_max );
        trimFront( tp.values_im,   tp_max );
        trimFront( tp.values_arg,  tp_max );
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
