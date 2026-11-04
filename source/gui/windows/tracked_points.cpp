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

void TrackedPointSeries::add( TrackedPoint tp, GuiContext* ctx, int engine_idx ) {
    float r, g, b;
    ImGui::ColorConvertHSVtoRGB(
        (float)( points.size() % 8 ) / 8.0f, 0.85f, 1.0f, r, g, b );
    tp.color = ImVec4( r, g, b, 1.f );

    // GUI-created points register a fresh store entity; CLI-seeded ones bind to
    // the entity the session already built from the same spec (same order).
    if ( ctx && engine_idx < 0 ) {
        if ( auto* eng = ctx->analysisEngine() ) {
            PHOENIX::Analysis::PointTrackSpec spec;
            if ( ctx->matrices.validIndex( tp.matrix_idx ) ) spec.matrix = ctx->matrices[tp.matrix_idx].name;
            spec.col         = tp.col;
            spec.row         = tp.row;
            spec.tag         = tp.label;
            spec.hist_window = max_hist;
            // Park the solver and take the display lock so the store vector is
            // not mutated while the worker samples it.
            ScopedSolverPause pause( ctx->solver_ctl );
            auto              lk = ctx->solver_ctl.displayLock();
            engine_idx = eng->addPoint( spec );
        }
    }
    tp.engine_idx = engine_idx;
    points.push_back( std::move( tp ) );
}

void TrackedPointSeries::sample( GuiContext& ctx ) {
    if ( points.empty() ) return;

    auto* eng  = ctx.analysisEngine();
    std::unique_lock<std::mutex> lock;
    if ( !ctx.solver_ctl.lockDisplay( lock ) ) return; // solver publishing; retry next frame
    const int cap = std::max( 10, max_hist );

    for ( auto& tp : points ) {
        if ( !tp.enabled ) continue;

        // Preferred source: the shared store, sampled on the `points` channel.
        if ( const PHOENIX::Analysis::PointSeries* s = eng ? eng->pointAt( tp.engine_idx ) : nullptr ) {
            if ( s->times.empty() ) continue;
            // Skip the whole-history copy when the store has not appended since
            // the last frame (E1 D-E1-7).
            const std::uint64_t v = eng->pointVersion( tp.engine_idx );
            if ( v == tp.engine_version ) continue;
            tp.engine_version = v;
            tp.times      = s->times;
            tp.values_abs = s->values_abs;
            tp.values_re  = s->values_re;
            tp.values_im  = s->values_im;
            tp.values_arg = s->values_arg;
            tp.is_complex = s->is_complex;
            trimFront( tp.times,      (size_t)cap );
            trimFront( tp.values_abs, (size_t)cap );
            trimFront( tp.values_re,  (size_t)cap );
            trimFront( tp.values_im,  (size_t)cap );
            trimFront( tp.values_arg, (size_t)cap );
            continue;
        }

        // Fallback (no store entity, e.g. no solver): the display mirror.
        const float t = (float)ctx.system().p.t;
        const int   W = (int)ctx.system().p.N_c;
        const int   H = (int)ctx.system().p.N_r;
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

        trimFront( tp.times,      cap );
        trimFront( tp.values_abs, cap );
        trimFront( tp.values_re,  cap );
        trimFront( tp.values_im,  cap );
        trimFront( tp.values_arg, cap );
    }
}

void TrackedPointSeries::setMaxHist( GuiContext& ctx, int new_max ) {
    new_max = std::max( 10, new_max );
    max_hist = new_max;

    // Propagate the cap to the store so the backend actually retains that many
    // samples; take the display lock so it is not mutated while being sampled.
    if ( auto* eng = ctx.analysisEngine() ) {
        auto lk = ctx.solver_ctl.displayLock();
        for ( const auto& tp : points )
            if ( tp.engine_idx >= 0 ) eng->setPointMaxHist( tp.engine_idx, new_max );
    }
    for ( auto& tp : points ) {
        trimFront( tp.times,      (size_t)new_max );
        trimFront( tp.values_abs, (size_t)new_max );
        trimFront( tp.values_re,  (size_t)new_max );
        trimFront( tp.values_im,  (size_t)new_max );
        trimFront( tp.values_arg, (size_t)new_max );
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
