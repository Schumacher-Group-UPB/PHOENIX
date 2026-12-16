/**
 * @file tracked_points.cpp
 * @brief Sampling and lifetime of the tracked-point time series.
 */

#ifdef SFML_RENDER

#include "gui/windows/tracked_points.hpp"

#include <algorithm>
#include <cstdio>
#include "solver/solver.hpp"
#include "analysis/series.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/core/theme_palette.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Brings a point's display mirror up to date with the engine series.
 * Only the samples newer than the mirror's last one are appended; the mirror is
 * rebuilt from scratch when its tail is no longer part of the engine series
 * (history cleared, or the mirror fell more than a buffer behind).
 * @param[in,out] tp [TrackedPoint&] Point whose mirror is updated.
 * @param[in] s [const PHOENIX::Analysis::PointSeries&] Engine series to mirror; the display lock is held by the caller.
 * @param[in] cap [size_t] Maximum samples kept in the mirror.
 */
void mirrorSeries( TrackedPoint& tp, const PHOENIX::Analysis::PointSeries& s, size_t cap ) {
    const auto& st = s.times;
    size_t from = 0;
    if ( !tp.times.empty() ) {
        const size_t k = (size_t)( std::upper_bound( st.begin(), st.end(), tp.times.back() ) - st.begin() );
        if ( k > 0 && st[k - 1] == tp.times.back() ) {
            from = k;
        } else {
            tp.times.clear();
            tp.values_abs.clear();
            tp.values_re.clear();
            tp.values_im.clear();
            tp.values_arg.clear();
        }
    }
    for ( size_t i = from; i < st.size(); ++i ) {
        tp.times.push_back( st[i] );
        tp.values_abs.push_back( s.values_abs[i] );
        tp.values_re.push_back( s.values_re[i] );
        tp.values_im.push_back( s.values_im[i] );
        tp.values_arg.push_back( s.values_arg[i] );
    }
    tp.is_complex = s.is_complex;
    PHOENIX::Analysis::trimFront( tp.times,      cap );
    PHOENIX::Analysis::trimFront( tp.values_abs, cap );
    PHOENIX::Analysis::trimFront( tp.values_re,  cap );
    PHOENIX::Analysis::trimFront( tp.values_im,  cap );
    PHOENIX::Analysis::trimFront( tp.values_arg, cap );
}

}

std::string pointDisplayName( GuiContext& ctx, const TrackedPoint& tp ) {
    const std::string& mat = ctx.matrices.validIndex( tp.matrix_idx ) ? ctx.matrices[tp.matrix_idx].label
                                                                       : std::string( "?" );
    char buf[96];
    std::snprintf( buf, sizeof( buf ), "%s (%.1f, %.1f) %s", mat.c_str(), (double)tp.x_phys, (double)tp.y_phys, Unit::kUm );
    return buf;
}

void TrackedPointSeries::add( TrackedPoint tp, GuiContext* ctx, int engine_idx ) {
    tp.color = Theme::seriesColor( (int)points.size() );

    if ( ctx && engine_idx < 0 ) {
        if ( auto* eng = ctx->analysisEngine() ) {
            PHOENIX::Analysis::PointTrackSpec spec = new_spec;
            if ( ctx->matrices.validIndex( tp.matrix_idx ) ) spec.matrix = ctx->matrices[tp.matrix_idx].name;
            spec.col         = tp.col;
            spec.row         = tp.row;
            spec.tag         = tp.label;
            spec.hist_window = max_hist;
            spec.enable_fft  = false;
            ScopedSolverPause pause( ctx->solver_ctl );
            auto              lk = ctx->solver_ctl.displayLock();
            engine_idx = eng->addPoint( spec );
        }
    }
    tp.engine_idx = engine_idx;
    points.push_back( std::move( tp ) );
}

void TrackedPointSeries::sample( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    if ( points.empty() || !eng ) return;

    const auto display_guard = ctx.solver_ctl.scopedDisplay();
    if ( !display_guard ) return;
    const size_t cap = (size_t)std::max( 10, max_hist );

    for ( auto& tp : points ) {
        if ( !tp.enabled ) continue;
        const PHOENIX::Analysis::PointSeries* s = eng->pointAt( tp.engine_idx );
        if ( !s ) continue;
        const std::uint64_t v = eng->pointVersion( tp.engine_idx );
        if ( v == tp.engine_version ) continue;
        tp.engine_version = v;
        mirrorSeries( tp, *s, cap );
    }
}

void TrackedPointSeries::setMaxHist( GuiContext& ctx, int new_max ) {
    new_max = std::max( 10, new_max );
    max_hist = new_max;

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

}

#endif
