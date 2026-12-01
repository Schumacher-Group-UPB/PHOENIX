/**
 * @file tracked_cuts.cpp
 * @brief Per-frame kymograph sampling for tracked line cuts.
 */

#ifdef SFML_RENDER

#include "gui/windows/tracked_cuts.hpp"

#include <algorithm>
#include "solver/solver.hpp"
#include "analysis/series.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void TrackedCutSeries::add( TrackedCut tc, GuiContext* ctx, int engine_idx ) {
    if ( ctx && engine_idx < 0 ) {
        if ( auto* eng = ctx->analysisEngine() ) {
            PHOENIX::Analysis::CutTrackSpec spec = new_spec;
            if ( ctx->matrices.validIndex( tc.matrix_idx ) ) spec.matrix = ctx->matrices[tc.matrix_idx].name;
            spec.slice_axis  = tc.slice_axis;
            spec.slice_index = tc.slice_index;
            spec.tag         = tc.label;
            spec.hist_window = max_hist;
            spec.track_argmax = tc.main_track;
            ScopedSolverPause pause( ctx->solver_ctl );
            auto              lk = ctx->solver_ctl.displayLock();
            engine_idx = eng->addCut( spec );
        }
    }
    tc.engine_idx = engine_idx;
    cuts.push_back( std::move( tc ) );
}

namespace {

/**
 * @brief Brings a cut's display mirror up to date with the engine series.
 * @param[in,out] tc [TrackedCut&] Cut whose mirror is updated.
 * @param[in] s [const PHOENIX::Analysis::CutSeries&] Engine series; the display lock is held by the caller.
 * @param[in] cap [size_t] Maximum frames kept in the mirror.
 */
void mirrorCut( TrackedCut& tc, const PHOENIX::Analysis::CutSeries& s, size_t cap ) {
    const auto& st = s.times;
    size_t from = 0;
    if ( !tc.times.empty() ) {
        const size_t k = (size_t)( std::upper_bound( st.begin(), st.end(), tc.times.back() ) - st.begin() );
        if ( k > 0 && st[k - 1] == tc.times.back() ) {
            from = k;
        } else {
            tc.times.clear();
            tc.frames_abs.clear();
            tc.frames_re.clear();
            tc.frames_im.clear();
            tc.frames_arg.clear();
        }
    }
    for ( size_t i = from; i < st.size(); ++i ) {
        tc.times.push_back( st[i] );
        tc.frames_abs.push_back( s.frames_abs[i] );
        tc.frames_re.push_back( s.frames_re[i] );
        tc.frames_im.push_back( s.frames_im[i] );
        tc.frames_arg.push_back( s.frames_arg[i] );
    }
    tc.slice_len = s.slice_len;
    trimFront( tc.times,      cap );
    trimFront( tc.frames_abs, cap );
    trimFront( tc.frames_re,  cap );
    trimFront( tc.frames_im,  cap );
    trimFront( tc.frames_arg, cap );
}

}

void TrackedCutSeries::sample( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    if ( cuts.empty() || !eng ) return;

    const auto display_guard = ctx.solver_ctl.scopedDisplay();
    if ( !display_guard ) return;
    const size_t cap = (size_t)std::max( 10, max_hist );

    for ( auto& tc : cuts ) {
        if ( !tc.enabled ) continue;
        const PHOENIX::Analysis::CutSeries* s = eng->cutAt( tc.engine_idx );
        if ( !s ) continue;
        const std::uint64_t v = eng->cutVersion( tc.engine_idx );
        if ( v == tc.engine_version ) continue;
        tc.engine_version = v;
        mirrorCut( tc, *s, cap );
    }
}

void TrackedCutSeries::setMaxHist( GuiContext& ctx, int new_max ) {
    new_max = std::max( 10, new_max );
    max_hist = new_max;

    if ( auto* eng = ctx.analysisEngine() ) {
        auto lk = ctx.solver_ctl.displayLock();
        for ( const auto& tc : cuts )
            if ( tc.engine_idx >= 0 ) eng->setCutMaxHist( tc.engine_idx, new_max );
    }
    for ( auto& tc : cuts ) {
        trimFront( tc.times,      (size_t)new_max );
        trimFront( tc.frames_abs, (size_t)new_max );
        trimFront( tc.frames_re,  (size_t)new_max );
        trimFront( tc.frames_im,  (size_t)new_max );
        trimFront( tc.frames_arg, (size_t)new_max );
    }
}

}

#endif
