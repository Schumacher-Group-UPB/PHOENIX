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
            PHOENIX::Analysis::CutTrackSpec spec;
            if ( ctx->matrices.validIndex( tc.matrix_idx ) ) spec.matrix = ctx->matrices[tc.matrix_idx].name;
            spec.slice_axis  = tc.slice_axis;
            spec.slice_index = tc.slice_index;
            spec.tag         = tc.label;
            spec.hist_window = max_hist;
            ScopedSolverPause pause( ctx->solver_ctl );
            auto              lk = ctx->solver_ctl.displayLock();
            engine_idx = eng->addCut( spec );
        }
    }
    tc.engine_idx = engine_idx;
    cuts.push_back( std::move( tc ) );
}

void TrackedCutSeries::sample( GuiContext& ctx ) {
    if ( cuts.empty() ) return;

    auto& sys = ctx.system();
    const float t   = (float)sys.p.t;
    const int   N_c = (int)sys.p.N_c;
    const int   N_r = (int)sys.p.N_r;

    auto* eng  = ctx.analysisEngine();
    std::unique_lock<std::mutex> lock;
    if ( !ctx.solver_ctl.lockDisplay( lock ) ) return; // solver publishing; retry next frame
    const int cap = std::max( 10, max_hist );

    for ( auto& tc : cuts ) {
        if ( !tc.enabled ) continue;

        // Preferred source: the shared store, sampled on the `cuts` channel.
        if ( const PHOENIX::Analysis::CutSeries* s = eng ? eng->cutAt( tc.engine_idx ) : nullptr ) {
            if ( s->times.empty() ) continue;
            // Skip the whole-history copy when the store has not appended since
            // the last frame (E1 D-E1-7).
            const std::uint64_t v = eng->cutVersion( tc.engine_idx );
            if ( v == tc.engine_version ) continue;
            tc.engine_version = v;
            tc.times      = s->times;
            tc.frames_abs = s->frames_abs;
            tc.frames_re  = s->frames_re;
            tc.frames_im  = s->frames_im;
            tc.frames_arg = s->frames_arg;
            tc.slice_len  = s->slice_len;
            trimFront( tc.times,      (size_t)cap );
            trimFront( tc.frames_abs, (size_t)cap );
            trimFront( tc.frames_re,  (size_t)cap );
            trimFront( tc.frames_im,  (size_t)cap );
            trimFront( tc.frames_arg, (size_t)cap );
            continue;
        }

        // Fallback (no store entity): the display mirror.
        if ( !ctx.matrices.validIndex( tc.matrix_idx ) ) continue;
        const auto& desc = ctx.matrices[tc.matrix_idx];
        if ( !desc.available ) continue;

        const int slice_len = ( tc.slice_axis == 0 ) ? N_r : N_c;
        if ( slice_len != tc.slice_len ) continue; // grid size changed – skip

        const Type::complex* cdata = ( tc.is_complex && desc.complex_mat )
            ? desc.complex_mat->getDisplayData().data() : nullptr;
        const Type::real* rdata = ( !tc.is_complex && desc.real_mat )
            ? desc.real_mat->getDisplayData().data() : nullptr;
        if ( !cdata && !rdata ) continue;

        std::vector<float> abs_f( slice_len ), re_f( slice_len ),
                           im_f( slice_len ),  arg_f( slice_len );

        for ( int i = 0; i < slice_len; i++ ) {
            // axis==0: fixed column (slice_index), vary row i  → data[i * N_c + slice_index]
            // axis==1: fixed row (slice_index),   vary col i  → data[slice_index * N_c + i]
            const int didx = ( tc.slice_axis == 0 )
                ? ( i * N_c + tc.slice_index )
                : ( tc.slice_index * N_c + i );
            PHOENIX::Analysis::ScalarComponents c;
            if ( cdata ) c = PHOENIX::Analysis::decomposeComplex( cdata[didx] );
            else         c = PHOENIX::Analysis::decomposeReal( (float)rdata[didx] );
            abs_f[i] = c.abs; re_f[i] = c.re; im_f[i] = c.im; arg_f[i] = c.arg;
        }

        tc.times.push_back( t );
        tc.frames_abs.push_back( std::move( abs_f ) );
        tc.frames_re.push_back( std::move( re_f ) );
        tc.frames_im.push_back( std::move( im_f ) );
        tc.frames_arg.push_back( std::move( arg_f ) );

        const int max_h = std::max( 10, max_hist );
        trimFront( tc.times,     max_h );
        trimFront( tc.frames_abs, max_h );
        trimFront( tc.frames_re,  max_h );
        trimFront( tc.frames_im,  max_h );
        trimFront( tc.frames_arg, max_h );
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

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
