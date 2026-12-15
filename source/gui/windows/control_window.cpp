/**
 * @file control_window.cpp
 * @brief Run state, speed limit, live statistics and the retained-result readout of the Run tab.
 */

#ifdef SFML_RENDER

#include "gui/windows/control_window.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "imgui.h"
#include "session/simulation_session.hpp"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/gui_fonts.hpp"
#include "gui/core/render_window.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/mini_plot.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/detail/property_rows.hpp"
#include "gui/windows/overview_window.hpp"
#include "gui/windows/window_registry.hpp"
#include "gui/core/layout_tokens.hpp"

namespace PHOENIX::Gui {

void ControlWindow::renderCustom( GuiContext& ctx, CustomRow row ) {
    switch ( row ) {
        case CustomRow::StateProgress: renderState( ctx ); break;
        case CustomRow::Speed:         renderSpeed( ctx ); break;
        case CustomRow::Statistics:    renderStatistics( ctx ); break;
        case CustomRow::ParamMode:     renderParamMode( ctx ); break;
        case CustomRow::SaveMatrices:  renderSaveMatrices( ctx ); break;
        case CustomRow::ChannelTable:  renderChannels( ctx ); break;
        case CustomRow::FftFilter:     renderFftFilter( ctx ); break;
        case CustomRow::Results:       renderRetainedMemory( ctx ); break;
        default: break;
    }
}

void ControlWindow::renderState( GuiContext& ctx ) {
    auto&        sys  = ctx.system();
    const double frac = ( sys.t_max > 0.0 ) ? (double)sys.p.t / sys.t_max : 0.0;

    const float  bar_h = Layout::px( 8.f );
    const ImVec2 p     = ImGui::GetCursorScreenPos();
    const float  w     = ImGui::GetContentRegionAvail().x;
    ImDrawList*  dl    = ImGui::GetWindowDrawList();
    const float  y0    = p.y + Layout::px( 14.f );
    dl->AddRectFilled( ImVec2( p.x, y0 ), ImVec2( p.x + w, y0 + bar_h ), ImGui::GetColorU32( Theme::withAlpha( Theme::chipOff(), 0.85f ) ), bar_h * 0.5f );
    const float fill = w * std::clamp( (float)frac, 0.f, 1.f );
    if ( fill > 1.f )
        dl->AddRectFilledMultiColor( ImVec2( p.x, y0 ), ImVec2( p.x + fill, y0 + bar_h ), ImGui::GetColorU32( Theme::accentDeep() ),
                                     ImGui::GetColorU32( Theme::accentBright() ), ImGui::GetColorU32( Theme::accentBright() ),
                                     ImGui::GetColorU32( Theme::accentDeep() ) );
    ImGui::Dummy( ImVec2( w, Layout::px( 36.f ) ) );

    const char* state = runStateLabel( runState( ctx ) );
    const TimeScale progress_scale = timeScaleFor( std::max( std::fabs( (double)sys.p.t ), std::fabs( (double)sys.t_max ) ) );
    valueRow( "t / t_max",
              formatTimeIn( (double)sys.p.t, progress_scale, false ) + " / " + formatTimeIn( (double)sys.t_max, progress_scale, false ),
              progress_scale.unit, "Simulation time reached and the end time of the run." );
    valueRow( "\xCE\x94t", formatNumber( (double)sys.p.dt, "%.4g" ), Unit::kPs, "Current timestep." );
    valueRow( "State", state );
    sample( ctx );
    RowOpts o;
    o.span = true;
    o.desc = "The timestep over the recent frames; flat means a constant step.";
    propertyRow( "\xCE\x94t history", o, [&]( float w ) {
        const ImVec2 p0 = ImGui::GetCursorScreenPos();
        const float  h  = Layout::fieldH();
        ImDrawList*  dl = ImGui::GetWindowDrawList();
        const std::vector<float> dtv( dt_history_.begin(), dt_history_.end() );
        if ( dtv.size() >= 2 ) {
            const auto [lo, hi] = std::minmax_element( dtv.begin(), dtv.end() );
            if ( *lo == *hi )
                dl->AddText( ImVec2( p0.x, p0.y + ( h - ImGui::GetTextLineHeight() ) * 0.5f ), ImGui::GetColorU32( Theme::textDim() ), "constant step" );
            else
                drawMiniHistPlot( dl, p0, ImVec2( p0.x + w, p0.y + h ), dtv.data(), (int)dtv.size(), ImGui::GetColorU32( Theme::withAlpha( Theme::success(), 0.86f ) ), nullptr );
        }
        ImGui::Dummy( ImVec2( w, h ) );
        return false;
    } );
}

void ControlWindow::renderSpeed( GuiContext& ctx ) {
    constexpr double kMinRate = 0.01;   ///< slowest cap, simulated ps per wall-second
    constexpr double kDecades = 5.0;    ///< decades covered by the slider below Max
    constexpr float  kMaxEdge = 0.999f; ///< slider positions from here on mean Max

    const bool   live = ctx.hasSolver();
    const double rate = ctx.session->maxSimPsPerSecond();
    float        pos  = rate <= 0.0 ? 1.f : std::clamp( (float)( std::log10( rate / kMinRate ) / kDecades ), 0.f, kMaxEdge - 0.001f );

    char label[48];
    if ( rate <= 0.0 ) std::snprintf( label, sizeof( label ), "Max" );
    else               std::snprintf( label, sizeof( label ), "%.3g ps/s", rate );

    const double dt = (double)ctx.system().p.dt;
    std::string  desc = "Simulated time per wall-clock second, log scale. The right end is Max: no limit.";
    if ( rate > 0.0 && dt > 0.0 ) {
        char extra[96];
        std::snprintf( extra, sizeof( extra ), " About %.4g iterations/s at dt = %.4g ps.", rate / dt, dt );
        desc += extra;
    }

    RowOpts o;
    o.state = live ? RowState::Normal : RowState::Disabled;
    o.why   = live ? nullptr : "Available while a run exists.";
    o.desc  = desc.c_str();
    o.span  = true;
    propertyRow( "Limit", o, [&]( float w ) {
        const float reset_w = Layout::fieldH();
        bool        changed = false;
        ImGui::SetNextItemWidth( std::max( 1.f, w - reset_w - Layout::px( 8.f ) ) );
        if ( ImGui::SliderFloat( "##speed", &pos, 0.f, 1.f, label ) ) {
            ctx.session->setMaxSimPsPerSecond( pos >= kMaxEdge ? 0.0 : kMinRate * std::pow( 10.0, (double)pos * kDecades ) );
            changed = true;
        }
        ImGui::SameLine( 0.f, Layout::px( 8.f ) );
        if ( buttonIcon( "##speed_max", Icon::kDiscard, "Back to Max: no limit." ) ) {
            ctx.session->setMaxSimPsPerSecond( 0.0 );
            changed = true;
        }
        return changed;
    } );

    {
        ScopedUiFont f( UiFont::Tiny );
        const ImVec2 p  = ImGui::GetCursorScreenPos();
        const float  w  = ImGui::GetContentRegionAvail().x;
        const float  lw = Layout::labelW() + Layout::px( 8.f );
        const char*  mx = "Max";
        ImDrawList*  dl = ImGui::GetWindowDrawList();
        const ImU32  c  = ImGui::GetColorU32( Theme::textDim() );
        dl->AddText( ImVec2( p.x + lw, p.y ), c, "slow" );
        dl->AddText( ImVec2( p.x + w - Layout::decoW() - Layout::px( 8.f ) - ImGui::CalcTextSize( mx ).x, p.y ), c, mx );
        ImGui::Dummy( ImVec2( w, ImGui::GetTextLineHeight() + Layout::px( 4.f ) ) );
    }

    const double sim_t   = ctx.frame.simulation_time;
    const double elapsed = ctx.frame.elapsed_time;
    char         cur[32];
    std::snprintf( cur, sizeof( cur ), elapsed > 0.0 ? "%.1f" : "--", elapsed > 0.0 ? sim_t / elapsed : 0.0 );
    valueRow( "Current", cur, "ps/s", "Simulated picoseconds per wall-clock second." );
}

void ControlWindow::renderStatistics( GuiContext& ctx ) {
    sample( ctx );
    const double elapsed = ctx.frame.elapsed_time;
    const size_t iter    = ctx.frame.iterations;

    char buf[48];
    std::snprintf( buf, sizeof( buf ), "%zu", iter );
    valueRow( "Iterations", buf, nullptr, "Total solver iterations completed." );

    std::snprintf( buf, sizeof( buf ), rates_.ms_per_it >= 0.0 ? "%.3f" : "--", rates_.ms_per_it >= 0.0 ? rates_.ms_per_it : 0.0 );
    valueRow( "Step cost", buf, "ms/it", "Wall milliseconds per iteration over the recent window." );

    std::snprintf( buf, sizeof( buf ), elapsed > 0.0 ? "%.0f" : "--", elapsed > 0.0 ? (double)iter / elapsed : 0.0 );
    valueRow( "Throughput", buf, "it/s", "Solver iterations per second." );

    std::snprintf( buf, sizeof( buf ), "%d", ctx.window.fps );
    valueRow( "Frame rate", buf, "FPS", "GUI frames per second." );

    std::string eta = "\xE2\x80\x94";
    if ( rates_.eta_s >= 0.0 && !ctx.solver_ctl.paused() ) {
        const int h = (int)rates_.eta_s / 3600, m = ( (int)rates_.eta_s % 3600 ) / 60, s = (int)rates_.eta_s % 60;
        if ( h > 0 )      std::snprintf( buf, sizeof( buf ), "%dh %02dm", h, m );
        else if ( m > 0 ) std::snprintf( buf, sizeof( buf ), "%dm %02ds", m, s );
        else              std::snprintf( buf, sizeof( buf ), "%ds", s );
        eta = buf;
    }
    valueRow( "ETA", eta, nullptr, "Estimated wall-clock time to t_max at the current rate." );
}

void ControlWindow::renderParamMode( GuiContext& ctx ) {
    auto& editor = ctx.windows.parameters;

    static const char* const kModes[] = { "Live", "Staged" };
    int                      mode     = editor.live ? 0 : 1;
    RowOpts o;
    o.span = true;
    o.desc = "Live applies every edit to the running solver at once. Staged holds edits (amber dot) until you press Apply.";
    if ( propertyRow( "Edits", o, [&]( float w ) { return choice( "##edit_mode", kModes, 2, mode, w ); } ) ) {
        editor.live = ( mode == 0 );
        if ( editor.live ) editor.applyStaged( ctx );
    }

    ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
    if ( buttonSecondary( ( std::string( Icon::kSave ) + "  Save as default##param_save" ).c_str() ) ) editor.captureDefaults( ctx.system() );
    if ( ImGui::IsItemHovered() ) tooltipRich( "Save as default", "Remember the current values as the baseline for Revert to default." );
    ImGui::SameLine();
    if ( buttonSecondary( ( std::string( Icon::kDiscard ) + "  Revert to default##param_revert" ).c_str() ) ) editor.revertToDefaults( ctx );
    if ( ImGui::IsItemHovered() ) tooltipRich( "Revert to default", "Restore every runtime-editable parameter to the saved baseline." );
    ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
}

void ControlWindow::renderSaveMatrices( GuiContext& ctx ) {
    auto& sys = ctx.system();
    ScopedDisabled lock( !ctx.hasSolver() );
    if ( buttonSecondary( ( std::string( Icon::kSave ) + "  Save matrices now##proc_save" ).c_str() ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        ctx.solver().outputMatrices( 0, sys.p.N_c, 0, sys.p.N_r, 1, 1, "_manual" );
    }
    if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
        tooltipRich( "Save matrices now", "Write every output matrix once, right now, with a \"_manual\" suffix." );
    ImGui::Dummy( ImVec2( 0.f, Layout::px( 6.f ) ) );
}

ControlWindow::Rates ControlWindow::computeRates( GuiContext& ctx ) {
    auto&        sys     = ctx.system();
    const double sim_t   = ctx.frame.simulation_time;
    const double elapsed = ctx.frame.elapsed_time;
    const size_t iter    = ctx.frame.iterations;

    dt_history_.push_back( (float)sys.p.dt );
    trimFront( dt_history_, kDtHistMax );

    if ( elapsed > 0.0 ) {
        rate_history_.push_back( { sim_t, elapsed, iter } );
        trimFront( rate_history_, kRateHistMax );
    }

    Rates r;
    if ( elapsed > 0.0 && iter > 0 ) r.ms_per_it = elapsed * 1000.0 / (double)iter;
    if ( rate_history_.size() < 2 ) return r;

    const auto&  oldest = rate_history_.front();
    const auto&  newest = rate_history_.back();
    const double d_wall = newest.elapsed - oldest.elapsed;
    const double d_sim  = newest.sim_t - oldest.sim_t;
    const double d_iter = (double)( newest.iterations - oldest.iterations );
    if ( d_wall > 1e-9 && d_iter > 0.0 ) r.ms_per_it = d_wall * 1000.0 / d_iter;
    if ( d_wall > 1e-9 && d_sim > 0.0 ) {
        const double t_rem = (double)sys.t_max - sim_t;
        if ( t_rem > 0.0 ) r.eta_s = t_rem / ( d_sim / d_wall );
    }
    return r;
}

void ControlWindow::sample( GuiContext& ctx ) {
    const int frame = ImGui::GetFrameCount();
    if ( frame == sampled_frame_ ) return;
    sampled_frame_ = frame;
    rates_         = computeRates( ctx );
}

void ControlWindow::renderRetainedMemory( GuiContext& ctx ) {
    const std::size_t bytes = ctx.panels.retainedResultBytes();
    if ( bytes == 0 ) return;

    int result_panels = 0;
    for ( const auto& p : ctx.panels.panels )
        if ( p.is_result && p.retainedBytes() > 0 )
            ++result_panels;

    char text[64];
    std::snprintf( text, sizeof( text ), "%.1f MB in %d result panel%s", (double)bytes / ( 1024.0 * 1024.0 ), result_panels,
                   result_panels == 1 ? "" : "s" );
    valueRow( "Retained", text, nullptr,
              "Result panels keep the raw matrix values of the run they froze, which is what lets them keep switching "
              "display mode and colormap. Closing a result panel releases its share." );
}

}

#endif
