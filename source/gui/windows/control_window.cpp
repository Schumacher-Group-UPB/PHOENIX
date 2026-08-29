#ifdef SFML_RENDER

#include "gui/windows/control_window.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <optional>
#include <variant>
#include <vector>
#include "imgui.h"
#include "imspinner.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/render_window.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/mini_plot.hpp"

namespace PHOENIX::Gui {

void ControlWindow::render( GuiContext& ctx ) {
    ImGui::SetNextWindowSize( ImVec2( 290, 330 ), ImGuiCond_FirstUseEver );
    ImGui::SetNextWindowPos( ImVec2( 10, 10 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Control##ctrl", nullptr );

    renderRunState( ctx );
    renderRunButtons( ctx );

    ImGui::SeparatorText( "Progress" );
    renderSimulationStats( ctx );

    renderRetainedMemory( ctx );

    renderOutput( ctx );

    ImGui::Separator();
    ImGui::TextDisabled( "[Space] Pause / Resume" );

    endWindow();
}

// One line saying what the solver is doing, with a spinner while it is actually
// stepping. No solver -> no spinner at all; paused -> the spinner stops.
void ControlWindow::renderRunState( GuiContext& ctx ) {
    const bool live   = ctx.hasSolver();
    const bool paused = ctx.solver_ctl.paused();

    ImGui::AlignTextToFramePadding();
    if ( !live ) {
        // Control is only listed in Running mode, so "no solver" here means the
        // run was stopped and its results are being kept.
        ImGui::TextDisabled( "\xe2\x97\x8b  stopped" ); // ○
    } else if ( paused ) {
        ImGui::TextColored( ImVec4( 0.95f, 0.65f, 0.25f, 1.f ), "\xe2\x9d\x9a  paused" ); // ❚
    } else {
        // Same spinner style/size as the history-output spinner in the History
        // Matrix window. The ImSpinner animation phase is advanced every frame
        // so the thickness wave travels (a nullptr phase renders a static ring).
        spinner_nextdot_ -= 0.07f;
        ImSpinner::SpinnerDots( "##run_spinner", &spinner_nextdot_, 8.f, 3.f,
                                ImColor( 0.35f, 0.75f, 0.45f ), 2.5f, 8 );
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored( ImVec4( 0.40f, 0.80f, 0.50f, 1.f ), "running" );
    }
}

void ControlWindow::renderRunButtons( GuiContext& ctx ) {
    const bool paused = ctx.solver_ctl.paused();

    ImGui::BeginDisabled( !ctx.hasSolver() );
    // The primary action of this window: sized to its label, not stretched.
    if ( accentButton( paused ? "Resume##ctrl" : "Pause##ctrl", ImVec2( 90.f, 0.f ) ) )
        ctx.solver_ctl.togglePaused();
    ImGui::EndDisabled();
    attachTooltip( paused ? "Resume stepping the solver." : "Park the solver between iterations." );

    ImGui::SameLine();
    // Stop: end the run, keep everything it produced. Only a REQUEST is raised
    // here. The teardown freezes every panel, detaches the matrix registry and
    // destroys the solver — none of which may happen mid-frame, with this and
    // every other window still rendering against exactly those objects. GuiApp
    // consumes the flag at a frame boundary, the same deferral the layout
    // save/load requests use.
    ImGui::BeginDisabled( !ctx.hasSolver() );
    if ( dangerButton( "Stop##ctrl" ) )
        ctx.pending_stop = true;
    ImGui::EndDisabled();
    attachTooltip( "End the run: finalize output, then destroy the solver.\n"
                   "Panels, plots, tracked points/cuts and snapshots are kept as results.\n"
                   "The window stays open." );
}

void ControlWindow::renderSimulationStats( GuiContext& ctx ) {
    auto&        sys     = ctx.system();
    const double sim_t   = ctx.frame.simulation_time;
    const double elapsed = ctx.frame.elapsed_time;
    const size_t iter    = ctx.frame.iterations;

    // Record dt every frame
    dt_history_.push_back( (float)sys.p.dt );
    trimFront( dt_history_, kDtHistMax );

    // Two-column layout: labels left, dt mini-plot right
    if ( ImGui::BeginTable( "##sim_stats", 2, ImGuiTableFlags_None ) ) {
        ImGui::TableSetupColumn( "labels", ImGuiTableColumnFlags_WidthStretch, 0.55f );
        ImGui::TableSetupColumn( "plot",   ImGuiTableColumnFlags_WidthStretch, 0.45f );
        ImGui::TableNextRow();

        ImGui::TableSetColumnIndex( 0 );
        ImGui::Text( "t     = %.4f ps", (double)sys.p.t );
        ImGui::Text( "t_max = %.4f ps", (double)sys.t_max );
        ImGui::Text( "dt    = %.4e ps", (double)sys.p.dt );

        ImGui::TableSetColumnIndex( 1 );
        if ( (int)dt_history_.size() >= 2 ) {
            const std::vector<float> dtv( dt_history_.begin(), dt_history_.end() );
            ImDrawList*  dl    = ImGui::GetWindowDrawList();
            const ImVec2 p0    = ImGui::GetCursorScreenPos();
            const float  col_w = ImGui::GetContentRegionAvail().x;
            const float  col_h = 3.f * ImGui::GetTextLineHeightWithSpacing();
            const ImVec2 p1( p0.x + col_w, p0.y + col_h );
            char overlay[32];
            snprintf( overlay, sizeof( overlay ), "dt=%.2e", dtv.back() );
            drawMiniHistPlot( dl, p0, p1, dtv.data(), (int)dtv.size(),
                              IM_COL32( 137, 224, 180, 220 ), overlay );
            ImGui::Dummy( ImVec2( col_w, col_h ) );
        }

        ImGui::EndTable();
    }

    ImGui::PushStyleColor( ImGuiCol_PlotHistogram, ImVec4( 0.537f, 0.706f, 0.980f, 0.85f ) );
    ImGui::ProgressBar( (float)( sys.p.t / sys.t_max ), ImVec2( -1, 0 ) );
    ImGui::PopStyleColor();
    if ( elapsed > 0.0 ) {
        // Update rolling-average history
        rate_history_.push_back( { sim_t, elapsed, iter } );
        trimFront( rate_history_, kRateHistMax );

        ImGui::Text( "iter : %zu", iter );
        ImGui::Text( "ps/s : %.1f", sim_t / elapsed );
        ImGui::Text( "it/s : %.0f", (double)iter / elapsed );

        // ms per iteration over the rolling window (falls back to the run
        // average until two samples exist).
        double ms_per_it = iter > 0 ? elapsed * 1000.0 / (double)iter : -1.0;
        if ( rate_history_.size() >= 2 ) {
            const auto&  oldest  = rate_history_.front();
            const auto&  newest  = rate_history_.back();
            const double d_wall  = newest.elapsed - oldest.elapsed;
            const double d_iters = (double)( newest.iterations - oldest.iterations );
            if ( d_wall > 1e-9 && d_iters > 0.0 )
                ms_per_it = d_wall * 1000.0 / d_iters;
        }
        if ( ms_per_it >= 0.0 )
            ImGui::Text( "ms/it: %.3f", ms_per_it );
        else
            ImGui::TextDisabled( "ms/it: --" );

        ImGui::Text( "FPS  : %d", ctx.window.fps );

        // Rolling-average ETA
        double eta_s = -1.0;
        if ( rate_history_.size() >= 2 ) {
            const auto& oldest = rate_history_.front();
            const auto& newest = rate_history_.back();
            double dt_wall = newest.elapsed - oldest.elapsed;
            double dt_sim  = newest.sim_t - oldest.sim_t;
            if ( dt_wall > 1e-9 && dt_sim > 0.0 ) {
                double rate  = dt_sim / dt_wall;
                double t_rem = (double)sys.t_max - sim_t;
                if ( t_rem > 0.0 )
                    eta_s = t_rem / rate;
            }
        }

        if ( eta_s >= 0.0 ) {
            int h = (int)eta_s / 3600;
            int m = ( (int)eta_s % 3600 ) / 60;
            int s = (int)eta_s % 60;
            if ( h > 0 )
                ImGui::Text( "ETA  : %dh %02dm", h, m );
            else if ( m > 0 )
                ImGui::Text( "ETA  : %dm %02ds", m, s );
            else
                ImGui::Text( "ETA  : %ds", s );
        } else {
            ImGui::TextDisabled( "ETA  : --" );
        }
    }
}

// Result panels keep the RAW values of the run they froze (~16 MB per panel at
// 1024^2) so their display mode stays switchable after the solver is gone. That
// is a deliberate trade, and this readout is the condition it was accepted on:
// the cost is always visible, with the way to release it named.
void ControlWindow::renderRetainedMemory( GuiContext& ctx ) {
    const std::size_t bytes = ctx.panels.retainedResultBytes();
    if ( bytes == 0 ) return;

    int result_panels = 0;
    for ( const auto& p : ctx.panels.panels )
        if ( p.is_result && p.retainedBytes() > 0 )
            ++result_panels;

    ImGui::SeparatorText( "Results" );
    ImGui::Text( "%.1f MB retained in %d result panel%s",
                 (double)bytes / ( 1024.0 * 1024.0 ), result_panels,
                 result_panels == 1 ? "" : "s" );
    attachTooltip( "Result panels keep the raw matrix values of the run they froze,\n"
                   "which is what lets them keep switching display mode and colormap.\n"
                   "Closing a result panel releases its share." );
}

// Output section, merged from the former "Output" window. --outEvery simply
// controls how often the solver thread downloads matrix data from the device;
// the manual "Save matrices now" verb writes the current device matrices once.
void ControlWindow::renderOutput( GuiContext& ctx ) {
    auto& sys = ctx.system();

    ImGui::SeparatorText( "Output" );

    // outputMatrices writes the shared device_data_full staging buffer that the
    // solver thread also uses — must run with the solver parked.
    // Disabled without a solver: the matrices to write are device-owned and do
    // not exist yet.
    ImGui::BeginDisabled( !ctx.hasSolver() );
    if ( accentButton( "Save matrices now" ) && ctx.hasSolver() ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        ctx.solver().outputMatrices( 0, sys.p.N_c, 0, sys.p.N_r, 1, "_manual" );
    }
    ImGui::EndDisabled();
    attachTooltip( "Write every output matrix once, right now, with a \"_manual\" suffix." );

    const auto* d = ParameterRegistry::findParameter( "--outEvery" );
    if ( d && d->get && d->set ) {
        double out_every_d = 0.0;
        const ParamValue cur = d->get( sys );
        if ( auto* v = std::get_if<Type::real>( &cur ) )
            out_every_d = (double)*v;
        std::optional<double> new_val;

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Download every (ps)" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 110.f );
        // Apply on Enter/de-focus only, so typing a multi-digit value doesn't
        // pause the solver (and recapture CUDA graphs) per keystroke.
        if ( ImGui::InputDouble( "##outevery", &out_every_d, 0.0, 0.0, "%.6g",
                                 ImGuiInputTextFlags_EnterReturnsTrue ) )
            new_val = out_every_d;
        attachTooltip( "Download matrix data from the device every N ps (0 = disabled)." );
        ImGui::SameLine();
        if ( ImGui::Button( "\xc3\x97 2##out" ) ) {
            if ( out_every_d == 0.0 ) out_every_d = (double)sys.p.dt;
            new_val = out_every_d * 2.0;
        }
        ImGui::SameLine();
        if ( ImGui::Button( "\xc3\xb7 2##out" ) )
            new_val = std::max( (double)sys.p.dt, out_every_d / 2.0 );

        if ( out_every_d == 0.0 )
            ImGui::TextDisabled( "Automatic output disabled." );

        if ( new_val ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            d->set( sys, ParamValue{ (Type::real)*new_val } );
            ctx.solver_ctl.markParametersDirty();
        }
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
