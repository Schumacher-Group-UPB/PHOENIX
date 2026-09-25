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

    renderRunButtons( ctx );

    ImGui::SeparatorText( "Progress" );
    renderSimulationStats( ctx );

    renderRetainedMemory( ctx );

    renderOutput( ctx );

    endWindow();
}

// One row: [spinner] [run/pause toggle] [Stop]. The spinner is ALWAYS drawn —
// fast and white while the solver steps, slow and amber while it is parked — so
// the row's geometry never changes with the run state and nothing can shift.
void ControlWindow::renderRunButtons( GuiContext& ctx ) {
    const bool paused  = ctx.solver_ctl.paused();
    const bool live    = ctx.hasSolver();
    const bool running = live && !paused;

    // Stop width estimated from its label (dangerButton keeps the default frame
    // padding), so the primary button can fill the rest of the row.
    const float stop_w = ImGui::CalcTextSize( "Stop" ).x + 2.f * ImGui::GetStyle().FramePadding.x;
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const float frame_h = ImGui::GetFrameHeight();

    // The spinner: its own slot at the head of the row. Positioned with explicit
    // screen coordinates rather than SameLine() — SameLine() would anchor the
    // toggle to the spinner item's (shorter) line box.
    constexpr float kSpinR = 7.f;
    const float     spin_w = 2.f * kSpinR;
    const ImVec2    row    = ImGui::GetCursorScreenPos();

    // SpinnerDots centres its ring on pos + (radius, radius + FramePadding.y),
    // so the vertical offset has to subtract that padding as well to land the
    // ring on the buttons' centre line.
    ImGui::SetCursorScreenPos(
        ImVec2( row.x, row.y + frame_h * 0.5f - kSpinR - ImGui::GetStyle().FramePadding.y ) );
    // Phase advance and colour are the whole state readout: brisk white while
    // stepping, a slow amber idle while paused or stopped.
    spinner_nextdot_ -= running ? 0.07f : 0.010f;
    const ImColor spin_col = running ? ImColor( 1.f, 1.f, 1.f, 0.95f )
                             : live  ? ImColor( 0.95f, 0.68f, 0.20f, 1.f )
                                     : ImColor( 0.60f, 0.60f, 0.60f, 0.8f );

    // Integrate the rotation phase, then pass the speed that makes SpinnerDots'
    // own `GetTime() * speed` land on it. Rotating the rate instead of the phase
    // would jump the ring the moment the run state flips.
    spinner_phase_ += ImGui::GetIO().DeltaTime * ( running ? 2.f : 0.35f );
    const double now   = ImGui::GetTime();
    const float  speed = ( now > 1e-4 ) ? (float)( spinner_phase_ / now ) : 0.f;
    ImSpinner::SpinnerDots( "##run_spinner", &spinner_nextdot_, kSpinR, 2.f, spin_col, speed, 8 );

    // Back to the row's top-left, one slot to the right, for the toggle.
    ImGui::SetCursorScreenPos( ImVec2( row.x + spin_w + spacing, row.y ) );

    // Colour carries the state, so the toggle is styled by hand rather than via
    // accentButton: green while stepping, amber while paused.
    const ImVec4 base = !live    ? ImVec4( 0.35f, 0.35f, 0.35f, 1.f )
                        : running ? ImVec4( 0.20f, 0.55f, 0.32f, 1.f )
                                  : ImVec4( 0.72f, 0.52f, 0.14f, 1.f );
    const ImVec4 hovered( base.x * 1.25f, base.y * 1.25f, base.z * 1.25f, 1.f );
    const ImVec4 active( base.x * 0.82f, base.y * 0.82f, base.z * 0.82f, 1.f );
    ImGui::PushStyleColor( ImGuiCol_Button, base );
    ImGui::PushStyleColor( ImGuiCol_ButtonHovered, hovered );
    ImGui::PushStyleColor( ImGuiCol_ButtonActive, active );

    ImGui::BeginDisabled( !live );
    // Button id stays "##ctrl"; the label is drawn by hand so a spinner can sit
    // inside it while the solver is running, plus a dim "Space" shortcut hint.
    if ( ImGui::Button( "##ctrl", ImVec2( -stop_w - spacing, 0 ) ) )
        ctx.solver_ctl.togglePaused();
    ImGui::EndDisabled();
    ImGui::PopStyleColor( 3 );
    attachTooltip( paused ? "Resume stepping the solver." : "Park the solver between iterations." );

    {
        const ImVec2 mn = ImGui::GetItemRectMin(), mx = ImGui::GetItemRectMax();
        const float  cx = mn.x + ( mx.x - mn.x ) * 0.5f;
        const float  cy = mn.y + ( mx.y - mn.y ) * 0.5f;
        ImDrawList*  dl = ImGui::GetWindowDrawList();

        // The action label, centred. Drawn by hand (the button carries an empty
        // "##ctrl" label) so the "Space" hint below can share the same frame.
        const char*  action = running ? "Pause" : "Resume";
        const ImVec2 ah     = ImGui::CalcTextSize( action );
        const ImU32  txt = live ? IM_COL32( 255, 255, 255, 255 ) : IM_COL32( 255, 255, 255, 120 );
        dl->AddText( ImVec2( cx - ah.x * 0.5f, cy - ah.y * 0.5f ), txt, action );

        // Dim "Space" shortcut hint, right-aligned inside the button (the key
        // binding itself lives in gui_app.cpp, untouched).
        const char*  hint = "Space";
        const ImVec2 hs   = ImGui::CalcTextSize( hint );
        dl->AddText( ImVec2( mx.x - hs.x - 8.f, cy - hs.y * 0.5f ),
                     live ? IM_COL32( 255, 255, 255, 110 ) : IM_COL32( 255, 255, 255, 60 ), hint );
    }

    ImGui::SameLine();
    // Stop: end the run, keep everything it produced. Only a REQUEST is raised
    // here. The teardown freezes every panel, detaches the matrix registry and
    // destroys the solver — none of which may happen mid-frame, with this and
    // every other window still rendering against exactly those objects. GuiApp
    // consumes the flag at a frame boundary, the same deferral the layout
    // save/load requests use.
    ImGui::BeginDisabled( !live );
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

    dt_history_.push_back( (float)sys.p.dt );
    trimFront( dt_history_, kDtHistMax );

    // Two-column: [progress bar + dt line] | [dt mini-plot]
    if ( ImGui::BeginTable( "##sim_stats", 2, ImGuiTableFlags_None ) ) {
        ImGui::TableSetupColumn( "bar",  ImGuiTableColumnFlags_WidthStretch, 0.55f );
        ImGui::TableSetupColumn( "plot", ImGuiTableColumnFlags_WidthStretch, 0.45f );
        ImGui::TableNextRow();

        ImGui::TableSetColumnIndex( 0 );
        {
            // The percentage and the time pair live INSIDE the bar.
            const double frac = ( sys.t_max > 0.0 ) ? (double)sys.p.t / sys.t_max : 0.0;
            char overlay[80];
            std::snprintf( overlay, sizeof( overlay ), "%.0f%%  \xc2\xb7  %.1f / %.1f ps",
                           frac * 100.0, (double)sys.p.t, (double)sys.t_max );
            ImGui::PushStyleColor( ImGuiCol_PlotHistogram, ImVec4( 0.537f, 0.706f, 0.980f, 0.85f ) );
            ImGui::ProgressBar( (float)frac, ImVec2( -1, ImGui::GetFrameHeight() ), overlay );
            ImGui::PopStyleColor();
            // dt is a number a user reads precisely, not a progress indicator.
            ImGui::Text( "dt = %.4e ps", (double)sys.p.dt );
        }

        ImGui::TableSetColumnIndex( 1 );
        if ( (int)dt_history_.size() >= 2 ) {
            const std::vector<float> dtv( dt_history_.begin(), dt_history_.end() );
            ImDrawList*  dl    = ImGui::GetWindowDrawList();
            const ImVec2 p0    = ImGui::GetCursorScreenPos();
            const float  col_w = ImGui::GetContentRegionAvail().x;
            // Bar height + the dt line below it, so the plot mirrors the left column.
            const float  col_h = ImGui::GetFrameHeight() + ImGui::GetTextLineHeightWithSpacing();
            const ImVec2 p1( p0.x + col_w, p0.y + col_h );
            char overlay[32];
            std::snprintf( overlay, sizeof( overlay ), "dt=%.2e", dtv.back() );
            drawMiniHistPlot( dl, p0, p1, dtv.data(), (int)dtv.size(),
                              IM_COL32( 137, 224, 180, 220 ), overlay );
            ImGui::Dummy( ImVec2( col_w, col_h ) );
        }

        ImGui::EndTable();
    }

    if ( elapsed > 0.0 ) {
        rate_history_.push_back( { sim_t, elapsed, iter } );
        trimFront( rate_history_, kRateHistMax );
    }

    // ms per iteration over the rolling window (falls back to the run average
    // until two samples exist).
    double ms_per_it = ( elapsed > 0.0 && iter > 0 ) ? elapsed * 1000.0 / (double)iter : -1.0;
    if ( rate_history_.size() >= 2 ) {
        const auto&  oldest  = rate_history_.front();
        const auto&  newest  = rate_history_.back();
        const double d_wall  = newest.elapsed - oldest.elapsed;
        const double d_iters = (double)( newest.iterations - oldest.iterations );
        if ( d_wall > 1e-9 && d_iters > 0.0 )
            ms_per_it = d_wall * 1000.0 / d_iters;
    }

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

    if ( ImGui::BeginTable( "##ctrl_rates", 2, ImGuiTableFlags_SizingStretchProp ) ) {
        const auto row = [&]( const char* label, const char* tip, const std::string& value ) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 );
            ImGui::TextDisabled( "%s", label );
            if ( tip ) attachTooltip( "%s", tip );
            ImGui::TableSetColumnIndex( 1 );
            const float tw    = ImGui::CalcTextSize( value.c_str() ).x;
            const float avail = ImGui::GetContentRegionAvail().x;
            ImGui::SetCursorPosX( ImGui::GetCursorPosX() + std::max( 0.f, avail - tw ) );
            ImGui::TextUnformatted( value.c_str() );
        };

        char buf[32];
        std::snprintf( buf, sizeof( buf ), "%zu", iter );
        row( "iter", "Total solver iterations completed.", buf );

        std::snprintf( buf, sizeof( buf ),
                       elapsed > 0.0 ? "%.1f" : "--", elapsed > 0.0 ? sim_t / elapsed : 0.0 );
        row( "ps/s", "Simulated picoseconds per wall-clock second", buf );

        std::snprintf( buf, sizeof( buf ),
                       elapsed > 0.0 ? "%.0f" : "--", elapsed > 0.0 ? (double)iter / elapsed : 0.0 );
        row( "it/s", "Solver iterations per second", buf );

        std::snprintf( buf, sizeof( buf ),
                       ms_per_it >= 0.0 ? "%.3f" : "--", ms_per_it >= 0.0 ? ms_per_it : 0.0 );
        row( "ms/it", "Milliseconds per iteration", buf );

        std::snprintf( buf, sizeof( buf ), "%d", ctx.window.fps );
        row( "FPS", "GUI frames per second", buf );

        std::string eta_str = "--";
        if ( eta_s >= 0.0 ) {
            const int h = (int)eta_s / 3600;
            const int m = ( (int)eta_s % 3600 ) / 60;
            const int s = (int)eta_s % 60;
            char ebuf[32];
            if ( h > 0 )
                std::snprintf( ebuf, sizeof( ebuf ), "%dh %02dm", h, m );
            else if ( m > 0 )
                std::snprintf( ebuf, sizeof( ebuf ), "%dm %02ds", m, s );
            else
                std::snprintf( ebuf, sizeof( ebuf ), "%ds", s );
            eta_str = ebuf;
        }
        row( "ETA", "Estimated wall-clock time to t_max at the current rate", eta_str );

        ImGui::EndTable();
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

// The output cadence (--output every) controls how often the solver thread
// downloads matrix data / caches scalars / samples analysis; the manual "Save
// matrices now" verb writes the current device matrices once.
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

    // Output cadences. The global cadence is the default for every channel; each
    // channel can be overridden independently. All pickers live here.
    {
        PHOENIX::Cadence tmp = sys.output_schedule.global;
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Output every (all)" );
        ImGui::SameLine();
        if ( cadenceEditor( "outputcad", tmp, false ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            sys.output_schedule.global = tmp;
            ctx.solver_ctl.markParametersDirty();
        }
        attachTooltip( "Global output-cycle cadence: the default for every channel below.\n"
                       "it = iterations, ps = simulation time, s = wall-clock seconds (default 0.5 s)." );
    }

    // One row per channel: [x] override -> cadence editor. Unchecked = inherit
    // the global cadence.
    const auto channel_row = [&]( const char* label, const char* id, PHOENIX::OutputChannel ch ) {
        PHOENIX::Cadence eff = sys.output_schedule.effective( ch );
        bool overridden = sys.output_schedule.isOverridden( ch );
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( label );
        ImGui::SameLine();
        if ( ImGui::Checkbox( ( std::string( "##ovr" ) + id ).c_str(), &overridden ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            if ( overridden )
                sys.output_schedule.set( ch, eff );
            else
                sys.output_schedule.clear( ch );
            ctx.solver_ctl.markParametersDirty();
        }
        attachTooltip( "Tick to override this channel; untick to inherit the global cadence." );
        ImGui::SameLine();
        bool changed = false;
        if ( !overridden ) ImGui::BeginDisabled();
        changed = cadenceEditor( id, eff, false );
        if ( !overridden ) ImGui::EndDisabled();
        if ( changed && overridden ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            sys.output_schedule.set( ch, eff );
            ctx.solver_ctl.markParametersDirty();
        }
    };
    channel_row( "GUI every",     "cadgui",  PHOENIX::OutputChannel::Gui );
    channel_row( "Points every",  "cadpts",  PHOENIX::OutputChannel::Points );
    channel_row( "Cuts every",    "cadcut",  PHOENIX::OutputChannel::Cuts );
    channel_row( "Stats every",   "cadstat", PHOENIX::OutputChannel::Stats );
    channel_row( "History every", "cadhist", PHOENIX::OutputChannel::History );

    // FFT filter cadence (off by default; the checkbox enables/disables it).
    {
        PHOENIX::Cadence tmp = sys.fft_cadence;
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "FFT every" );
        ImGui::SameLine();
        if ( cadenceEditor( "fftcad", tmp, true ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            sys.fft_cadence = tmp;
            ctx.solver_ctl.markParametersDirty();
        }
        attachTooltip( "FFT mask filter cadence. Off by default; tick to apply the filter at the given cadence." );
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
