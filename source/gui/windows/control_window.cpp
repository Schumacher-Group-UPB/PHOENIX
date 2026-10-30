#ifdef SFML_RENDER

#include "gui/windows/control_window.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <optional>
#include <string>
#include <variant>
#include <vector>
#include "imgui.h"
#include "imspinner.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/render_window.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/mini_plot.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Pick a time unit so the displayed magnitude is at least 1.
 *
 * Returns the unit name and writes the ps→unit multiplier into @p scale (so the
 * display value is `ps * scale`). Never yields a leading "0.": the unit steps
 * down (s → ms → µs → ns → ps → fs) until the magnitude reaches 1.
 */
const char* timeUnitFor( double ps, double& scale ) {
    const double a = std::fabs( ps );
    if ( a >= 1e12 ) { scale = 1e-12; return "s"; }
    if ( a >= 1e9 )  { scale = 1e-9;  return "ms"; }
    if ( a >= 1e6 )  { scale = 1e-6;  return "\xC2\xB5s"; }
    if ( a >= 1e3 )  { scale = 1e-3;  return "ns"; }
    if ( a >= 1.0 )  { scale = 1.0;   return "ps"; }
    scale = 1e3;     return "fs";
}

/**
 * @brief Format @p ps with its auto-scaled unit as a fixed-width "abc.xyz"
 * field: always 3 decimals, and the integer part space-padded (never
 * zero-padded) to 3 digits. The constant width is what stops the readout
 * flickering as the value grows. Examples: "  5.123ps", " 12.345ps", "123.456ps".
 */
void formatTime( double ps, char* out, size_t n ) {
    double      scale = 1.0;
    const char* unit  = timeUnitFor( ps, scale );
    // 3 integer digits + '.' + 3 decimals == 7 chars, leading spaces for short
    // magnitudes. The unit-selection keeps the magnitude below 1000.
    std::snprintf( out, n, "%7.3f%s", ps * scale, unit );
}

/**
 * @brief Like formatTime() but with no leading padding and trailing zeros
 * stripped ("10ns", "1.5ns"). Used for a value that does not change (e.g. t_max),
 * where a fixed width is unnecessary.
 */
void formatTimeTrim( double ps, char* out, size_t n ) {
    double      scale = 1.0;
    const char* unit  = timeUnitFor( ps, scale );
    char        num[32];
    std::snprintf( num, sizeof( num ), "%.3f", ps * scale );
    std::string s( num );
    if ( s.find( '.' ) != std::string::npos ) {
        while ( !s.empty() && s.back() == '0' ) s.pop_back();
        if ( !s.empty() && s.back() == '.' ) s.pop_back();
    }
    std::snprintf( out, n, "%s%s", s.c_str(), unit );
}

} // namespace

void ControlWindow::render( GuiContext& ctx ) {
    ImGui::SetNextWindowSize( ImVec2( 420, 620 ), ImGuiCond_FirstUseEver );
    // Keep the multi-column cards legible: below this the stat grid and the
    // side-by-side progress cards would crush.
    ImGui::SetNextWindowSizeConstraints( ImVec2( 360, 200 ), ImVec2( 10000, 10000 ) );
    ImGui::SetNextWindowPos( ImVec2( 10, 10 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Control##ctrl", nullptr );

    // Run control: spinner, live state, resume/pause and stop, in one card.
    sectionCardBegin( "##run_card" );
    renderRunButtons( ctx );
    sectionCardEnd();

    // Progress: the live time/rate readout, in a collapsible card.
    sectionCardBegin( "##progress_card" );
    {
        const SectionHeaderResult hdr = collapsibleSection( "progress", "Progress", progress_open_ );
        progress_open_                = hdr.open;
        if ( hdr.open ) renderSimulationStats( ctx );
    }
    sectionCardEnd();

    // Output: cadence editors in a collapsible card; the manual-save verb lives
    // in the card's header, so it stays reachable while the body is collapsed.
    sectionCardBegin( "##output_card" );
    const SectionHeaderResult out_hdr =
        collapsibleSection( "output", "Output", output_open_, ICON_DOWNLOAD "  Save matrices now",
                            "Write every output matrix once, right now, with a \"_manual\" suffix.",
                            ctx.hasSolver() );
    output_open_ = out_hdr.open;
    renderOutput( ctx, out_hdr.action_clicked, out_hdr.open );
    sectionCardEnd();

    // Results: retained-memory readout, only while panels hold data.
    if ( ctx.panels.retainedResultBytes() > 0 ) {
        sectionCardBegin( "##results_card" );
        const SectionHeaderResult hdr = collapsibleSection( "results", "Results", results_open_ );
        results_open_                 = hdr.open;
        if ( hdr.open ) renderRetainedMemory( ctx );
        sectionCardEnd();
    }

    endWindow();
}

// One row: [spinner] [state title + hint] [resume/pause] [stop]. The spinner is
// ALWAYS drawn — fast and white while the solver steps, slow and amber while it
// is parked — so the row's geometry never changes with the run state and nothing
// can shift. The two-line state block names what the solver is doing and what
// Space will do next; the buttons keep their semantic colours (green Pause while
// running, amber Resume while paused).
void ControlWindow::renderRunButtons( GuiContext& ctx ) {
    const bool paused  = ctx.solver_ctl.paused();
    const bool live    = ctx.hasSolver();
    const bool running = live && !paused;

    const ImGuiStyle& st     = ImGui::GetStyle();
    const float       frame_h = ImGui::GetFrameHeight();
    const float       spacing = st.ItemSpacing.x;
    const ImVec2      p       = ImGui::GetCursorScreenPos();
    const float       avail   = ImGui::GetContentRegionAvail().x;

    // Fixed-width buttons anchored to the right: [Resume/Pause] [Stop].
    const float stop_w =
        ImGui::CalcTextSize( ICON_SQUARE "  Stop" ).x + 2.f * st.FramePadding.x;
    const float resume_w = std::min( 170.f, avail * 0.42f );
    const float stop_x   = p.x + avail - stop_w;
    const float resume_x = stop_x - spacing - resume_w;

    // The spinner: its own slot at the head of the row. Positioned with explicit
    // screen coordinates rather than SameLine() — SameLine() would anchor the
    // following block to the spinner item's (shorter) line box.
    constexpr float kSpinR = 7.f;
    const float     spin_w = 2.f * kSpinR;

    // SpinnerDots centres its ring on pos + (radius, radius + FramePadding.y),
    // so the vertical offset has to subtract that padding as well to land the
    // ring on the buttons' centre line.
    ImGui::SetCursorScreenPos(
        ImVec2( p.x, p.y + frame_h * 0.5f - kSpinR - st.FramePadding.y ) );
    // Phase advance and colour are the whole state readout: brisk white while
    // stepping, a slow amber idle while paused or stopped.
    spinner_nextdot_ -= running ? 0.07f : 0.010f;
    const ImColor spin_col = running ? ImColor( Theme::text() )
                             : live  ? ImColor( Theme::warning() )
                                     : ImColor( Theme::withAlpha( Theme::textDim(), 0.8f ) );

    // Integrate the rotation phase, then pass the speed that makes SpinnerDots'
    // own `GetTime() * speed` land on it. Rotating the rate instead of the phase
    // would jump the ring the moment the run state flips.
    spinner_phase_ += ImGui::GetIO().DeltaTime * ( running ? 2.f : 0.35f );
    const double now   = ImGui::GetTime();
    const float  speed = ( now > 1e-4 ) ? (float)( spinner_phase_ / now ) : 0.f;
    ImSpinner::SpinnerDots( "##run_spinner", &spinner_nextdot_, kSpinR, 2.f, spin_col, speed, 8 );

    // State label between the spinner and the buttons, plus a thin divider.
    {
        const char*  title = running ? "Running" : live ? "Paused" : "Idle";
        const ImVec2 tsz   = ImGui::CalcTextSize( title );
        const float  bx    = p.x + spin_w + spacing + 2.f;
        const float  by    = p.y + ( frame_h - tsz.y ) * 0.5f;
        ImDrawList*  dl    = ImGui::GetWindowDrawList();
        const ImU32  tc    = ImGui::GetColorU32( live ? Theme::text() : Theme::textDim() );
        dl->AddText( ImVec2( bx, by ), tc, title );
        dl->AddText( ImVec2( bx + 0.6f, by ), tc, title ); // fake-bold pass

        const float div_x = resume_x - spacing * 0.5f;
        if ( div_x > bx + tsz.x + 10.f )
            dl->AddLine( ImVec2( div_x, p.y + 3.f ), ImVec2( div_x, p.y + frame_h - 3.f ),
                         ImGui::GetColorU32( Theme::withAlpha( Theme::border(), 0.8f ) ), 1.f );
    }

    // Primary toggle: colour carries the state. Styled by hand rather than via
    // accentButton so the icon, action label and "Space" hint share the frame.
    const ImVec4 base = !live    ? Theme::textDim()
                        : running ? Theme::success()
                                  : Theme::warning();
    const ImVec4 hovered = Theme::shade( base, 1.25f );
    const ImVec4 active  = Theme::shade( base, 0.82f );
    ImGui::SetCursorScreenPos( ImVec2( resume_x, p.y ) );
    ImGui::PushStyleColor( ImGuiCol_Button, base );
    ImGui::PushStyleColor( ImGuiCol_ButtonHovered, hovered );
    ImGui::PushStyleColor( ImGuiCol_ButtonActive, active );
    {
        ScopedDisabled lock( !live );
        // Button id stays "##ctrl"; the label is drawn by hand so the icon and
        // the dim "Space" shortcut hint can share the same frame.
        if ( ImGui::Button( "##ctrl", ImVec2( resume_w, 0 ) ) )
            ctx.solver_ctl.togglePaused();
    }
    ImGui::PopStyleColor( 3 );
    attachTooltip( paused ? "Resume stepping the solver." : "Park the solver between iterations." );

    {
        const ImVec2 mn = ImGui::GetItemRectMin(), mx = ImGui::GetItemRectMax();
        const float  cy = mn.y + ( mx.y - mn.y ) * 0.5f;
        ImDrawList*  dl = ImGui::GetWindowDrawList();
        const ImU32  txt = ImGui::GetColorU32( live ? Theme::contrastOn( base ) : Theme::textDim() );

        // Leading icon + action label, centred in the space left of the hint so
        // the two never overlap.
        const char*  icon   = running ? ICON_PAUSE : ICON_PLAY;
        const char*  action = running ? "Pause" : "Resume";
        const ImVec2 is     = ImGui::CalcTextSize( icon );
        const ImVec2 as     = ImGui::CalcTextSize( action );
        const char*  hint   = "Space";
        const ImVec2 hs     = ImGui::CalcTextSize( hint );
        const float  gap    = 8.f;
        const float  hint_w = hs.x + 16.f;
        const float  region = ( mx.x - mn.x ) - hint_w;
        const float  block  = is.x + gap + as.x;
        const float  start  = mn.x + std::max( 8.f, ( region - block ) * 0.5f );
        dl->AddText( ImVec2( start, cy - is.y * 0.5f ), txt, icon );
        dl->AddText( ImVec2( start + is.x + gap, cy - as.y * 0.5f ), txt, action );

        // Dim "Space" shortcut hint, right-aligned inside the button (the key
        // binding itself lives in gui_app.cpp, untouched).
        dl->AddText( ImVec2( mx.x - hs.x - 10.f, cy - hs.y * 0.5f ),
                     ImGui::GetColorU32( live ? Theme::withAlpha( Theme::contrastOn( base ), 0.45f )
                                              : Theme::withAlpha( Theme::textDim(), 0.30f ) ),
                     hint );
    }

    // Stop: end the run, keep everything it produced. Only a REQUEST is raised
    // here. The teardown freezes every panel, detaches the matrix registry and
    // destroys the solver — none of which may happen mid-frame, with this and
    // every other window still rendering against exactly those objects. GuiApp
    // consumes the flag at a frame boundary, the same deferral the layout
    // save/load requests use.
    ImGui::SetCursorScreenPos( ImVec2( stop_x, p.y ) );
    {
        ScopedDisabled lock( !live );
        if ( dangerButton( ICON_SQUARE "  Stop##ctrl", ImVec2( stop_w, 0 ) ) )
            ctx.pending_stop = true;
    }
    attachTooltip( "End the run: finalize output, then destroy the solver.\n"
                   "Panels, plots, tracked points/cuts and snapshots are kept as results.\n"
                   "The window stays open." );

    // Advance the layout below the row (the buttons were placed by hand).
    ImGui::SetCursorScreenPos( ImVec2( p.x, p.y + frame_h ) );
    ImGui::Dummy( ImVec2( 0.f, 0.f ) );
}

void ControlWindow::renderSimulationStats( GuiContext& ctx ) {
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

    const double frac = ( sys.t_max > 0.0 ) ? (double)sys.p.t / sys.t_max : 0.0;

    // Progress pair: [% + t/t_max + bar] | [dt caption + mini-plot]. Both cards
    // get the same fixed height so their boxes line up.
    const float cap_h    = ImGui::GetTextLineHeight();
    const float plot_h   = 40.f;
    const float pair_pad = 10.f;
    const float pair_h   = cap_h + 6.f + plot_h + 2.f * pair_pad;

    if ( ImGui::BeginTable( "##sim_stats", 2, ImGuiTableFlags_SizingStretchProp ) ) {
        // The left (percent/time) card needs the wider share; the plot is fine
        // narrow. Heights are matched via the fixed card height.
        ImGui::TableSetupColumn( "bar",  ImGuiTableColumnFlags_WidthStretch, 1.2f );
        ImGui::TableSetupColumn( "plot", ImGuiTableColumnFlags_WidthStretch, 1.0f );
        ImGui::TableNextRow();

        ImGui::TableSetColumnIndex( 0 );
        sectionCardBegin( "##prog_left", 12.f, pair_pad, pair_h );
        {
            char pct[16];
            std::snprintf( pct, sizeof( pct ), "%.0f%%", frac * 100.0 );
            // A (current time) is fixed-width "abc.xyz"; B (t_max, constant) drops
            // trailing zeros: e.g. "  5.123ps / 10ns".
            char tstr[32], tmaxstr[32], pair[80];
            formatTime( (double)sys.p.t, tstr, sizeof( tstr ) );
            formatTimeTrim( (double)sys.t_max, tmaxstr, sizeof( tmaxstr ) );
            std::snprintf( pair, sizeof( pair ), "%s / %s", tstr, tmaxstr );

            ImDrawList*  dl        = ImGui::GetWindowDrawList();
            const ImVec2 top       = ImGui::GetCursorScreenPos();
            const float  bar_w     = ImGui::GetContentRegionAvail().x;
            const float  content_h = ImGui::GetContentRegionAvail().y;

            // Centre the header + bar block in the (tall) card.
            const float bar_h = 20.f;
            const float gap   = 14.f;
            const float block = cap_h + gap + bar_h;
            const float y0    = top.y + std::max( 0.f, ( content_h - block ) * 0.5f );

            // Header row: percent | t / t_max
            const ImU32 text_col = ImGui::GetColorU32( Theme::text() );
            dl->AddText( ImVec2( top.x, y0 ), text_col, pct );
            const float sep_x = top.x + ImGui::CalcTextSize( pct ).x + 12.f;
            dl->AddLine( ImVec2( sep_x, y0 + 2.f ), ImVec2( sep_x, y0 + cap_h - 2.f ),
                         ImGui::GetColorU32( Theme::border() ), 1.f );
            dl->AddText( ImVec2( sep_x + 12.f, y0 ), text_col, pair );

            // Bar: rounded track, faint milestone ticks, gradient fill.
            const float  bar_y = y0 + cap_h + gap;
            const float  r     = bar_h * 0.5f;
            const ImVec2 b0( top.x, bar_y );
            const ImVec2 b1( top.x + bar_w, bar_y + bar_h );

            dl->AddRectFilled( b0, b1,
                               ImGui::GetColorU32( Theme::withAlpha( Theme::chipOff(), 0.85f ) ), r );
            for ( float m = 0.25f; m < 0.99f; m += 0.25f ) {
                const float tx = top.x + bar_w * m;
                dl->AddLine( ImVec2( tx, bar_y + 4.f ), ImVec2( tx, bar_y + bar_h - 4.f ),
                             ImGui::GetColorU32( Theme::withAlpha( Theme::border(), 0.55f ) ), 1.f );
            }

            const float fill_frac = std::clamp( (float)frac, 0.f, 1.f );
            const float fill_w    = bar_w * fill_frac;
            if ( fill_w > 1.f ) {
                const ImU32 cL = ImGui::GetColorU32( Theme::accentDeep() );
                const ImU32 cR = ImGui::GetColorU32( Theme::accentBright() );
                dl->AddRectFilled( b0, ImVec2( top.x + fill_w, bar_y + bar_h ), cL, r,
                                   ImDrawFlags_RoundCornersLeft );
                if ( fill_w > r )
                    dl->AddRectFilledMultiColor( ImVec2( top.x + r, bar_y ),
                                                 ImVec2( top.x + fill_w, bar_y + bar_h ), cL, cR, cR,
                                                 cL );
            }
        }
        sectionCardEnd();

        ImGui::TableSetColumnIndex( 1 );
        sectionCardBegin( "##prog_right", 12.f, pair_pad, pair_h );
        {
            const ImVec2 top   = ImGui::GetCursorScreenPos();
            const float  col_w = ImGui::GetContentRegionAvail().x;

            // Auto-scaled dt with its unit inline: "Δt = 31.407fs" or "Δt = 1.5ps"
            // (fs/ps/ns/µs/ms/s, never a leading "0.", at most 3 decimals).
            char dtbuf[32], cap[64];
            formatTime( (double)sys.p.dt, dtbuf, sizeof( dtbuf ) );
            std::snprintf( cap, sizeof( cap ), "\xCE\x94t = %s", dtbuf );

            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddText( top, ImGui::GetColorU32( Theme::text() ), cap );

            const ImVec2 plot0( top.x, top.y + cap_h + 6.f );
            if ( (int)dt_history_.size() >= 2 ) {
                const std::vector<float> dtv( dt_history_.begin(), dt_history_.end() );
                drawMiniHistPlot( dl, plot0, ImVec2( plot0.x + col_w, plot0.y + plot_h ),
                                  dtv.data(), (int)dtv.size(),
                                  ImGui::GetColorU32( Theme::withAlpha( Theme::success(), 0.86f ) ),
                                  nullptr );
            }
            ImGui::SetCursorScreenPos( plot0 );
            ImGui::Dummy( ImVec2( col_w, plot_h ) );
        }
        sectionCardEnd();

        ImGui::EndTable();
    }

    // Stats grid: two label/value groups sharing horizontal row rules and a
    // rounded card, with a hand-drawn divider down the centre.
    ImGui::Spacing();
    sectionCardBegin( "##stats_card", 12.f, 10.f );
    {
        const ImVec2 grid_top = ImGui::GetCursorScreenPos();
        float        center_x = 0.f;
        if ( ImGui::BeginTable( "##ctrl_rates", 4,
                                ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_BordersInnerH |
                                    ImGuiTableFlags_PadOuterX ) ) {
            ImGui::TableSetupColumn( "l0", ImGuiTableColumnFlags_WidthStretch, 1.0f );
            ImGui::TableSetupColumn( "v0", ImGuiTableColumnFlags_WidthStretch, 0.9f );
            ImGui::TableSetupColumn( "l1", ImGuiTableColumnFlags_WidthStretch, 1.0f );
            ImGui::TableSetupColumn( "v1", ImGuiTableColumnFlags_WidthStretch, 0.9f );

            const auto cell = [&]( int col, const char* label, const std::string& value,
                                   const char* tip ) {
                ImGui::TableSetColumnIndex( col );
                // Left edge of the second group's label column == the centre boundary.
                if ( col == 2 && center_x == 0.f ) center_x = ImGui::GetCursorScreenPos().x;
                ImGui::AlignTextToFramePadding();
                ImGui::TextDisabled( "%s", label );
                if ( tip ) attachTooltip( "%s", tip );
                ImGui::TableSetColumnIndex( col + 1 );
                ImGui::AlignTextToFramePadding();
                const float tw    = ImGui::CalcTextSize( value.c_str() ).x;
                const float avail = ImGui::GetContentRegionAvail().x;
                ImGui::SetCursorPosX( ImGui::GetCursorPosX() + std::max( 0.f, avail - tw ) );
                ImGui::TextUnformatted( value.c_str() );
            };

            char buf[32];

            std::snprintf( buf, sizeof( buf ), "%zu", iter );
            ImGui::TableNextRow();
            cell( 0, "iter", buf, "Total solver iterations completed." );
            std::snprintf( buf, sizeof( buf ), ms_per_it >= 0.0 ? "%.3f" : "--",
                           ms_per_it >= 0.0 ? ms_per_it : 0.0 );
            cell( 2, "ms/it", buf, "Milliseconds per iteration" );

            std::snprintf( buf, sizeof( buf ), elapsed > 0.0 ? "%.1f" : "--",
                           elapsed > 0.0 ? sim_t / elapsed : 0.0 );
            ImGui::TableNextRow();
            cell( 0, "ps/s", buf, "Simulated picoseconds per wall-clock second" );
            std::snprintf( buf, sizeof( buf ), "%d", ctx.window.fps );
            cell( 2, "FPS", buf, "GUI frames per second" );

            std::snprintf( buf, sizeof( buf ), elapsed > 0.0 ? "%.0f" : "--",
                           elapsed > 0.0 ? (double)iter / elapsed : 0.0 );
            ImGui::TableNextRow();
            cell( 0, "it/s", buf, "Solver iterations per second" );
            cell( 2, "ETA", eta_str, "Estimated wall-clock time to t_max at the current rate" );

            ImGui::EndTable();
        }

        if ( center_x > 0.f ) {
            const float bot = ImGui::GetCursorScreenPos().y - ImGui::GetStyle().ItemSpacing.y;
            ImGui::GetWindowDrawList()->AddLine(
                ImVec2( center_x - ImGui::GetStyle().CellPadding.x, grid_top.y ),
                ImVec2( center_x - ImGui::GetStyle().CellPadding.x, bot ),
                ImGui::GetColorU32( Theme::withAlpha( Theme::border(), 0.9f ) ), 1.f );
        }
    }
    sectionCardEnd();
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

    ImGui::Text( "%.1f MB retained in %d result panel%s",
                 (double)bytes / ( 1024.0 * 1024.0 ), result_panels,
                 result_panels == 1 ? "" : "s" );
    attachTooltip( "Result panels keep the raw matrix values of the run they froze,\n"
                   "which is what lets them keep switching display mode and colormap.\n"
                   "Closing a result panel releases its share." );
}

// The output cadence (--output every) controls how often the solver thread
// downloads matrix data / caches scalars / samples analysis; the manual "Save
// matrices now" verb (raised by this card's header) writes the current device
// matrices once.
void ControlWindow::renderOutput( GuiContext& ctx, bool save_clicked, bool open ) {
    auto& sys = ctx.system();

    // outputMatrices writes the shared device_data_full staging buffer that the
    // solver thread also uses — must run with the solver parked. The header
    // button is disabled without a solver (the matrices are device-owned and do
    // not exist yet), so a raised flag implies one is live.
    if ( save_clicked ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        ctx.solver().outputMatrices( 0, sys.p.N_c, 0, sys.p.N_r, 1, 1, "_manual" );
    }

    if ( !open ) return;

    auto& sched = sys.output_schedule;

    // Label column width: the widest label plus symmetric padding. The table
    // owns the columns, so every value field and unit picker lines up exactly
    // regardless of label length and no label can be overlapped by its field.
    const char* kCadenceLabels[] = { "Output every", "GUI every",   "Points every",
                                     "Cuts every",   "Stats every", "History every",
                                     "FFT every" };
    float max_label = 0.f;
    for ( const char* l : kCadenceLabels )
        max_label = std::max( max_label, ImGui::CalcTextSize( l ).x );
    const float label_col = max_label + 2.f * ImGui::GetStyle().ItemSpacing.x;

    sectionCardBegin( "##cadence_card", 12.f, 10.f );
    // Extent of the list, for the double rule under the channel rows.
    const ImVec2           tbl_p0 = ImGui::GetCursorScreenPos();
    const float            tbl_w  = ImGui::GetContentRegionAvail().x;
    const ImGuiTableFlags cadence_flags = ImGuiTableFlags_SizingFixedFit |
                                          ImGuiTableFlags_NoPadOuterX |
                                          ImGuiTableFlags_BordersInnerH;
    if ( ImGui::BeginTable( "##cadence_tbl", 2, cadence_flags ) ) {
        ImGui::TableSetupColumn( "label",  ImGuiTableColumnFlags_WidthFixed, label_col );
        ImGui::TableSetupColumn( "editor", ImGuiTableColumnFlags_WidthStretch );

        // The label cell; the caller then selects column 1 for the editor.
        const auto label_cell = [&]( const char* text ) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 );
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted( text );
        };

        // Global cadence: the default for every channel below. Never tinted and
        // never auto-arms a channel override.
        label_cell( "Output every" );
        attachTooltip( "Global output-cycle cadence: the default for every channel below.\n"
                       "it = iterations, ps = simulation time, s = wall-clock seconds (default 0.5 s)." );
        ImGui::TableSetColumnIndex( 1 );
        {
            const CadenceEdit e = cadenceEditor( "outputcad", sched.global, false, sys.p.dt );
            if ( e.changed ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                sched.global = e.value;
                ctx.solver_ctl.markParametersDirty();
            }
        }

        // One row per channel. There is no override checkbox: editing a channel's
        // field arms its override automatically (the accent frame border shows it
        // is active); right-click the field to return to the global cadence.
        const auto channel_row = [&]( const char* label, const char* id, PHOENIX::OutputChannel ch ) {
            const std::size_t ci     = static_cast<std::size_t>( static_cast<int>( ch ) );
            const std::string ctx_id = std::string( "##ctx" ) + id;

            // While inheriting, mirror the global so the field shows the effective
            // cadence and a drag starts from it. The solver reads effective(), so
            // this staging write never changes behaviour.
            if ( !sched.overridden[ci] ) sched.channel[ci] = sched.global;

            label_cell( label );
            attachTooltip( sched.isOverridden( ch )
                           ? "Overridden cadence. Edit to change it; right-click to inherit the global cadence again."
                           : "Inherits the global cadence. Drag or edit the field to override it." );
            ImGui::TableSetColumnIndex( 1 );
            const CadenceEdit e = cadenceEditor( id, sched.channel[ci], sched.overridden[ci], sys.p.dt );

            if ( e.activated && !sched.overridden[ci] ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                sched.overridden[ci] = true;
                ctx.solver_ctl.markParametersDirty();
            }
            if ( e.changed ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                sched.channel[ci]    = e.value;
                sched.overridden[ci] = true;
                ctx.solver_ctl.markParametersDirty();
            }
            if ( ImGui::BeginPopupContextItem( ctx_id.c_str() ) ) {
                if ( ImGui::MenuItem( "Inherit global cadence", nullptr, false, sched.overridden[ci] ) ) {
                    ScopedSolverPause pause( ctx.solver_ctl );
                    sched.clear( ch );
                    ctx.solver_ctl.markParametersDirty();
                }
                ImGui::EndPopup();
            }
        };
        channel_row( "GUI every",     "cadgui",  PHOENIX::OutputChannel::Gui );
        channel_row( "Points every",  "cadpts",  PHOENIX::OutputChannel::Points );
        channel_row( "Cuts every",    "cadcut",  PHOENIX::OutputChannel::Cuts );
        channel_row( "Stats every",   "cadstat", PHOENIX::OutputChannel::Stats );
        channel_row( "History every", "cadhist", PHOENIX::OutputChannel::History );

        // FFT filter cadence, set apart from the channel rows by a double rule.
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex( 0 );
        const float fft_row_y = ImGui::GetCursorScreenPos().y - ImGui::GetStyle().CellPadding.y;
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "FFT every" );
        ImGui::TableSetColumnIndex( 1 );
        {
            const CadenceEdit e = cadenceEditor( "fftcad", sys.fft_cadence, false, sys.p.dt );
            if ( e.changed ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                sys.fft_cadence = e.value;
                ctx.solver_ctl.markParametersDirty();
            }
        }

        ImGui::EndTable();

        // Second line of the double separator (the first is the table's inner H
        // border at fft_row_y).
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2( tbl_p0.x, fft_row_y - 4.f ), ImVec2( tbl_p0.x + tbl_w, fft_row_y - 4.f ),
            ImGui::GetColorU32( Theme::withAlpha( Theme::border(), 0.9f ) ), 1.f );
    }

    // The FFT on/off switch sits under the cadence rows, with a title/subtitle so
    // its meaning is explicit.
    ImGui::Spacing();
    {
        bool enabled = sys.fft_cadence.enabled;
        if ( switchControlTitled( "##fftenable", enabled, "Turn on FFT",
                                  "Enable FFT output using the frequency above.",
                                  "FFT mask filter on/off. Off by default; enable to apply the filter at the given cadence." ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            sys.fft_cadence.enabled = enabled;
            ctx.solver_ctl.markParametersDirty();
        }
    }
    sectionCardEnd();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
