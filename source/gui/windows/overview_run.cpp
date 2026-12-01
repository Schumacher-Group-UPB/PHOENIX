/**
 * @file overview_run.cpp
 * @brief The Overview's Run tab: the hub with run state, key numbers, matrix health, tracker inventory and quick actions.
 */

#ifdef SFML_RENDER

#include "gui/windows/overview_window.hpp"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <string>

#include "imgui.h"
#include "session/simulation_session.hpp"
#include "system/system_parameters.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/tracked_topology.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

RunState runState( const GuiContext& ctx ) {
    if ( ctx.session && ctx.session->diverged() ) return RunState::Diverged;
    if ( !ctx.hasSolver() ) return RunState::Idle;
    return ctx.solver_ctl.paused() ? RunState::Paused : RunState::Running;
}

const char* runStateLabel( RunState state ) {
    switch ( state ) {
        case RunState::Running:  return "Running";
        case RunState::Paused:   return "Paused";
        case RunState::Diverged: return "Diverged";
        case RunState::Idle:     break;
    }
    return "Idle";
}

ImVec4 runStateColor( RunState state ) {
    switch ( state ) {
        case RunState::Running:  return Theme::success();
        case RunState::Paused:   return Theme::warning();
        case RunState::Diverged: return Theme::danger();
        case RunState::Idle:     break;
    }
    return Theme::textDim();
}

namespace {

/**
 * @brief Draws the empty state of the hub while no run is active, plus the divergence report of the last run.
 * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
 */
void renderIdleHub( GuiContext& ctx ) {
    if ( runState( ctx ) == RunState::Diverged ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::danger() );
        ImGui::TextWrapped( "The last run stopped: its state became non-finite." );
        ImGui::PopStyleColor();
        if ( ImGui::Button( "Open Run Summary" ) ) ctx.windows.run_summary.open = true;
        ImGui::Spacing();
    }
    (void)emptyState( ICON_PLAY, "No run is active. Configure and launch one in Setup; live numbers and shortcuts appear here." );
}

}

void OverviewWindow::renderRun( GuiContext& ctx ) {
    if ( !ctx.hasSolver() ) {
        renderIdleHub( ctx );
        return;
    }
    renderRunToolbar( ctx );
    renderRunStatus( ctx );
    renderRunHealth( ctx );
    renderRunTrackers( ctx );
}

void OverviewWindow::renderRunToolbar( GuiContext& ctx ) {
    windowToolbarBegin();
    if ( toolbarButton( ICON_IMAGE, "Snapshot", "Store the current state as a snapshot (S)." ) )
        ctx.shortcuts.snapshot = true;
    toolbarPopover( "open", ICON_LAYER_GROUP, "Open", [&]() {
        auto& w = ctx.windows;
        ImGui::MenuItem( "Time Evolution",  nullptr, &w.tracked_points.open );
        ImGui::MenuItem( "Kymograph",       nullptr, &w.tracked_cuts.open );
        ImGui::MenuItem( "Topology",        nullptr, &w.topology.open );
        ImGui::MenuItem( "Observables",     nullptr, &w.observables.open );
        ImGui::MenuItem( "Mode",            nullptr, &w.mode.open );
        ImGui::Separator();
        ImGui::MenuItem( "Snapshots",       nullptr, &w.snapshots.open );
        ImGui::MenuItem( "History Matrix",  nullptr, &w.history_matrix.open );
        ImGui::MenuItem( "Run Summary",     nullptr, &w.run_summary.open );
    }, ToolbarSide::Left, "Open an analysis or data window." );
    windowToolbarEnd();
}

void OverviewWindow::renderRunStatus( GuiContext& ctx ) {
    const auto&      sys   = ctx.system();
    const RunState   state = runState( ctx );
    const double     t     = ctx.frame.simulation_time;
    const double     t_max = sys.t_max;
    const double     frac  = t_max > 0.0 ? std::clamp( t / t_max, 0.0, 1.0 ) : 0.0;

    ImGui::PushStyleColor( ImGuiCol_Text, runStateColor( state ) );
    ImGui::Text( "%s  %s", ICON_CIRCLE_DOT, runStateLabel( state ) );
    ImGui::PopStyleColor();

    const std::string overlay = formatValue( t, Unit::Kind::Time ) + " / " + formatValue( t_max, Unit::Kind::Time );
    ImGui::PushStyleColor( ImGuiCol_PlotHistogram, Theme::accent() );
    ImGui::ProgressBar( (float)frac, ImVec2( -1.f, 0.f ), overlay.c_str() );
    ImGui::PopStyleColor();
    attachTooltip( "Simulated time against the end time of the run." );

    if ( ghostButton( "Show Control##hub_ctl" ) ) ImGui::SetWindowFocus( "Control##ctrl" );
    attachTooltip( "Rates, ETA and the iteration count live in the Control window." );
}

void OverviewWindow::renderRunHealth( GuiContext& ctx ) {
    sectionHeader( "Matrix health" );
    const int  n       = std::min( (int)ctx.matrix_stats.entries.size(), ctx.matrices.count() );
    bool       any     = false;
    for ( int i = 0; i < n; ++i ) any = any || !ctx.matrix_stats.entries[i].max_abs.empty();
    if ( !any ) {
        ImGui::TextDisabled( "Waiting for the first statistics sample." );
        return;
    }
    if ( !beginDataTable( "##hub_health", { { "Matrix", ImGuiTableColumnFlags_WidthStretch, 1.4f },
                                            { "max |z|", ImGuiTableColumnFlags_WidthStretch, 1.f },
                                            { "mean |z|", ImGuiTableColumnFlags_WidthStretch, 1.f } } ) )
        return;
    for ( int i = 0; i < n; ++i ) {
        const auto& e = ctx.matrix_stats.entries[i];
        if ( e.max_abs.empty() ) continue;
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted( e.label.c_str() );
        ImGui::TableNextColumn();
        ImGui::TextUnformatted( formatValue( e.max_abs.back(), Unit::Kind::Amplitude, false ).c_str() );
        ImGui::TableNextColumn();
        ImGui::TextUnformatted( formatValue( e.mean_abs.back(), Unit::Kind::Amplitude, false ).c_str() );
    }
    endDataTable();
}

void OverviewWindow::renderRunTrackers( GuiContext& ctx ) {
    sectionHeader( "Trackers" );
    auto& w = ctx.windows;
    struct Row {
        const char* label;  ///< inventory row name.
        size_t      count;  ///< number of tracked items.
        bool*       open;   ///< open flag of the window that shows them.
    };
    const Row rows[] = {
        { "Points",   ctx.tracked_points.points.size(),       &w.tracked_points.open },
        { "Cuts",     ctx.tracked_cuts.cuts.size(),           &w.tracked_cuts.open },
        { "Topology", ctx.tracked_topologies.tracks.size(),   &w.topology.open },
    };
    if ( beginDataTable( "##hub_trackers", { { "Kind", ImGuiTableColumnFlags_WidthStretch, 1.f },
                                             { "Tracked", ImGuiTableColumnFlags_WidthFixed, 80.f },
                                             { "", ImGuiTableColumnFlags_WidthFixed, 90.f } } ) ) {
        for ( int i = 0; i < (int)std::size( rows ); ++i ) {
            ImGui::PushID( i );
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted( rows[i].label );
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::Text( "%zu", rows[i].count );
            ImGui::TableNextColumn();
            if ( ImGui::SmallButton( *rows[i].open ? "Hide" : "Open" ) )
                *rows[i].open = !*rows[i].open;
            ImGui::PopID();
        }
        endDataTable();
    }
    if ( rows[0].count + rows[1].count + rows[2].count == 0 )
        ImGui::TextDisabled( "Nothing tracked yet. Right-click a 2D view to track a point." );
}

}

#endif
