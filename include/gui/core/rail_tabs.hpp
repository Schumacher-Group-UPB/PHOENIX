#pragma once

#ifdef SFML_RENDER

/**
 * @file rail_tabs.hpp
 * @brief The tabs of the left icon rail: one table drives the rail, the Properties window and the screenshot aliases.
 */

#include "gui/core/icons.hpp"

namespace PHOENIX::Gui {

/**
 * @brief The rail tabs, in rail order. The value is the tab index of the Properties window (and of its screenshot tabs).
 */
enum class RailTab : int {
    Run,          ///< Launch, run state, progress, statistics, processing.
    System,       ///< System picker and workspace.
    Grid,         ///< Grid size and boundaries.
    InitialState, ///< Random initialisation and initial-state envelopes.
    Sources,      ///< Pump / potential envelopes.
    TimeSolver,   ///< Duration, timestep, solver.
    Output,       ///< Output phases and processing channels.
    Hardware,     ///< Backend, precision, device.
    Analysis,     ///< Trackers and analysis editors.
    Data,         ///< Project import/export and snapshots.
    Developer,    ///< JIT, autotune, debug, structural staging, widget gallery.
    Count,
};

constexpr int kRailTabCount = static_cast<int>( RailTab::Count ); ///< Number of rail tabs.

/**
 * @brief Display data of one rail tab.
 */
struct RailTabInfo {
    const char* label;   ///< Tab title (also the Properties tab label and the tooltip title).
    const char* icon;    ///< Semantic icon of the tab.
    const char* tooltip; ///< One-line description for the rail tooltip.
};

/**
 * @brief Display data of a rail tab.
 * @param[in] tab [RailTab] Tab to describe.
 * @return [const RailTabInfo&] Label, icon and tooltip.
 */
inline const RailTabInfo& railTabInfo( RailTab tab ) {
    static const RailTabInfo kInfo[kRailTabCount] = {
        { "Run", Icon::kRun, "Launch, progress and statistics" },
        { "System", Icon::kSystem, "System and workspace" },
        { "Grid", Icon::kGrid, "Grid size and boundaries" },
        { "Initial state", Icon::kInitialState, "Random noise and initial-state envelopes" },
        { "Sources", Icon::kSources, "Pump and potential envelopes" },
        { "Time & solver", Icon::kTimeSolver, "Duration, timestep and solver" },
        { "Output", Icon::kOutput, "Output phases and processing channels" },
        { "Hardware", Icon::kHardware, "Backend, precision and device" },
        { "Analysis", Icon::kAnalysis, "Trackers and analysis editors" },
        { "Data", Icon::kData, "Project files and snapshots" },
        { "Developer", Icon::kDeveloper, "Developer tools and widget gallery" },
    };
    return kInfo[static_cast<int>( tab )];
}

}

#endif
