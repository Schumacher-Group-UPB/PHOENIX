#include "gui/core/window_dispatch.hpp"

#ifdef SFML_RENDER

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "gui/core/gui_context.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/windows/tracked_cuts.hpp"
#include "gui/windows/tracked_points.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

// Extract the tab labels of a window's TabPage list. buildWindowTable() and the
// window's own tabBar() call the SAME tabs() method, so the screenshot
// candidate list can never drift from what is actually drawn.
std::vector<std::string> tabLabels( const std::vector<TabPage>& pages ) {
    std::vector<std::string> labels;
    labels.reserve( pages.size() );
    for ( const auto& p : pages )
        labels.push_back( p.label );
    return labels;
}

// Dynamic panels are addressed by index, not by reference: a window's render
// may append to the panel vector (e.g. "new view" from a context menu), which
// would invalidate captured references. Indices stay valid because panels are
// only ever removed outside the render loop, in removeClosed().
template <typename Panels, typename Render>
void appendPanels( WindowTable& table, Panels& panels, Render&& render ) {
    for ( size_t i = 0; i < panels.size(); i++ ) {
        table.push_back( { panels[i].title, panels[i].title,
                           [i, render]( GuiContext& c ) { render( c, i ); },
                           &panels[i].open } );
    }
}

} // namespace

WindowTable buildWindowTable( GuiContext& ctx, bool include_other_mode ) {
    WindowTable table;
    auto&       w = ctx.windows;

    // The Setup entry is needed both as the current-mode window and, when
    // include_other_mode is set, as the other mode's window for a screenshot.
    const auto setupEntry = [&]() -> WindowEntry {
        return { "Setup##setup", "Setup", []( GuiContext& c ) { c.windows.setup.render( c ); },
                 nullptr, tabLabels( w.setup.tabs( ctx ) ) };
    };

    // Ids must match each window's beginWindow() id exactly. The lambdas
    // capture nothing (except tab/setup lambdas) and reach everything through
    // their GuiContext argument, so an entry stays valid on whichever surface
    // invokes it.
    //
    // Three tiers of availability:
    //
    //  1. MODE-EXCLUSIVE - Control drives a run, Setup configures the next one.
    //     Exactly one of them exists at a time. Both are non-closable, so they
    //     must not both be submitted.
    //  2. PARAMS-ONLY - everything that reads SystemParameters and its own
    //     models. These exist in BOTH modes (ctx.hasSolver() guards inside them).
    //  3. SOLVER-BACKED - windows whose entire content comes off a live solver.
    //     Listing them without one would give the user an empty shell, so they
    //     are dropped from the table instead.
    //
    // "Never rename an existing ImGui window ID" applies here: the ids below are
    // the strings users' imgui.ini dock layouts reference.
    if ( ctx.mode == AppMode::Running )
        table.push_back( { "Control##ctrl", "Control", []( GuiContext& c ) { c.windows.control.render( c ); } } );
    else
        table.push_back( setupEntry() );
    if ( include_other_mode && ctx.mode == AppMode::Running )
        table.push_back( setupEntry() );

    table.push_back( { "Parameters", "Parameters", []( GuiContext& c ) { c.windows.parameters.render( c ); },
                       &w.parameters.open } );

    // Δt Schedule is host-side (it edits SystemParameters::dt_schedule directly),
    // so like Parameters it is listed in BOTH modes.
    table.push_back( { "\xCE\x94t Schedule##dtsched", "\xCE\x94t Schedule",
                       []( GuiContext& c ) { c.windows.dt_schedule.render( c ); },
                       &w.dt_schedule.open } );

    // Tier 2. Listed in BOTH modes on purpose: after a Stop the snapshot list
    // (host copies) and the recorded timeline are still worth reading, and the
    // output cadence is worth setting before the next launch. The actions that
    // genuinely need a live solver are disabled inside each window with
    // BeginDisabled( !ctx.hasSolver() ) rather than the window being hidden.
    table.push_back( { "Snapshots##snap", "Snapshots", []( GuiContext& c ) { c.windows.snapshots.render( c ); },
                       &w.snapshots.open } );

    appendPanels( table, ctx.panels.panels, []( GuiContext& c, size_t i ) {
        renderMatrixPanelWindow( c, c.panels.panels[i] );
    } );
    appendPanels( table, ctx.env_editors.panels, []( GuiContext& c, size_t i ) {
        c.env_editors.renderPanel( c, c.env_editors.panels[i] );
    } );

    table.push_back( { "Overview##ovw", "Overview", []( GuiContext& c ) { c.windows.overview.render( c ); },
                       &w.overview.open, tabLabels( w.overview.tabs( ctx ) ) } );
    // Data-only: it owns a captured copy of the finished run, so it is listed in
    // both modes. Default-closed; GuiApp::onSessionStopped() opens it.
    table.push_back( { "Run Summary##runsum", "Run Summary",
                       []( GuiContext& c ) { c.windows.run_summary.render( c ); },
                       &w.run_summary.open } );
    table.push_back( { kTimeEvolutionWindowId, "Time Evolution", []( GuiContext& c ) { c.windows.tracked_points.render( c ); },
                       &w.tracked_points.open } );

    // Time Evolution FFT popout: registered only while the FFT toggle is on,
    // exactly like the per-cut kymograph FFT windows — it docks and pops like
    // any other window and disappears when the toggle goes away.
    if ( ctx.windows.tracked_points.show_fft_ )
        table.push_back( { kTimeEvolutionFftWindowId, "Time Evolution FFT",
                           []( GuiContext& c ) { c.windows.tracked_points.renderFftWindow( c ); },
                           &w.tracked_points.show_fft_,
                           tabLabels( w.tracked_points.fftTabs( ctx ) ) } );

    table.push_back( { "Kymograph##kymo", "Kymograph", []( GuiContext& c ) { c.windows.tracked_cuts.render( c ); },
                       &w.tracked_cuts.open } );

    // The former tabbed "Analysis" window is split into three first-class
    // windows, each mirroring the points/cuts settings-then-results pattern.
    table.push_back( { kObservablesWindowId, "Observables", []( GuiContext& c ) { c.windows.observables.render( c ); },
                       &w.observables.open } );
    table.push_back( { kTopologyWindowId, "Topology", []( GuiContext& c ) { c.windows.topology.render( c ); },
                       &w.topology.open } );
    table.push_back( { kModeWindowId, "Mode", []( GuiContext& c ) { c.windows.mode.render( c ); },
                       &w.mode.open } );

    // Per-cut kymograph FFT windows: registered only while that cut's FFT
    // toggle is on, so each docks/pops like any other window and disappears
    // when the toggle (or the cut) goes away — a popout of a removed FFT
    // window docks back via pumpAll()'s findWindow() null-check.
    for ( int i = 0; i < (int)ctx.tracked_cuts.cuts.size(); i++ ) {
        auto& tc = ctx.tracked_cuts.cuts[i];
        if ( tc.show_spatial_fft ) {
            const std::string id    = kymoFftWindowId( i, true );
            const std::string label = stripImGuiId( tc.label ) + " k-FFT";
            table.push_back( { id, label, [i]( GuiContext& c ) { c.windows.tracked_cuts.renderFftWindow( c, i, true ); },
                               &tc.show_spatial_fft } );
        }
        if ( tc.show_temporal_fft ) {
            const std::string id    = kymoFftWindowId( i, false );
            const std::string label = stripImGuiId( tc.label ) + " f-FFT";
            table.push_back( { id, label, [i]( GuiContext& c ) { c.windows.tracked_cuts.renderFftWindow( c, i, false ); },
                               &tc.show_temporal_fft } );
        }
    }
    table.push_back( { "Developer##dev", "Developer", []( GuiContext& c ) { c.windows.developer.render( c ); },
                       &w.developer.open, tabLabels( w.developer.tabs( ctx ) ) } );
    table.push_back( { "Runstring##rswin", "Runstring", []( GuiContext& c ) { c.windows.runstring.render( c ); },
                       &w.runstring.open } );
    table.push_back( { "Timeline##timeline", "Timeline", []( GuiContext& c ) { c.windows.timeline.render( c ); },
                       &w.timeline.open } );
    // History: the History Matrix and History Viewer windows are one tabbed
    // panel. The id is unchanged so users with History Matrix docked keep their
    // layout. The container owns the viewer as its Browse tab.
    table.push_back( { "History Matrix##histmat", "History Matrix",
                       []( GuiContext& c ) { c.windows.history_matrix.render( c ); },
                       &w.history_matrix.open, tabLabels( w.history_matrix.tabs( ctx ) ) } );

    // Tier 3: nothing to show without a solver. The snapshot preview renders
    // device-captured wavefunctions, so it goes with the run.
    //
    // Benchmarking is the exception: GuiApp::onSessionStopped() copies the
    // finished run's timings into the window precisely so they outlive the run
    // (the TimeIt/KernelCostStore globals are cleared by the next launch).
    // Dropping the window the moment that copy exists would throw away the
    // numbers it was taken for, so it stays listed while it holds one — both
    // its tabs already fall back to the frozen copy without a solver.
    if ( ctx.hasSolver() || ctx.windows.benchmark.hasStoppedTimings() )
        table.push_back( { "Benchmarking##bench", "Benchmarking",
                           []( GuiContext& c ) { c.windows.benchmark.render( c ); },
                           &w.benchmark.open, tabLabels( w.benchmark.tabs( ctx ) ) } );
    if ( ctx.hasSolver() )
        table.push_back( { "Snapshot Preview##snapprev", "Snapshot Preview",
                           []( GuiContext& c ) { c.windows.snapshot_preview.render( c ); },
                           &w.snapshot_preview.open } );
    // Snapshot comparison is host-side (compares stored host vectors), so it is
    // listed in BOTH modes like the Snapshots window; only the "live state"
    // source is disabled without a solver.
    table.push_back( { "Snapshot Compare##snapcmp", "Snapshot Compare",
                       []( GuiContext& c ) { c.windows.snapshot_compare.render( c ); },
                       &w.snapshot_compare.open } );

    return table;
}

const WindowEntry* findWindow( const WindowTable& table, const std::string& id ) {
    for ( const auto& e : table )
        if ( e.id == id )
            return &e;
    return nullptr;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
