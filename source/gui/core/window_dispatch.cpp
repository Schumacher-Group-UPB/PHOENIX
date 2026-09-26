#include "gui/core/window_dispatch.hpp"

#ifdef SFML_RENDER

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "gui/core/gui_context.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/windows/tracked_cuts.hpp"
#include "gui/windows/tracked_points.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

// Dynamic panels are addressed by index, not by reference: a window's render
// may append to the panel vector (e.g. "new view" from a context menu), which
// would invalidate captured references. Indices stay valid because panels are
// only ever removed outside the render loop, in removeClosed().
template <typename Panels, typename Render>
void appendPanels( WindowTable& table, Panels& panels, Render&& render ) {
    for ( size_t i = 0; i < panels.size(); i++ ) {
        table.push_back( { panels[i].title, panels[i].title,
                           [i, render]( GuiContext& c ) { render( c, i ); } } );
    }
}

} // namespace

WindowTable buildWindowTable( GuiContext& ctx ) {
    WindowTable table;

    // Ids must match each window's beginWindow() id exactly. The lambdas
    // capture nothing and reach everything through their GuiContext argument,
    // so an entry stays valid on whichever surface invokes it.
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
        table.push_back( { "Setup##setup", "Setup", []( GuiContext& c ) { c.windows.setup.render( c ); } } );

    table.push_back( { "Parameters", "Parameters", []( GuiContext& c ) { c.windows.parameters.render( c ); } } );

    // Tier 2. Listed in BOTH modes on purpose: after a Stop the snapshot list
    // (host copies) and the recorded timeline are still worth reading, and the
    // output cadence is worth setting before the next launch. The actions that
    // genuinely need a live solver are disabled inside each window with
    // BeginDisabled( !ctx.hasSolver() ) rather than the window being hidden.
    table.push_back( { "Snapshots##snap", "Snapshots", []( GuiContext& c ) { c.windows.snapshots.render( c ); } } );

    appendPanels( table, ctx.panels.panels, []( GuiContext& c, size_t i ) {
        renderMatrixPanelWindow( c, c.panels.panels[i] );
    } );
    appendPanels( table, ctx.env_editors.panels, []( GuiContext& c, size_t i ) {
        c.env_editors.renderPanel( c, c.env_editors.panels[i] );
    } );

    table.push_back( { "Overview##ovw", "Overview", []( GuiContext& c ) { c.windows.overview.render( c ); } } );
    table.push_back( { kTimeEvolutionWindowId, "Time Evolution", []( GuiContext& c ) { c.windows.tracked_points.render( c ); } } );

    // Time Evolution FFT popout: registered only while the FFT toggle is on,
    // exactly like the per-cut kymograph FFT windows — it docks and pops like
    // any other window and disappears when the toggle goes away.
    if ( ctx.windows.tracked_points.show_fft_ )
        table.push_back( { kTimeEvolutionFftWindowId, "Time Evolution FFT",
                           []( GuiContext& c ) { c.windows.tracked_points.renderFftWindow( c ); } } );

    table.push_back( { "Kymograph##kymo", "Kymograph", []( GuiContext& c ) { c.windows.tracked_cuts.render( c ); } } );

    // The former tabbed "Analysis" window is split into three first-class
    // windows, each mirroring the points/cuts settings-then-results pattern.
    table.push_back( { kObservablesWindowId, "Observables", []( GuiContext& c ) { c.windows.observables.render( c ); } } );
    table.push_back( { kTopologyWindowId, "Topology", []( GuiContext& c ) { c.windows.topology.render( c ); } } );
    table.push_back( { kModeWindowId, "Mode", []( GuiContext& c ) { c.windows.mode.render( c ); } } );

    // Per-cut kymograph FFT windows: registered only while that cut's FFT
    // toggle is on, so each docks/pops like any other window and disappears
    // when the toggle (or the cut) goes away — a popout of a removed FFT
    // window docks back via pumpAll()'s findWindow() null-check.
    for ( int i = 0; i < (int)ctx.tracked_cuts.cuts.size(); i++ ) {
        const auto& tc = ctx.tracked_cuts.cuts[i];
        if ( tc.show_spatial_fft ) {
            const std::string id    = kymoFftWindowId( i, true );
            const std::string label = stripImGuiId( tc.label ) + " k-FFT";
            table.push_back( { id, label, [i]( GuiContext& c ) { c.windows.tracked_cuts.renderFftWindow( c, i, true ); } } );
        }
        if ( tc.show_temporal_fft ) {
            const std::string id    = kymoFftWindowId( i, false );
            const std::string label = stripImGuiId( tc.label ) + " f-FFT";
            table.push_back( { id, label, [i]( GuiContext& c ) { c.windows.tracked_cuts.renderFftWindow( c, i, false ); } } );
        }
    }
    table.push_back( { "Developer##dev", "Developer", []( GuiContext& c ) { c.windows.developer.render( c ); } } );
    table.push_back( { "Runstring##rswin", "Runstring", []( GuiContext& c ) { c.windows.runstring.render( c ); } } );
    table.push_back( { "Timeline##timeline", "Timeline", []( GuiContext& c ) { c.windows.timeline.render( c ); } } );
    // History: the History Matrix and History Viewer windows are one tabbed
    // panel. The id is unchanged so users with History Matrix docked keep their
    // layout. The container owns the viewer as its Browse tab.
    table.push_back( { "History Matrix##histmat", "History Matrix", []( GuiContext& c ) { c.windows.history_matrix.render( c ); } } );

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
        table.push_back( { "Benchmarking##bench", "Benchmarking", []( GuiContext& c ) { c.windows.benchmark.render( c ); } } );
    if ( ctx.hasSolver() )
        table.push_back( { "Snapshot Preview##snapprev", "Snapshot Preview", []( GuiContext& c ) { c.windows.snapshot_preview.render( c ); } } );
    // Snapshot comparison is host-side (compares stored host vectors), so it is
    // listed in BOTH modes like the Snapshots window; only the "live state"
    // source is disabled without a solver.
    table.push_back( { "Snapshot Compare##snapcmp", "Snapshot Compare", []( GuiContext& c ) { c.windows.snapshot_compare.render( c ); } } );

    return table;
}

const WindowEntry* findWindow( const WindowTable& table, const std::string& id ) {
    for ( const auto& e : table )
        if ( e.id == id )
            return &e;
    return nullptr;
}

bool* windowOpenFlag( GuiContext& ctx, const std::string& id ) {
    auto& w = ctx.windows;

    // The mode-exclusive windows have no `open` flag: they are submitted every
    // frame their mode is active and can never be closed.
    if ( id == "Control##ctrl" || id == "Setup##setup" ) return nullptr;

    if ( id == "Parameters" )              return &w.parameters.open;
    if ( id == "Snapshots##snap" )         return &w.snapshots.open;
    if ( id == "Overview##ovw" )           return &w.overview.open;
    if ( id == kObservablesWindowId )      return &w.observables.open;
    if ( id == kTopologyWindowId )         return &w.topology.open;
    if ( id == kModeWindowId )             return &w.mode.open;
    if ( id == kTimeEvolutionWindowId )    return &w.tracked_points.open;
    if ( id == kTimeEvolutionFftWindowId ) return &w.tracked_points.show_fft_;
    if ( id == "Kymograph##kymo" )         return &w.tracked_cuts.open;
    if ( id == "Developer##dev" )          return &w.developer.open;
    if ( id == "Runstring##rswin" )        return &w.runstring.open;
    if ( id == "Timeline##timeline" )      return &w.timeline.open;
    if ( id == "History Matrix##histmat" ) return &w.history_matrix.open;
    if ( id == "Snapshot Compare##snapcmp" ) return &w.snapshot_compare.open;
    if ( id == "Benchmarking##bench" )      return &w.benchmark.open;
    if ( id == "Snapshot Preview##snapprev" ) return &w.snapshot_preview.open;

    // Per-cut kymograph FFT popouts: their id ends in "##sfft_<i>" (spatial) or
    // "##tfft_<i>" (temporal); the open flag is the cut's FFT toggle.
    if ( const char* p = std::strstr( id.c_str(), "##sfft_" ) ) {
        const int i = std::atoi( p + 7 );
        if ( i >= 0 && i < (int)ctx.tracked_cuts.cuts.size() )
            return &ctx.tracked_cuts.cuts[i].show_spatial_fft;
    }
    if ( const char* p = std::strstr( id.c_str(), "##tfft_" ) ) {
        const int i = std::atoi( p + 7 );
        if ( i >= 0 && i < (int)ctx.tracked_cuts.cuts.size() )
            return &ctx.tracked_cuts.cuts[i].show_temporal_fft;
    }

    // Dynamic panels: the dispatch id is the window's title.
    for ( auto& p : ctx.panels.panels )
        if ( p.title == id ) return &p.open;
    for ( auto& p : ctx.env_editors.panels )
        if ( p.title == id ) return &p.open;

    return nullptr;
}

std::vector<std::string> collectPoppableWindowIds( GuiContext& ctx ) {
    std::vector<std::string> ids;
    const auto addUnique = [&]( const std::string& id ) {
        if ( std::find( ids.begin(), ids.end(), id ) == ids.end() )
            ids.push_back( id );
    };

    // Current mode's dispatch table. The mode-exclusive window (Control in
    // Running, Setup in Setup) is the only one that differs between modes.
    for ( const auto& e : buildWindowTable( ctx ) )
        addUnique( e.id );

    // Add the OTHER mode's primary window (Setup when running), so a screenshot
    // captures both Control and Setup even though they are mutually exclusive.
    // Do not add Control in a setup/no-solver session: without a run it would
    // render an empty shell that is not a real available window there.
    if ( ctx.mode == AppMode::Running )
        addUnique( "Setup##setup" );

    // Conditional FFT popouts: they only enter the dispatch table while their
    // toggle is on, so list them explicitly. They carry no data -> their render
    // produces no frame and the capture skips them.
    addUnique( kTimeEvolutionFftWindowId );
    for ( int i = 0; i < (int)ctx.tracked_cuts.cuts.size(); i++ ) {
        addUnique( kymoFftWindowId( i, true ) );
        addUnique( kymoFftWindowId( i, false ) );
    }

    return ids;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
