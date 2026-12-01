/**
 * @file window_dispatch.cpp
 * @brief The per-frame table of subwindows and the conditions that put each one in it.
 */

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

/**
 * @brief Extracts the tab labels a window reports for itself.
 * The window's own tabBar() calls the same tabs() method, so the screenshot
 * candidate list cannot drift from what is drawn.
 * @param[in] pages [const std::vector<TabPage>&] Tab pages reported by a window's tabs() method.
 * @return [std::vector<std::string>] The page labels, in page order.
 */
std::vector<std::string> tabLabels( const std::vector<TabPage>& pages ) {
    std::vector<std::string> labels;
    labels.reserve( pages.size() );
    for ( const auto& p : pages )
        labels.push_back( p.label );
    return labels;
}

template <typename Window>
/**
 * @brief Wraps a window's tabs() method as a lazy label provider for WindowEntry::tabs.
 * @tparam Window Window type exposing `tabs( GuiContext& )`.
 * @param[in] window [Window&] Window whose tabs are reported; must outlive the returned callable.
 * @param[in] ctx [GuiContext&] Context passed to tabs(); must outlive the returned callable.
 * @return [std::function<std::vector<std::string>()>] Callable producing the tab labels on demand.
 */
std::function<std::vector<std::string>()> lazyTabs( Window& window, GuiContext& ctx ) {
    return [&window, &ctx]() { return tabLabels( window.tabs( ctx ) ); };
}

template <typename Panels, typename Render>
/**
 * @brief Appends one table entry per element of a dynamic panel vector.
 * Entries address panels by index, not by reference: a window's render may append
 * to the vector (a "new view" context-menu action), which would invalidate a
 * captured reference. Indices stay valid because panels are removed only outside
 * the render loop, in removeClosed().
 * @tparam Panels Container of panel objects exposing `title` and `open` members.
 * @tparam Render Callable invoked as `render( GuiContext&, size_t panel_index )`.
 * @param[in,out] table [WindowTable&] Window table that receives the new entries.
 * @param[in,out] panels [Panels&] Panel vector; entries bind to each panel's `open` flag.
 * @param[in] render [Render&&] Render callable, copied into every entry.
 */
void appendPanels( WindowTable& table, Panels& panels, Render&& render ) {
    for ( size_t i = 0; i < panels.size(); i++ ) {
        table.push_back( { panels[i].title, panels[i].title,
                           [i, render]( GuiContext& c ) { render( c, i ); },
                           &panels[i].open } );
    }
}

}

WindowTable buildWindowTable( GuiContext& ctx, bool include_other_mode ) {
    WindowTable table;
    auto&       w = ctx.windows;

    const auto setupEntry = [&]() -> WindowEntry {
        return { "Setup##setup", "Setup", []( GuiContext& c ) { c.windows.setup.render( c ); },
                 nullptr, lazyTabs( w.setup, ctx ) };
    };

    if ( ctx.mode == AppMode::Running )
        table.push_back( { "Control##ctrl", "Control", []( GuiContext& c ) { c.windows.control.render( c ); } } );
    else
        table.push_back( setupEntry() );
    if ( include_other_mode && ctx.mode == AppMode::Running )
        table.push_back( setupEntry() );

    table.push_back( { "Parameters###params", "Parameters", []( GuiContext& c ) { c.windows.parameters.render( c ); },
                       &w.parameters.open } );

    table.push_back( { "\xCE\x94t Schedule##dtsched", "\xCE\x94t Schedule",
                       []( GuiContext& c ) { c.windows.dt_schedule.render( c ); },
                       &w.dt_schedule.open } );

    table.push_back( { "Snapshots##snap", "Snapshots", []( GuiContext& c ) { c.windows.snapshots.render( c ); },
                       &w.snapshots.open } );

    appendPanels( table, ctx.panels.panels, []( GuiContext& c, size_t i ) {
        renderMatrixPanelWindow( c, c.panels.panels[i] );
    } );
    appendPanels( table, ctx.env_editors.panels, []( GuiContext& c, size_t i ) {
        c.env_editors.renderPanel( c, c.env_editors.panels[i] );
    } );

    table.push_back( { "Overview##ovw", "Overview", []( GuiContext& c ) { c.windows.overview.render( c ); },
                       &w.overview.open, lazyTabs( w.overview, ctx ) } );
    table.push_back( { "Run Summary##runsum", "Run Summary",
                       []( GuiContext& c ) { c.windows.run_summary.render( c ); },
                       &w.run_summary.open } );
    table.push_back( { kTimeEvolutionWindowId, "Time Evolution", []( GuiContext& c ) { c.windows.tracked_points.render( c ); },
                       &w.tracked_points.open } );

    if ( ctx.windows.tracked_points.show_fft_ )
        table.push_back( { kTimeEvolutionFftWindowId, "Time Evolution FFT",
                           []( GuiContext& c ) { c.windows.tracked_points.renderFftWindow( c ); },
                           &w.tracked_points.show_fft_,
                           [&ctx]() { return tabLabels( ctx.windows.tracked_points.fftTabs( ctx ) ); } } );

    table.push_back( { "Kymograph##kymo", "Kymograph", []( GuiContext& c ) { c.windows.tracked_cuts.render( c ); },
                       &w.tracked_cuts.open } );

    table.push_back( { kObservablesWindowId, "Observables", []( GuiContext& c ) { c.windows.observables.render( c ); },
                       &w.observables.open } );
    table.push_back( { kTopologyWindowId, "Topology", []( GuiContext& c ) { c.windows.topology.render( c ); },
                       &w.topology.open } );
    table.push_back( { kModeWindowId, "Mode", []( GuiContext& c ) { c.windows.mode.render( c ); },
                       &w.mode.open } );

    for ( int i = 0; i < (int)ctx.tracked_cuts.cuts.size(); i++ ) {
        auto& tc = ctx.tracked_cuts.cuts[i];
        if ( tc.show_spatial_fft ) {
            const std::string id    = kymoFftWindowId( tc.label, i, true );
            const std::string label = stripImGuiId( id );
            table.push_back( { id, label, [i]( GuiContext& c ) { c.windows.tracked_cuts.renderFftWindow( c, i, true ); },
                               &tc.show_spatial_fft } );
        }
        if ( tc.show_temporal_fft ) {
            const std::string id    = kymoFftWindowId( tc.label, i, false );
            const std::string label = stripImGuiId( id );
            table.push_back( { id, label, [i]( GuiContext& c ) { c.windows.tracked_cuts.renderFftWindow( c, i, false ); },
                               &tc.show_temporal_fft } );
        }
    }
    table.push_back( { "Developer##dev", "Developer", []( GuiContext& c ) { c.windows.developer.render( c ); },
                       &w.developer.open, lazyTabs( w.developer, ctx ) } );
    table.push_back( { "Runstring##rswin", "Runstring", []( GuiContext& c ) { c.windows.runstring.render( c ); },
                       &w.runstring.open } );
    table.push_back( { "Timeline##timeline", "Timeline", []( GuiContext& c ) { c.windows.timeline.render( c ); },
                       &w.timeline.open } );
    table.push_back( { "History Matrix##histmat", "History Matrix",
                       []( GuiContext& c ) { c.windows.history_matrix.render( c ); },
                       &w.history_matrix.open, lazyTabs( w.history_matrix, ctx ) } );

    if ( ctx.hasSolver() || ctx.windows.benchmark.hasStoppedTimings() )
        table.push_back( { "Benchmarking##bench", "Benchmarking",
                           []( GuiContext& c ) { c.windows.benchmark.render( c ); },
                           &w.benchmark.open, lazyTabs( w.benchmark, ctx ) } );
    if ( ctx.hasSolver() )
        table.push_back( { "Snapshot Preview##snapprev", "Snapshot Preview",
                           []( GuiContext& c ) { c.windows.snapshot_preview.render( c ); },
                           &w.snapshot_preview.open } );
    table.push_back( { "Snapshot Compare##snapcmp", "Snapshot Compare",
                       []( GuiContext& c ) { c.windows.snapshot_compare.render( c ); },
                       &w.snapshot_compare.open } );
    table.push_back( { "Keyboard Shortcuts##keys", "Keyboard Shortcuts",
                       []( GuiContext& c ) { c.windows.shortcuts.render( c ); },
                       &w.shortcuts.open } );

    return table;
}

const WindowEntry* findWindow( const WindowTable& table, const std::string& id ) {
    for ( const auto& e : table )
        if ( e.id == id )
            return &e;
    return nullptr;
}

}

#endif
