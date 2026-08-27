#include "gui/core/window_dispatch.hpp"

#ifdef SFML_RENDER

#include "gui/core/gui_context.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/panels/panel_manager.hpp"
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
    table.push_back( { "Control##ctrl", "Control", []( GuiContext& c ) { c.windows.control.render( c ); } } );
    table.push_back( { "Parameters", "Parameters", []( GuiContext& c ) { c.windows.parameters.render( c ); } } );

    appendPanels( table, ctx.panels.panels, []( GuiContext& c, size_t i ) {
        renderMatrixPanelWindow( c, c.panels.panels[i] );
    } );
    appendPanels( table, ctx.env_editors.panels, []( GuiContext& c, size_t i ) {
        c.env_editors.renderPanel( c, c.env_editors.panels[i] );
    } );

    table.push_back( { "Plots", "Plots", []( GuiContext& c ) { c.windows.plots.render( c ); } } );
    table.push_back( { "Envelope Temporal", "Envelope Temporal", []( GuiContext& c ) { c.windows.envelope_plots.render( c ); } } );
    table.push_back( { "Time Evolution##tev", "Time Evolution", []( GuiContext& c ) { c.windows.tracked_points.render( c ); } } );
    table.push_back( { "Kymograph##kymo", "Kymograph", []( GuiContext& c ) { c.windows.tracked_cuts.render( c ); } } );
    table.push_back( { "Benchmarking##bench", "Benchmarking", []( GuiContext& c ) { c.windows.benchmark.render( c ); } } );
    table.push_back( { "Developer##dev", "Developer", []( GuiContext& c ) { c.windows.developer.render( c ); } } );
    table.push_back( { "Runstring##rswin", "Runstring", []( GuiContext& c ) { c.windows.runstring.render( c ); } } );
    table.push_back( { "Timeline##timeline", "Timeline", []( GuiContext& c ) { c.windows.timeline.render( c ); } } );
    table.push_back( { "Snapshot Preview##snapprev", "Snapshot Preview", []( GuiContext& c ) { c.windows.snapshot_preview.render( c ); } } );
    table.push_back( { "History Viewer", "History Viewer", []( GuiContext& c ) { c.windows.history_viewer.render( c ); } } );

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
