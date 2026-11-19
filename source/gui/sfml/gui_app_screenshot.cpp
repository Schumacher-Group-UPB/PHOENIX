/**
 * @file gui_app_screenshot.cpp
 * @brief GuiApp batch screenshot: offscreen capture of every window and tab.
 */

#ifdef SFML_RENDER

#include "gui/sfml/detail/gui_app.hpp"

namespace PHOENIX::Gui {

void GuiApp::runPendingScreenshot() {
    if ( !ctx_.pending_screenshot ) return;
    ctx_.pending_screenshot.reset();

    auto&             sys = ctx_.system();
    const std::string dir = exportDir( sys, ExportKind::Screenshot );

    const bool tev_fft_saved = ctx_.windows.tracked_points.show_fft_;
    ctx_.windows.tracked_points.show_fft_ = true;
    struct CutToggle { int cut; bool spatial; bool saved; };
    std::vector<CutToggle> cut_toggles;
    for ( int i = 0; i < (int)ctx_.tracked_cuts.cuts.size(); i++ ) {
        auto& tc = ctx_.tracked_cuts.cuts[i];
        cut_toggles.push_back( { i, true, tc.show_spatial_fft } );
        tc.show_spatial_fft = true;
        cut_toggles.push_back( { i, false, tc.show_temporal_fft } );
        tc.show_temporal_fft = true;
    }
    const AppMode mode_saved  = ctx_.mode;
    const int     force_saved = ctx_.screenshot_force_tab;

    int total = 0, ok = 0, skipped = 0, failed = 0;
    {
        ScopedSolverPause pause( solver_ctl_ );

        const WindowTable table = buildWindowTable( ctx_, true );
        for ( const auto& e : table ) {
            ctx_.mode = ( e.id == "Setup##setup" ) ? AppMode::Setup : AppMode::Running;

            const bool was_open = e.open ? *e.open : true;
            if ( e.open ) *e.open = true;

            const auto capture = [&]( int tab_index, const std::string& component, const char* kind ) {
                ++total;
                ctx_.screenshot_force_tab = tab_index;
                sf::Image img = exporter_.captureWindow( ctx_, e.id, e.render );
                if ( img.getSize().x == 0 || img.getSize().y == 0 ) {
                    ++skipped;
                    return;
                }
                const std::string path = uniqueExportPath(
                    dir, exportFileName( "screenshot", component, (double)sys.p.t, kind, "png" ) );
                if ( img.saveToFile( path ) ) ++ok;
                else                          ++failed;
            };

            capture( e.tabs.empty() ? -1 : 0, stripImGuiId( e.id ), "window" );
            for ( int i = 0; i < (int)e.tabs.size(); i++ )
                capture( i, stripImGuiId( e.id ) + "_" + e.tabs[i], "tab" );

            ctx_.screenshot_force_tab = force_saved;
            if ( e.open ) *e.open = was_open;
        }
    }

    ctx_.mode = mode_saved;
    ctx_.screenshot_force_tab = force_saved;
    ctx_.windows.tracked_points.show_fft_ = tev_fft_saved;
    for ( const auto& t : cut_toggles ) {
        auto& tc = ctx_.tracked_cuts.cuts[t.cut];
        if ( t.spatial ) tc.show_spatial_fft = t.saved;
        else             tc.show_temporal_fft = t.saved;
    }

    if ( failed > 0 )
        notifications_.push( NotificationLevel::Warning, "Screenshot",
                             std::to_string( ok ) + " of " + std::to_string( total ) +
                                 " window/tab(s) captured to " + dir + "; " +
                                 std::to_string( failed ) + " failed" );
    else if ( ok > 0 )
        notifications_.push( NotificationLevel::Info, "Screenshot",
                             std::to_string( ok ) + " of " + std::to_string( total ) +
                                 " window/tab(s) captured to " + dir );
    else
        notifications_.push( NotificationLevel::Warning, "Screenshot",
                             "No windows captured (" + std::to_string( skipped ) +
                                 " skipped/not open)." );
}

}

#endif
