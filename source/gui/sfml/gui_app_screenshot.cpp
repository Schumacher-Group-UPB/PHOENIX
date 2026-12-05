/**
 * @file gui_app_screenshot.cpp
 * @brief GuiApp batch screenshot: offscreen capture of every window and tab, the manifest, and the `--screenshot` trigger.
 */

#ifdef SFML_RENDER

#include "gui/sfml/detail/gui_app.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <cstdint>
#include <cstring>
#include <set>

#include <nlohmann/json.hpp>

#include "misc/print.hpp"
#include "gui/core/editor_types.hpp"
#include "gui/core/rail_tabs.hpp"
#include "gui/core/workbench.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr int kCliShotSettleFrames = 8; ///< Frames the `--screenshot` trigger condition must keep holding before the capture is staged, so panel textures and plots reflect the published state.

/**
 * @brief Lowercases @p s and drops everything but ASCII letters and digits.
 * Makes the `windows` filter indifferent to case, spaces and underscores.
 * @param[in] s [const std::string&] Window name or filter token.
 * @return [std::string] The comparison key.
 */
std::string normalizeName( const std::string& s ) {
    std::string out;
    for ( const unsigned char c : s )
        if ( std::isalnum( c ) && c < 128 ) out.push_back( (char)std::tolower( c ) );
    return out;
}

/**
 * @brief File-name stem for a window or tab label.
 * Drops the ImGui id suffix, writes the Greek capital delta as "d" (so the "Δt Schedule" window becomes "dt_Schedule"),
 * drops every other non-ASCII byte and maps everything outside [A-Za-z0-9+._-] to '_'.
 * @param[in] label [const std::string&] Window label or tab label.
 * @return [std::string] A stem safe in a file name; "window" when nothing printable remains.
 */
std::string fileStem( const std::string& label ) {
    const std::string text = stripImGuiId( label );
    std::string       out;
    for ( std::size_t i = 0; i < text.size(); ++i ) {
        const unsigned char c = static_cast<unsigned char>( text[i] );
        if ( c == 0xCE && i + 1 < text.size() && static_cast<unsigned char>( text[i + 1] ) == 0x94 ) {
            out.push_back( 'd' );
            ++i;
            continue;
        }
        if ( c >= 128 ) continue;
        out.push_back( ( std::isalnum( c ) || c == '+' || c == '.' || c == '-' ) ? (char)c : '_' );
    }
    return out.empty() ? "window" : out;
}

/**
 * @brief Old window names that now live in the Properties window: normalised name and the rail tab(s) that replace it.
 */
struct TabAlias {
    const char*      key;  ///< Normalised old window name.
    std::vector<RailTab> tabs; ///< Rail tabs captured for the name.
};

/**
 * @brief The aliases of the windows folded into Properties: Setup, Control, Parameters, Snapshots and Developer.
 * @return [const std::vector<TabAlias>&] The alias table.
 */
const std::vector<TabAlias>& tabAliases() {
    static const std::vector<TabAlias> kAliases = {
        { "setup", { RailTab::System, RailTab::Grid, RailTab::InitialState, RailTab::TimeSolver, RailTab::Output, RailTab::Hardware } },
        { "control", { RailTab::Run } },
        { "parameters", { RailTab::System, RailTab::TimeSolver } },
        { "snapshots", { RailTab::Data } },
        { "developer", { RailTab::Developer } },
        { "widgets", { RailTab::Developer } },
    };
    return kAliases;
}

/**
 * @brief The alias entry for a normalised name, or null.
 * @param[in] key [const std::string&] Normalised filter key.
 * @return [const TabAlias*] The alias, or nullptr when the key is not an old window name.
 */
const TabAlias* aliasFor( const std::string& key ) {
    for ( const auto& a : tabAliases() )
        if ( key == a.key ) return &a;
    return nullptr;
}

/**
 * @brief True when the normalised filter key @p key names @p e by label (with or without its id suffix) or by id.
 * @param[in] key [const std::string&] Normalised filter key.
 * @param[in] e [const WindowEntry&] Table entry under test.
 * @return [bool] Whether the key matches the entry's label or id.
 */
bool names( const std::string& key, const WindowEntry& e ) {
    return key == normalizeName( e.label ) || key == normalizeName( stripImGuiId( e.label ) ) || key == normalizeName( e.id );
}

/**
 * @brief True when @p filter is empty or names @p e by label or by id.
 * @param[in] filter [const std::vector<std::string>&] Normalised filter keys.
 * @param[in] e [const WindowEntry&] Table entry under test.
 * @return [bool] Whether the entry is selected for capture.
 */
bool selected( const std::vector<std::string>& filter, const WindowEntry& e ) {
    if ( filter.empty() ) return true;
    return std::any_of( filter.begin(), filter.end(), [&]( const std::string& f ) { return names( f, e ); } );
}

}

bool GuiApp::cliShotConditionHolds() const {
    if ( !session_->hasSolver() ) return true;
    switch ( cli_shot_.trigger ) {
        case ScreenshotDirective::Trigger::Ready: return ctx_.frame.mirror_serial > 0;
        case ScreenshotDirective::Trigger::Time:
        case ScreenshotDirective::Trigger::Steps: return session_->threadState().hold.load() || session_->threadFinished();
        case ScreenshotDirective::Trigger::End:   return session_->threadFinished();
    }
    return false;
}

bool GuiApp::applyCliEditorAction( const std::string& name ) {
    constexpr const char* kReplacePrefix = "Replace Editor:";
    constexpr const char* kMovePrefix    = "Move Editor:";
    const bool            replace        = name.rfind( kReplacePrefix, 0 ) == 0;
    if ( !replace && name.rfind( kMovePrefix, 0 ) != 0 ) return false;
    std::string arg = name.substr( std::strlen( replace ? kReplacePrefix : kMovePrefix ) );
    arg.erase( 0, arg.find_first_not_of( ' ' ) );
    if ( ctx_.panels.panels.empty() ) return true;
    const std::string source = ctx_.panels.panels.front().title;
    if ( !replace ) {
        const auto& items = ctx_.dock.workbenches.items();
        int         target = -1;
        for ( int i = 0; i < (int)items.size(); ++i )
            if ( normalizeName( items[(size_t)i].name ) == normalizeName( arg ) ) target = i;
        ctx_.dock.workbenches.requestMoveEditor( source, target );
        return true;
    }
    for ( const EditorType& t : editorTypes() )
        if ( normalizeName( t.name ) == normalizeName( arg ) ) requestEditor( ctx_, t.kind, source, true );
    return true;
}

void GuiApp::applyCliOpenWindows() {
    const WindowTable        table = buildWindowTable( ctx_ );
    std::vector<std::string> unmatched;
    for ( const auto& name : cli_shot_.open_windows ) {
        constexpr const char* kEditorPrefix = "Envelope Editor:";
        if ( name.rfind( kEditorPrefix, 0 ) == 0 ) {
            std::string target = name.substr( std::strlen( kEditorPrefix ) );
            target.erase( 0, target.find_first_not_of( ' ' ) );
            ctx_.env_editors.add( ctx_, target );
            continue;
        }
        const std::string key = normalizeName( name );
        if ( applyCliEditorAction( name ) ) continue;
        constexpr const char* kBenchPrefix = "Workbench:";
        if ( name.rfind( kBenchPrefix, 0 ) == 0 ) {
            std::string target = name.substr( std::strlen( kBenchPrefix ) );
            target.erase( 0, target.find_first_not_of( ' ' ) );
            const auto& items = ctx_.dock.workbenches.items();
            bool        found = false;
            for ( int i = 0; i < (int)items.size(); ++i )
                if ( normalizeName( items[(size_t)i].name ) == normalizeName( target ) ) {
                    ctx_.dock.workbenches.requestSwitch( i );
                    found = true;
                }
            if ( !found ) unmatched.push_back( name );
            continue;
        }
        if ( const TabAlias* alias = aliasFor( key ) ) {
            ctx_.windows.properties.show( alias->tabs.front() );
            continue;
        }
        if ( key == "editortypemenu" ) {
            ctx_.open_type_menu = true;
            continue;
        }
        if ( key == "timeevolutionfft" ) {
            ctx_.windows.tracked_points.show_fft_ = true;
            continue;
        }
        if ( key == "envelopeeditor" || key == "modereference" ) {
            const bool reference = key == "modereference";
            const bool exists    = std::any_of( ctx_.env_editors.panels.begin(), ctx_.env_editors.panels.end(),
                                                [&]( const auto& p ) { return p.reference_mode == reference; } );
            if ( !exists ) {
                ctx_.request_mode_build = reference;
                ctx_.env_editors.add( ctx_ );
            }
            continue;
        }
        const auto it = std::find_if( table.begin(), table.end(), [&]( const WindowEntry& e ) { return names( key, e ); } );
        if ( it == table.end() )
            unmatched.push_back( name );
        else if ( it->open )
            *it->open = true;
    }
    if ( unmatched.empty() ) return;
    std::string available, missing;
    for ( const auto& e : table ) available += ( available.empty() ? "" : ", " ) + stripImGuiId( e.label );
    for ( const auto& w : unmatched ) missing += ( missing.empty() ? "" : ", " ) + w;
    PHOENIX::print::warn( "--screenshot open: no such window: " + missing + ". Available now: " + available +
                          ", Envelope Editor, Mode Reference, Time Evolution FFT" );
}

void GuiApp::armCliScreenshot() {
    if ( !cli_shot_.enabled || cli_shot_phase_ == CliShotPhase::Fired ) return;
    if ( !cli_open_applied_ ) {
        cli_open_applied_ = true;
        applyCliOpenWindows();
    }

    if ( cli_shot_phase_ == CliShotPhase::Staged ) {
        ctx_.pending_screenshot = ScreenshotRequest{ cli_shot_.dir, cli_shot_.windows, cli_shot_.full,
                                                     cli_shot_.exit_after };
        cli_shot_phase_ = CliShotPhase::Fired;
        return;
    }

    if ( launch_job_ || !cliShotConditionHolds() ) {
        cli_shot_settle_ = 0;
        return;
    }
    if ( ++cli_shot_settle_ < kCliShotSettleFrames ) return;

    cli_shot_phase_ = CliShotPhase::Staged;
    grab_workspace_ = cli_shot_.full;
}

void GuiApp::runPendingScreenshot() {
    if ( !ctx_.pending_screenshot ) return;
    const ScreenshotRequest req = *ctx_.pending_screenshot;
    ctx_.pending_screenshot.reset();

    auto&             sys = ctx_.system();
    const std::string dir = req.dir.empty() ? exportDir( sys, ExportKind::Screenshot ) : req.dir;
    std::error_code   ec;
    std::filesystem::create_directories( dir, ec );

    std::vector<std::string> filter;
    for ( const auto& w : req.windows ) filter.push_back( normalizeName( w ) );

    if ( std::find( filter.begin(), filter.end(), "widgets" ) != filter.end() ) ctx_.windows.properties.developer_tab = 6;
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

    nlohmann::json entries = nlohmann::json::array();
    nlohmann::json failures = nlohmann::json::array();
    nlohmann::json skips    = nlohmann::json::array();
    std::set<std::string> used_files;
    std::vector<std::string> unmatched;
    int total = 0, ok = 0, skipped = 0, failed = 0;

    const auto uniqueFile = [&]( const std::string& stem ) {
        std::string name = stem + ".png";
        for ( int n = 2; !used_files.insert( name ).second; ++n )
            name = stem + "_" + std::to_string( n ) + ".png";
        return name;
    };

    {
        ScopedSolverPause pause( solver_ctl_ );

        const WindowTable table = buildWindowTable( ctx_ );
        for ( const auto& w : req.windows ) {
            const std::string key = normalizeName( w );
            if ( !aliasFor( key ) &&
                 std::none_of( table.begin(), table.end(), [&]( const WindowEntry& e ) { return names( key, e ); } ) )
                unmatched.push_back( w );
        }
        if ( !unmatched.empty() ) {
            std::string available;
            for ( const auto& e : table ) available += ( available.empty() ? "" : ", " ) + stripImGuiId( e.label );
            std::string missing;
            for ( const auto& w : unmatched ) missing += ( missing.empty() ? "" : ", " ) + w;
            PHOENIX::print::warn( "--screenshot windows: no such window: " + missing + ". Available now: " + available );
        }
        for ( const auto& e : table ) {
            const bool is_props = e.id == kPropertiesWindowId;
            std::vector<RailTab> alias_tabs;
            if ( is_props )
                for ( const auto& f : filter )
                    if ( const TabAlias* a = aliasFor( f ) )
                        alias_tabs.insert( alias_tabs.end(), a->tabs.begin(), a->tabs.end() );
            const bool whole = selected( filter, e );
            if ( !whole && alias_tabs.empty() ) continue;
            ctx_.mode = ( e.id == kPropertiesWindowId ) ? mode_saved : AppMode::Running;

            const bool was_open = e.open ? *e.open : true;
            if ( e.open ) *e.open = true;

            const std::string title = stripImGuiId( e.label );
            const std::vector<std::string> tabs = e.tabs ? e.tabs() : std::vector<std::string>{};

            const auto capture = [&]( int tab_index, const std::string& tab ) {
                ++total;
                ctx_.screenshot_force_tab = tab_index;
                CaptureResult shot = exporter_.captureWindow( ctx_, e.id, e.render );
                if ( shot.image.getSize().x == 0 || shot.image.getSize().y == 0 ) {
                    ++skipped;
                    skips.push_back( { { "id", e.id }, { "title", title }, { "tab", stripImGuiId( tab ) } } );
                    return;
                }
                const std::string file = uniqueFile( tab.empty() ? fileStem( title )
                                                                 : fileStem( title ) + "_" + fileStem( tab ) );
                if ( shot.image.saveToFile( ( std::filesystem::path( dir ) / file ).string() ) ) {
                    ++ok;
                    entries.push_back( { { "id", e.id }, { "title", title }, { "tab", stripImGuiId( tab ) }, { "file", file },
                                         { "w", shot.size.x }, { "h", shot.size.y },
                                         { "content_w", shot.content.x }, { "content_h", shot.content.y },
                                         { "overflow_w", shot.overflow.x }, { "overflow_h", shot.overflow.y },
                                         { "truncated", shot.truncated } } );
                } else {
                    ++failed;
                    failures.push_back( { { "id", e.id }, { "title", title }, { "tab", stripImGuiId( tab ) },
                                          { "reason", "could not write " + file } } );
                }
            };

            if ( whole ) capture( tabs.empty() ? -1 : 0, "" );
            for ( int i = 0; i < (int)tabs.size(); i++ ) {
                const bool wanted = whole || std::find( alias_tabs.begin(), alias_tabs.end(), static_cast<RailTab>( i ) ) != alias_tabs.end();
                if ( wanted ) capture( i, tabs[i] );
            }

            ctx_.screenshot_force_tab = force_saved;
            if ( e.open ) *e.open = was_open;
        }
    }

    if ( req.full ) {
        ++total;
        const std::string file = uniqueFile( "workspace" );
        if ( workspace_image_.getSize().x > 0 &&
             workspace_image_.saveToFile( ( std::filesystem::path( dir ) / file ).string() ) ) {
            ++ok;
            const auto sz = workspace_image_.getSize();
            entries.push_back( { { "id", "workspace" }, { "title", "Workspace" }, { "tab", "" }, { "file", file },
                                 { "w", sz.x }, { "h", sz.y }, { "content_w", sz.x }, { "content_h", sz.y },
                                 { "truncated", false } } );
        } else {
            ++failed;
            failures.push_back( { { "id", "workspace" }, { "title", "Workspace" }, { "tab", "" },
                                  { "reason", "main window could not be read" } } );
        }
        workspace_image_ = sf::Image();
    }

    ctx_.windows.properties.developer_tab = -1;
    ctx_.mode = mode_saved;
    ctx_.screenshot_force_tab = force_saved;
    ctx_.windows.tracked_points.show_fft_ = tev_fft_saved;
    for ( const auto& t : cut_toggles ) {
        auto& tc = ctx_.tracked_cuts.cuts[t.cut];
        if ( t.spatial ) tc.show_spatial_fft = t.saved;
        else             tc.show_temporal_fft = t.saved;
    }

    nlohmann::json manifest = { { "t", (double)sys.p.t },
                                { "iteration", (std::uint64_t)sys.iteration },
                                { "unmatched", unmatched },
                                { "dir", dir },
                                { "entries", entries },
                                { "skipped", skips },
                                { "failed", failures } };
    if ( session_->diverged() ) manifest["error"] = session_->error();
    std::ofstream( std::filesystem::path( dir ) / "screenshots.json" ) << manifest.dump( 2 ) << "\n";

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

    auto& thread_state = session_->threadState();
    if ( thread_state.hold.exchange( false ) )
        thread_state.pause_cv.notify_all();

    if ( req.exit_after ) {
        quit_requested_ = true;
        exit_code_      = ( ok > 0 && failed == 0 && unmatched.empty() ) ? 0 : 1;
        if ( session_->diverged() ) exit_code_ = 3;
    }
}

}

#endif
