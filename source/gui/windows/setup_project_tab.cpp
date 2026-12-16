/**
 * @file setup_project_tab.cpp
 * @brief Setup window Project tab: project import review and export-at-end.
 */

#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"

#include <cstring>
#include <string>
#include "imgui.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Copies a path into a fixed-size edit buffer, always NUL-terminated.
 * @param[in,out] buf [char*] Destination edit buffer.
 * @param[in] cap [std::size_t] Size of @p buf in bytes.
 * @param[in] s [const std::string&] Text to copy; truncated to fit.
 */
void setPathBuf( char* buf, std::size_t cap, const std::string& s ) {
    std::strncpy( buf, s.c_str(), cap - 1 );
    buf[cap - 1] = '\0';
}

/**
 * @brief "Nx×Ny" grid label of a project manifest, or empty when it declares none.
 * @param[in] m [const PhoenixManifest&] Manifest whose grid size is formatted.
 * @return [std::string] The label, or an empty string.
 */
std::string gridLabel( const PhoenixManifest& m ) {
    if ( m.N.size() < 2 ) return "";
    return std::to_string( m.N[0] ) + "\u00d7" + std::to_string( m.N[1] );
}

}

void SetupWindow::renderProjectTab( GuiContext& ctx ) {
    sectionHeader( "Import project" );
    renderImportSection( ctx );

    sectionHeader( "Export at end" );
    renderExportSection( ctx );
}

void SetupWindow::renderImportSection( GuiContext& ctx ) {
    if ( ctx.setup.import_staged ) {
        ImGui::TextColored( Theme::success(), "Import staged: %s",
                            ctx.setup.import_directive.file.c_str() );
        ImGui::TextDisabled( "The project config is the base; it is overlaid by these CLI arguments and your "
                             "edits. Edits to the grid rescale the restored matrices on Launch." );
        if ( !ctx.setup.import_diff.empty() ) {
            sectionHeader( "What changed" );
            for ( const auto& l : ctx.setup.import_diff )
                ImGui::BulletText( "%s", l.c_str() );
        }
        if ( ghostButton( "Clear import##setup_clearimport" ) ) {
            ctx.setup.import_staged       = false;
            ctx.setup.imported            = PhoenixLoadData{};
            ctx.setup.import_directive    = ProjectDirective{};
            ctx.setup.import_runstring.clear();
            ctx.setup.import_diff.clear();
            ctx.setup.import_log.clear();
            import_manifest_loaded_ = false;
            last_import_loaded_.clear();
            import_path_[0] = '\0';
        }
        return;
    }

    ImGui::SetNextItemWidth( -Layout::buttonMd().x - ImGui::GetStyle().ItemSpacing.x );
    ImGui::InputTextWithHint( "##setup_import_path", "Path to a .phoenix project", import_path_, sizeof( import_path_ ) );
    ImGui::SameLine();
    if ( ghostButton( "Browse...##setup_import_browse", Layout::buttonMd() ) ) {
        const std::string p = pickProjectOpenPath( ctx.system().filehandler.workspacePath );
        if ( !p.empty() ) setPathBuf( import_path_, sizeof( import_path_ ), p );
    }
    readImportManifestIfChanged();

    if ( import_manifest_loaded_ ) {
        const auto& m = import_manifest_;
        ImGui::TextWrapped( "Profile: %s   |   Grid: %s   |   Precision: %s   |   Iterator: %s",
                            m.profile.c_str(), gridLabel( m ).c_str(), m.precision.c_str(),
                            m.iterator.c_str() );
        if ( !m.backend.empty() )
            ImGui::TextWrapped( "Backend: %s   |   Device: %s", m.backend.c_str(), m.device.c_str() );

        sectionHeader( "Restore" );
        {
            ScopedDisabled lock( import_mode_ != 0 );
            if ( !m.matrices.empty() )
                (void)labeledSwitch( "Matrices (wavefunction / reservoir)", import_restore_matrices_,
                                     "##import_matrices" );
            if ( m.profile != "config-only" )
                (void)labeledSwitch( "Live state (time, iteration, \xCE\x94t, RNG)", import_restore_state_,
                                     "##import_state" );
        }
        if ( m.has_layout )
            (void)labeledSwitch( "Window layout", import_restore_layout_, "##import_layout" );
        if ( m.has_timeline )
            (void)labeledSwitch( "Change timeline", import_restore_timeline_, "##import_timeline" );
        if ( !m.snapshots.empty() )
            (void)labeledSwitch( "Snapshots", import_restore_snapshots_, "##import_snapshots" );

        sectionHeader( "Mode" );
        const SegmentItem mode_items[] = { { "Resume (continue from saved state)", Theme::accent() },
                                           { "Replay from t=0", Theme::accent() } };
        (void)segmentedSingle( "##import_mode", mode_items, 2, import_mode_ );
        if ( import_mode_ != 0 ) {
            import_restore_matrices_ = false;
            import_restore_state_    = false;
        }
    } else if ( import_path_[0] ) {
        ImGui::TextColored( Theme::danger(), "%s",
                            "Pick a valid .phoenix project to review it." );
    } else {
        ImGui::TextDisabled( "Choose a .phoenix project file to review what it restores, then import it." );
    }

    ImGui::Separator();
    {
        ScopedDisabled lock( !import_manifest_loaded_ );
        if ( ghostButton( "Import (stage)##setup_import_stage", Layout::buttonLg() ) )
            raiseImport( ctx, false );
        ImGui::SameLine();
        if ( accentButton( "Import & run now##setup_import_run", Layout::buttonLg() ) )
            raiseImport( ctx, true );
    }
    attachTooltip( "Import stages the project into this configuration (review the diff).\n"
                   "Import & run now also launches it — paused after the restored state." );
}

void SetupWindow::renderExportSection( GuiContext& ctx ) {
    auto& setup = ctx.setup;
    (void)labeledSwitch( "Export .phoenix project at end", setup.export_project, "##setup_export_project" );
    ImGui::TextDisabled( "Additive: the run still writes its workspace folder; this also writes a project." );

    {
        ScopedDisabled lock( !setup.export_project );
        if ( !export_synced_ ) {
            setPathBuf( export_buf_, sizeof( export_buf_ ), setup.export_path );
            export_synced_ = true;
        }
        ImGui::TextDisabled( "Project file (empty = <workspace>/<name>.phoenix)" );
        ImGui::SetNextItemWidth( -1.f );
        if ( ImGui::InputText( "##setup_export_path", export_buf_, sizeof( export_buf_ ) ) )
            setup.export_path = export_buf_;
    }
    attachTooltip( "Where the project is written when the run ends." );
}

void SetupWindow::raiseImport( GuiContext& ctx, bool run_now ) {
    if ( import_path_[0] == '\0' ) return;
    ProjectDirective d;
    d.verb    = ProjectDirective::Verb::Import;
    d.file    = import_path_;
    d.replay  = import_mode_ != 0;
    ctx.pending_setup_import = SetupImportRequest{ d, run_now,
                                                   import_restore_matrices_, import_restore_state_,
                                                   import_restore_layout_, import_restore_snapshots_,
                                                   import_restore_timeline_ };
    have_report_ = false;
}

void SetupWindow::readImportManifestIfChanged() {
    if ( std::string( import_path_ ) == last_import_loaded_ ) return;
    last_import_loaded_        = import_path_;
    import_manifest_loaded_    = false;
    if ( import_path_[0] == '\0' ) return;

    std::string err;
    if ( !PhoenixProject::readManifest( import_path_, import_manifest_, err ) ) {
        import_manifest_loaded_ = false;
        return;
    }
    import_manifest_loaded_    = true;
    import_mode_               = 0;
    import_restore_matrices_   = !import_manifest_.matrices.empty();
    import_restore_state_      = import_manifest_.profile != "config-only";
    import_restore_layout_     = import_manifest_.has_layout;
    import_restore_timeline_   = import_manifest_.has_timeline;
    import_restore_snapshots_  = !import_manifest_.snapshots.empty();
}

}

#endif
