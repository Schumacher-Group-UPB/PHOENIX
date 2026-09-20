#pragma once

#ifdef SFML_RENDER

#include <string>
#include <vector>

#include "system/phoenix_project.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// "Setup" workspace: the window that exists INSTEAD of the Control window while
// no run is active (AppMode::Setup). It is where the next run is configured and
// launched, with two tabs: "Configure" (the workspace, structural and launch
// settings) and "Project" (import a .phoenix, additive export-at-end).
//
// What lives in Configure and why:
//
//  - The workspace directory. Everything a run writes goes under it, and each
//    launch gets its own <workspace>/run_NNN/ subfolder; layouts and configs
//    stay at the root.
//  - The six STRUCTURAL parameters. They have no registry setter on purpose
//    (--config load and timeline replay both walk `d.set` unconditionally, so a
//    setter would let a config load change N under a running solver), so they
//    are staged as TEXT in the shared SetupModel and merged into the launch
//    runstring by composeLaunchRunstring().
//  - The launch-critical combos (precision, backend, device, iterator). These DO
//    have setters and are driven straight through the registry — in Setup edit
//    context, where `requires_restart` is vacuous.
//
// Everything else — physics, time control, output — is edited in the ordinary
// Parameters window, which is available in both modes.
class SetupWindow {
   public:
    // Non-closable, like the Control window it replaces: closing the only way to
    // start a run would leave the application with no way forward.
    bool open = true;

    void render( GuiContext& ctx );

    // Called by GuiApp when a deferred launch request was rejected at the frame
    // boundary, so the failure lands in the same report list the Validate button
    // fills instead of only in a toast.
    void setLaunchReport( bool ok, std::vector<std::string> errors, std::vector<std::string> warnings );

   private:
    void renderSystemSection( GuiContext& ctx );
    void renderWorkspaceSection( GuiContext& ctx );
    void renderStructuralSection( GuiContext& ctx );
    void renderLaunchSection( GuiContext& ctx );
    void renderProjectSection( GuiContext& ctx );
    void renderImportSection( GuiContext& ctx );
    void renderExportSection( GuiContext& ctx );
    void raiseImport( GuiContext& ctx, bool run_now );

    // Which tab is active (0 = Configure, 1 = Project). The top-level render
    // honours ctx.goto_setup_project_tab, set by the menu's "Load Project...".
    int active_tab_ = 0;

    // Edit buffer for the workspace path, seeded from the live --path once.
    char workspace_buf_[512] = {};
    bool workspace_synced_   = false;

    // Edit buffer + sync flag for the export-at-end path (SetupModel::export_path).
    char export_buf_[512] = {};
    bool export_synced_   = false;

    // Import review (Project tab): file, its manifest and the per-member
    // restore toggles, staged into SetupModel on "Import".
    char         import_path_[512] = {};
    std::string  last_import_loaded_; // file the manifest was last read from
    bool         import_manifest_loaded_ = false;
    PhoenixManifest import_manifest_;
    int          import_mode_ = 0; // 0 = resume, 1 = replay
    bool         import_restore_matrices_ = true, import_restore_state_ = true,
                 import_restore_layout_ = true, import_restore_snapshots_ = true,
                 import_restore_timeline_ = true;

    // Last Validate result, rendered as a list until the next Validate/Launch.
    std::vector<std::string> report_errors_;
    std::vector<std::string> report_warnings_;
    bool                     report_ok_   = false;
    bool                     have_report_ = false;

    // Backing store for the read-only runstring preview.
    std::vector<char> runstring_buf_;
    std::string       runstring_cache_;

    void readImportManifestIfChanged();
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
