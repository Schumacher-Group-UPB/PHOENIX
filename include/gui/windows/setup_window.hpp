#pragma once

/**
 * @file setup_window.hpp
 * @brief "Setup" workspace: configure and launch the next run.
 */

#ifdef SFML_RENDER

#include <string>
#include <vector>

#include "gui/core/window_frame.hpp"
#include "system/phoenix_project.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Setup" workspace: the window that exists INSTEAD of the Control window
 *        while no run is active (AppMode::Setup).
 *
 * It is where the next run is configured and launched, with two tabs:
 * "Configure" (the workspace, structural and launch settings) and "Project"
 * (import a .phoenix, additive export-at-end).
 *
 * What lives in Configure and why:
 *
 *  - The workspace directory. Everything a run writes goes under it, and each
 *    launch gets its own <workspace>/run_NNN/ subfolder; layouts and configs
 *    stay at the root.
 *  - The six STRUCTURAL parameters. They have no registry setter on purpose
 *    (--config load and timeline replay both walk `d.set` unconditionally, so a
 *    setter would let a config load change N under a running solver), so they
 *    are staged as TEXT in the shared SetupModel and merged into the launch
 *    runstring by composeLaunchRunstring().
 *  - The launch-critical combos (precision, backend, device, iterator). These DO
 *    have setters and are driven straight through the registry — in Setup edit
 *    context, where `requires_restart` is vacuous.
 *
 * Everything else — physics, time control, output — is edited in the ordinary
 * Parameters window, which is available in both modes.
 */
class SetupWindow {
   public:
    /**
     * @brief Non-closable, like the Control window it replaces: closing the only way to
     *        start a run would leave the application with no way forward.
     */
    bool open = true;

    /** @brief Render the Setup workspace. */
    void render( GuiContext& ctx );

    /**
     * @brief The window's tabs (label + body): Configure and Project.
     *
     * The single source of truth: render() draws them via tabBar(), and
     * buildWindowTable() reads the labels from the same call, so both are
     * automatically screenshot candidates. (These were plain buttons before, only
     * so the Project tab could be force-selected; tabBar()'s force index and
     * ctx.screenshot_force_tab cover that now.)
     */
    std::vector<TabPage> tabs( GuiContext& ctx );

    /**
     * @brief Called by GuiApp when a deferred launch request was rejected at the frame
     *        boundary, so the failure lands in the same report list the Validate button
     *        fills instead of only in a toast.
     */
    void setLaunchReport( bool ok, std::vector<std::string> errors, std::vector<std::string> warnings );

   private:
    /**
     * @brief Render the Configure tab: system, workspace, grid, device, solver
     *        and launch groups, each an inline section under its own
     *        SeparatorText header.
     */
    void renderConfigureTab( GuiContext& ctx );
    /** @brief Render the Project tab: inline import review + additive export-at-end. */
    void renderProjectTab( GuiContext& ctx );
    /** @brief Raise a deferred import request, launching the run when @p run_now. */
    void raiseImport( GuiContext& ctx, bool run_now );

    /** @brief Edit buffer for the workspace path, seeded from the live --path once. */
    char workspace_buf_[512] = {};
    bool workspace_synced_   = false; ///< whether the buffer was seeded

    /**
     * @brief X/Y link toggles for the Grid size / System size rows. When on,
     *        editing one axis mirrors the other.
     */
    bool grid_link_   = false;
    bool system_link_ = false;

    /** @brief Edit buffer + sync flag for the export-at-end path (SetupModel::export_path). */
    char export_buf_[512] = {};
    bool export_synced_   = false; ///< whether the buffer was seeded

    /**
     * @brief Import review (Project tab): file, its manifest and the per-member
     *        restore toggles, staged into SetupModel on "Import".
     */
    char         import_path_[512] = {};
    std::string  last_import_loaded_;              ///< file the manifest was last read from
    bool         import_manifest_loaded_ = false;  ///< whether a manifest is loaded
    PhoenixManifest import_manifest_;              ///< the loaded manifest
    int          import_mode_ = 0;                 ///< 0 = resume, 1 = replay
    bool         import_restore_matrices_ = true, import_restore_state_ = true, ///< import restore toggles
                 import_restore_layout_ = true, import_restore_snapshots_ = true,
                 import_restore_timeline_ = true;

    /** @brief Last Validate result, rendered as a list until the next Validate/Launch. */
    std::vector<std::string> report_errors_;
    std::vector<std::string> report_warnings_;
    bool                     report_ok_   = false; ///< whether validation passed
    bool                     have_report_ = false; ///< whether a report exists

    /**
     * @brief Backing store for the editable runstring. It is re-synced from the
     *        composed configuration whenever that changes and the box is not
     *        dirty; once the user edits it, the edits win until the reset icon
     *        clears the dirty flag.
     */
    std::vector<char> runstring_buf_;
    std::string       runstring_cache_;
    bool              runstring_dirty_ = false;

    /**
     * @brief One-shot: the first time the window renders, force the Configure tab
     *        unless a programmatic jump (menu "Load Project...", boot import) asked
     *        for Project. Without this, ImGui opens on whichever tab it happened to
     *        select last.
     */
    bool tabs_initialized_ = false;

    /** @brief Phase accumulator for the launch-progress spinner. */
    float launch_spinner_ = 0.f;

    /** @brief Read the import manifest when the selected file changes. */
    void readImportManifestIfChanged();
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
