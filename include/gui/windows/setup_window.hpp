#pragma once

/**
 * @file setup_window.hpp
 * @brief "Setup" workspace: configure and launch the next run.
 */

#ifdef SFML_RENDER

#include <array>
#include <map>
#include <string>
#include <vector>

#include "gui/core/window_frame.hpp"
#include "system/phoenix_project.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Setup" workspace: the window that exists INSTEAD of the Control window
 * while no run is active (AppMode::Setup).
 *
 * It configures and launches the next run through two tabs: "Configure" (workspace,
 * structural and launch settings) and "Project" (import a .phoenix, additive
 * export-at-end). A launch bar above the tabs (Launch, Validate, Start paused, the
 * validation report) stays visible while the tab body scrolls. The Configure tab is a
 * stack of collapsible sections in workflow order: system and workspace, grid, initial
 * state, time and solver, output and processing, hardware, and the runstring. It owns:
 *
 *  - The workspace directory. Each launch gets its own <workspace>/run_NNN/ subfolder;
 *    layouts and configs stay at the root.
 *  - The six STRUCTURAL parameters. They have no registry setter on purpose (config
 *    load and timeline replay both walk `d.set` unconditionally), so they are staged
 *    as TEXT in the shared SetupModel and merged by composeLaunchRunstring().
 *  - The launch-critical combos (precision, backend, device, iterator), which do have
 *    setters and are driven straight through the registry.
 *
 * Everything else is edited in the ordinary Parameters window, available in both modes.
 */
class SetupWindow {
   public:
    bool open = true; ///< Non-closable, like the Control window it replaces: closing the only way to start a run would leave the application with no way forward.

    /**
     * @brief Draws the Setup window and its tab bar.
     * The ImGui id stays "Setup##setup" because users' imgui.ini dock layouts
     * reference it. On the first real render the Configure tab is forced, so a fresh
     * start never lands on Project; a programmatic jump (menu "Load Project...", a
     * boot import) still wins, and an offscreen screenshot capture must not consume
     * that one-shot because it forces its own tab.
     * @param[in,out] ctx [GuiContext&] Context owning the setup model and the active system.
     */
    void render( GuiContext& ctx );

    /**
     * @brief The window's tabs (label + body): Configure and Project. The single source
     * of truth: render() draws them via tabBar(), and buildWindowTable() reads the
     * labels from the same call, so both are automatically screenshot candidates.
     * @param[in,out] ctx [GuiContext&] Context owning the setup model and the active system.
     * @return [std::vector<TabPage>] The Configure and Project tab pages.
     */
    std::vector<TabPage> tabs( GuiContext& ctx );

    /**
     * @brief Records a deferred launch request rejected at the frame boundary, so the
     * failure lands in the same report list the Validate button fills.
     * @param[in] ok [bool] Whether the configuration validated.
     * @param[in] errors [std::vector<std::string>] Validation errors, shown as a list.
     * @param[in] warnings [std::vector<std::string>] Validation notes, shown as a list.
     */
    void setLaunchReport( bool ok, std::vector<std::string> errors, std::vector<std::string> warnings );

   private:
    /**
     * @brief The collapsible sections of the Configure tab, in display order.
     */
    enum class Section { System, Grid, Initial, Solver, Output, Hardware, Runstring, Count };

    /**
     * @brief Draws a section header and reports whether its body is shown.
     * @param[in] section [Section] Section whose open state is read and toggled.
     * @param[in] id [const char*] ImGui id of the header.
     * @param[in] label [const char*] Header text.
     * @return [bool] true when the section body must be drawn.
     */
    bool beginSection( Section section, const char* id, const char* label );

    /**
     * @brief Render the Configure tab as a stack of collapsible sections in workflow order.
     * The system picker is a row of selector cards rather than a dropdown because the
     * built-ins are few and always present: each card shows the document's title and
     * description, and clicking one only stages it for the next launch — a switch
     * rebuilds the session, so it must never fire from the picker itself. The workspace row
     * normalises its trailing separator the way FileHandler::init does and moves both
     * path fields, which is safe because no run exists yet.
     * @param[in,out] ctx [GuiContext&] Context owning the setup model and the active system.
     */
    void renderConfigureTab( GuiContext& ctx );
    /**
     * @brief Render the Project tab: inline import review + additive export-at-end.
     * A staged import replaces the whole body with its review, so the toggles are only
     * offered while nothing is staged. Clearing drops the staged import but keeps the
     * export-at-end and start-paused settings, which belong to the launch, not to the
     * project.
     * @param[in,out] ctx [GuiContext&] Context owning the setup model and the active system.
     */
    void renderProjectTab( GuiContext& ctx );
    /**
     * @brief Raise a deferred import request, launching the run when @p run_now.
     * @param[in,out] ctx [GuiContext&] Context owning the setup model and the active system.
     * @param[in] run_now [bool] True for "Import & run now".
     */
    void raiseImport( GuiContext& ctx, bool run_now );

    /**
     * @brief Configure tab section: the system picker cards, the Load file button and a hint while a different system is selected.
     * @param[in,out] ctx [GuiContext&] Context owning the system catalog and setup model.
     */
    void renderSystemSection( GuiContext& ctx );
    /**
     * @brief Configure tab section: the workspace path field and its Browse button.
     * @param[in,out] ctx [GuiContext&] Context whose active system holds the workspace paths.
     */
    void renderWorkspaceSection( GuiContext& ctx );
    /**
     * @brief Configure tab section: grid size, system size and boundary rows and a labelled button that reseeds the staged fields.
     * @param[in,out] ctx [GuiContext&] Context owning the staged structural values.
     */
    void renderGridSection( GuiContext& ctx );
    /**
     * @brief Configure tab section: the file-output switch, the output phases and the processing-channel table.
     * The widgets edit the parameters' output plan and output schedule directly, which the launch runstring serialises as `--process` clauses.
     * @param[in,out] ctx [GuiContext&] Context whose active system holds the output plan.
     */
    void renderOutputSection( GuiContext& ctx );
    /**
     * @brief The output phase rows (initial, interval, final, `at` times, history matrices) with their overrides.
     * @param[in,out] ctx [GuiContext&] Context whose active system holds the output plan.
     */
    void renderOutputPhases( GuiContext& ctx );
    /**
     * @brief Configure tab section: the `--initRandom` card (switch, amplitude, seed, distribution, correlation length), preceded by a note on where envelopes are edited.
     * @param[in,out] ctx [GuiContext&] Context whose active system holds the random-initialisation settings.
     */
    void renderInitialStateSection( GuiContext& ctx );
    /**
     * @brief Configure tab section: precision, backend cards and device selector.
     * @param[in,out] ctx [GuiContext&] Context whose active system receives the registry writes.
     */
    void renderDeviceSection( GuiContext& ctx );
    /**
     * @brief Configure tab section: the simulation end time and the fixed timestep.
     * Both write through their registry setters, which is all a launch needs because no solver exists yet.
     * @param[in,out] ctx [GuiContext&] Context whose active system receives the registry writes.
     */
    void renderTimeRows( GuiContext& ctx );
    /**
     * @brief Recomposes the launch runstring from the staged configuration.
     * The composed text refreshes the editable buffer unless the user has edited it; the text
     * a Launch or Validate runs is left in `effective_runstring_`.
     * @param[in,out] ctx [GuiContext&] Context owning the setup model and the active system.
     */
    void refreshRunstring( GuiContext& ctx );
    /**
     * @brief Replaces the editable runstring buffer with @p text.
     * @param[in] text [const std::string&] New buffer content.
     */
    void syncRunstringBuffer( const std::string& text );
    /**
     * @brief The launch bar above the tabs: Launch, Validate, Start paused, a one-line summary and the validation report.
     * @param[in,out] ctx [GuiContext&] Context that receives the pending launch request.
     */
    void renderLaunchBar( GuiContext& ctx );
    /**
     * @brief Configure tab section: the editable runstring with Parameters, Copy, Save, Load and reset actions.
     * @param[in,out] ctx [GuiContext&] Context supplying the workspace and the project dialog.
     */
    void renderRunstringSection( GuiContext& ctx );
    /**
     * @brief Project tab section: the staged-import review or the file picker with restore toggles.
     * @param[in,out] ctx [GuiContext&] Context owning the setup model.
     */
    void renderImportSection( GuiContext& ctx );
    /**
     * @brief Project tab section: the export-at-end switch and path field.
     * @param[in,out] ctx [GuiContext&] Context owning the setup model.
     */
    void renderExportSection( GuiContext& ctx );

    char workspace_buf_[512] = {}; ///< Edit buffer for the workspace path, seeded from the live --path once.
    bool workspace_synced_   = false; ///< whether the buffer was seeded

    bool grid_link_   = false; ///< X/Y link toggle for the Grid size row: editing one axis mirrors the other.
    bool system_link_ = false; ///< X/Y link toggle for the System size row: editing one axis mirrors the other.

    char export_buf_[512] = {}; ///< Edit buffer + sync flag for the export-at-end path (SetupModel::export_path).
    bool export_synced_   = false; ///< whether the buffer was seeded

    char         import_path_[512] = {}; ///< Import review (Project tab): file, its manifest and the per-member restore toggles, staged into SetupModel on "Import".
    std::string  last_import_loaded_;              ///< file the manifest was last read from
    bool         import_manifest_loaded_ = false;  ///< whether a manifest is loaded
    PhoenixManifest import_manifest_;              ///< the loaded manifest
    int          import_mode_ = 0;                 ///< 0 = resume, 1 = replay
    bool         import_restore_matrices_ = true, import_restore_state_ = true, ///< import restore toggles
                 import_restore_layout_ = true, import_restore_snapshots_ = true,
                 import_restore_timeline_ = true;

    std::vector<std::string> report_errors_; ///< Last Validate result, rendered as a list until the next Validate/Launch.
    std::vector<std::string> report_warnings_; ///< Notes of the last Validate or launch report.
    bool                     report_ok_   = false; ///< whether validation passed
    bool                     have_report_ = false; ///< whether a report exists

    std::vector<char> runstring_buf_; ///< Backing store for the editable runstring. Re-synced from the composed configuration whenever that changes and the box is not dirty; once the user edits it, the edits win until the reset icon clears the dirty flag.
    std::string       runstring_cache_; ///< Runstring composed from the staged configuration on the previous frame.
    std::string       effective_runstring_; ///< Text Launch and Validate run this frame: the edited buffer, or the composed runstring while the buffer is empty.
    std::array<bool, static_cast<std::size_t>( Section::Count )> section_open_ = { true, true, false, false, false, false, false }; ///< Open state of the Configure sections; only System and Grid start open, so the window stays short.
    bool              runstring_dirty_ = false; ///< True once the user edited the runstring text.

    bool tabs_initialized_ = false; ///< One-shot: on the first render, force the Configure tab unless a programmatic jump (menu "Load Project...", boot import) asked for Project.

    std::map<std::string, std::string> phase_texts_; ///< Edit text of the output phase selection fields and the channel `at` fields, keyed by ImGui id.

    float launch_spinner_ = 0.f; ///< Phase accumulator for the launch-progress spinner.

    /**
     * @brief Read the import manifest when the selected file changes.
     * Reading the manifest is also what re-seeds the restore toggles, so a file that
     * fails to read leaves them untouched rather than half-set.
     */
    void readImportManifestIfChanged();
};

}

#endif
