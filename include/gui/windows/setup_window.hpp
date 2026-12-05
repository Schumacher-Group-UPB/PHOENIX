#pragma once

/**
 * @file setup_window.hpp
 * @brief "Setup" workspace: configure and launch the next run.
 */

#ifdef SFML_RENDER

#include <map>
#include <string>
#include <vector>

#include "gui/core/property_spec.hpp"
#include "gui/windows/detail/launch_preview.hpp"
#include "system/phoenix_project.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief The staged-launch content of the Properties window (no window of its own).
 *
 * It draws the custom rows of the registry-driven rail tabs (see property_spec.hpp) that configure and
 * launch the next run: the system cards and workspace, the grid pairs and boundary, the random initial
 * state, the solver and launch-shape rows, the output phases, the hardware cards, the launch bar with its
 * preview and the runstring; renderProjectSection() draws the Data tab's project import/export. The class
 * owns:
 *
 *  - The workspace directory. Each launch gets its own <workspace>/run_NNN/ subfolder;
 *    layouts and configs stay at the root.
 *  - The STRUCTURAL parameters. They have no registry setter on purpose (config
 *    load and timeline replay both walk `d.set` unconditionally), so they are staged
 *    as TEXT in the shared SetupModel and merged by composeLaunchRunstring().
 *  - The runstring buffer, the launch report and the debounced launch preview.
 *
 * Every other registry key is a plain parameter row of the Properties window.
 */
class SetupWindow {
   public:
    /**
     * @brief Per-frame preparation in Setup mode: seeds the staged values once and recomposes the launch runstring.
     * Called every frame by the Properties window and before the top bar's Launch button, so the runstring a
     * launch uses is current whichever tab is shown.
     * @param[in,out] ctx [GuiContext&] Context owning the setup model and the active system.
     */
    void prepare( GuiContext& ctx );

    /**
     * @brief Requests a launch of the current runstring (the Launch button of the top bar).
     * @param[in,out] ctx [GuiContext&] Context that receives the pending launch request.
     */
    void requestLaunch( GuiContext& ctx );

    /**
     * @brief Releases a hand-edited runstring pin.
     * Called when a session was launched: the new session's configuration is what the next launch is composed from,
     * so the pinned text of the previous launch must not outlive it.
     */
    void discardRunstringEdits();

    /**
     * @brief Draws one custom row of a rail tab that is made of staged-launch content.
     * Rows that only apply before a launch are drawn Locked while a run exists.
     * @param[in,out] ctx [GuiContext&] Context owning the setup model and the active system.
     * @param[in] row [CustomRow] Widget to draw: SystemCards, Workspace, GridPoints, GridSpacing, GridSize, Boundary, InitRandom, EnvelopeHint, SolverScheme, LaunchShape, OutputFiles, Backend, Device, LaunchBar, StartPaused, LaunchPreview or Runstring; other values draw nothing.
     * @param[in] arg [int] Row argument (the part of InitRandom).
     */
    void renderCustom( GuiContext& ctx, CustomRow row, int arg );

    /**
     * @brief Draws the Data tab's project import/export card.
     * @param[in,out] ctx [GuiContext&] Context owning the setup model and the active system.
     */
    void renderProjectSection( GuiContext& ctx );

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
     * @brief Render the project import/export body: inline import review + additive export-at-end.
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
     * @brief The system picker cards, the Load file button and the notes about the staged system.
     * @param[in,out] ctx [GuiContext&] Context owning the system catalog and setup model.
     */
    void renderSystemCards( GuiContext& ctx );
    /**
     * @brief The workspace row: path field and Browse button, with the run-output folder as the tooltip.
     * @param[in,out] ctx [GuiContext&] Context whose active system holds the workspace paths.
     */
    void renderWorkspace( GuiContext& ctx );
    /**
     * @brief The Points, Spacing or Size row of the grid, a paired X/Y field over the staged `--N` and `--L`.
     * Spacing is a view over both: dx = L / (N - 1), and editing dx rewrites L = (N - 1) dx while N stays.
     * @param[in,out] ctx [GuiContext&] Context owning the staged structural values.
     * @param[in] row [CustomRow] GridPoints, GridSpacing or GridSize.
     */
    void renderGridRow( GuiContext& ctx, CustomRow row );
    /**
     * @brief The two boundary rows (X and Y) over the staged `--boundary`.
     * @param[in,out] ctx [GuiContext&] Context owning the staged structural values.
     */
    void renderBoundary( GuiContext& ctx );
    /**
     * @brief One row of the random initial state.
     * @param[in,out] ctx [GuiContext&] Context whose active system holds the random-initialisation settings.
     * @param[in] part [int] 0 switch, 1 amplitude, 2 distribution, 3 correlation length.
     */
    void renderInitRandom( GuiContext& ctx, int part );
    /**
     * @brief Backend cards.
     * @param[in,out] ctx [GuiContext&] Context whose active system receives the registry writes.
     */
    void renderBackend( GuiContext& ctx );
    /**
     * @brief Device selector row.
     * @param[in,out] ctx [GuiContext&] Context whose active system receives the registry writes.
     */
    void renderDevice( GuiContext& ctx );
    /**
     * @brief The file-output switch and the output phase rows (initial, interval, final, `at` times, history matrices) with their overrides.
     * The widgets edit the parameters' output plan and output schedule directly, which the launch runstring serialises as `--process` clauses.
     * @param[in,out] ctx [GuiContext&] Context whose active system holds the output plan.
     */
    void renderOutputFiles( GuiContext& ctx );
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
     * @brief Re-parses the effective runstring into `preview_` once it has been unchanged for a moment.
     * @param[in] ctx [const GuiContext&] Context; a screenshot capture parses at once.
     */
    void refreshLaunchPreview( const GuiContext& ctx );
    /**
     * @brief The Validate button, the launch progress and the validation report.
     * @param[in,out] ctx [GuiContext&] Context that receives the pending launch request.
     */
    void renderLaunchBar( GuiContext& ctx );
    /**
     * @brief The "Launches: ..." line and the launch warnings: no pump in a driven system, a missing load file, a zero initial state, a library rejection and a hand-edited pinned runstring.
     */
    void renderLaunchPreview();
    /**
     * @brief The editable runstring with Copy, Save, Load and reset actions.
     * @param[in,out] ctx [GuiContext&] Context supplying the workspace and the project dialog.
     */
    void renderRunstring( GuiContext& ctx );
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

    bool grid_link_    = false; ///< X/Y link toggle of the Points row: editing one axis mirrors the other.
    bool spacing_link_ = false; ///< X/Y link toggle of the Spacing row.
    bool system_link_  = false; ///< X/Y link toggle of the Size row.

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
    bool              runstring_dirty_ = false; ///< True once the user edited the runstring text.


    std::map<std::string, std::string> phase_texts_; ///< Edit text of the output phase selection fields and the channel `at` fields, keyed by ImGui id.

    float launch_spinner_ = 0.f; ///< Phase accumulator for the launch-progress spinner.

    LaunchPreview preview_;              ///< What the effective runstring launches, parsed by the library.
    std::string   preview_source_;       ///< Runstring `preview_` was (or is being) parsed from.
    bool          preview_pending_ = false; ///< The runstring changed and has not been re-parsed yet.
    double        preview_due_     = 0.0;   ///< ImGui time at which the pending re-parse runs.

    /**
     * @brief Read the import manifest when the selected file changes.
     * Reading the manifest is also what re-seeds the restore toggles, so a file that
     * fails to read leaves them untouched rather than half-set.
     */
    void readImportManifestIfChanged();
};

}

#endif
