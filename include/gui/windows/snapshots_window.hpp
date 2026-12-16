#pragma once

/**
 * @file snapshots_window.hpp
 * @brief "Snapshots" window: take / restore / compare / preview snapshots.
 */

#ifdef SFML_RENDER

#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Snapshots" window: take, preview, compare, restore, rename and delete wavefunction
 * snapshots, and reset the run to its initial state.
 * @note Listed in BOTH app modes. Snapshots are host copies and stay readable after a
 * Stop; only the actions that touch device state are disabled without a solver.
 */
class SnapshotsWindow {
   public:

    /**
     * @brief Draws the toolbar (take, restore, compare, preview, storage, more) above the stored list.
     * Button presses are captured as an Actions value and acted on once at the end,
     * because take/restore/reset write the shared device staging buffer the solver
     * thread also uses: they run only when an action actually fired, and only with
     * the solver parked. A pause that could not be confirmed skips the action
     * instead of racing the run. Restoring can grow an envelope slot or rebuild
     * device storage, so the matrix and envelope registries are rebuilt afterwards
     * to drop their now-dangling pointers.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @note The rename modal must be begun in the scope of the host window, so its popup id
     * matches the one the Rename button opens. The Properties window hosts this body in the Data tab.
     */
    void renderBody( GuiContext& ctx );

   private:
    /**
     * @brief Device-touching actions requested during one frame.
     */
    struct Actions {
        bool take            = false; ///< Take a snapshot of the live state.
        bool restore         = false; ///< Restore the selected snapshot.
        bool remove          = false; ///< Delete the selected snapshot.
        bool restore_initial = false; ///< Reset the run to its initial state.
    };

    int reset_flags_ = PHOENIX::SystemParameters::ResetAll; ///< Which parts "Reset to Initial" / "Restore" revert. Mirrors SystemParameters::ResetFlag bit values.

    bool rename_requested_ = false; ///< The More popover asked for the rename modal; opened from the window scope so the popup id matches.

    char rename_buf_[256] = {}; ///< Reusable rename-modal buffer, avoiding a shared function-local static.

    /**
     * @brief Draws the toolbar and returns the device actions requested this frame.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @return [Actions] The requested take / restore / delete / reset actions.
     */
    Actions renderToolbar( GuiContext& ctx );

    /**
     * @brief Draws the storage popover body: where new snapshots are kept and how many are retained.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the snapshot manager.
     */
    void renderStorageBody( GuiContext& ctx );

    /**
     * @brief Draws the more popover body: rename, delete, restore scope and reset to the initial state.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the snapshot manager and solver state.
     * @param[in,out] actions [Actions&] Receives the delete and reset requests.
     */
    void renderMoreBody( GuiContext& ctx, Actions& actions );

    /**
     * @brief Draws the restore-scope switches (matrices, parameters, envelopes).
     * @param[in] for_reset [bool] Selects the tooltips of Reset to Initial rather than Restore.
     */
    void renderRestoreScope( bool for_reset );

    /**
     * @brief Draws the stored snapshots as a table; a click selects, a double click opens the preview.
     * With no snapshots it draws the empty state, whose action takes the first snapshot. A snapshot
     * still carrying its default time label is listed as "Snapshot N", so the time appears only in the Time column.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the snapshot manager and preview window.
     * @return [bool] True when the empty state's Take snapshot action was clicked.
     */
    bool renderList( GuiContext& ctx );

    /**
     * @brief Draws the rename modal for the selected snapshot.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the snapshot manager.
     */
    void renderRenameModal( GuiContext& ctx );

    /**
     * @brief Runs the requested actions with the solver parked and rebuilds the registries after a restore.
     * A restore also holds the display mutex, because it may replace the zone levels and the level display data that the panels read.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver, snapshot manager and timeline recorder.
     * @param[in] actions [const Actions&] The requested actions.
     */
    void applyActions( GuiContext& ctx, const Actions& actions );
};

}

#endif
