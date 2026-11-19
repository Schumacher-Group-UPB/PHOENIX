#pragma once

/**
 * @file snapshots_window.hpp
 * @brief "Snapshots" window: take / delete / rename / restore snapshots.
 */

#ifdef SFML_RENDER

#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Snapshots" window: take / delete / rename / restore wavefunction
 * snapshots and reset the run to its initial state.
 * @note Listed in BOTH app modes. Snapshots are host copies and stay readable after a
 * Stop; only the actions that touch device state are disabled without a solver.
 */
class SnapshotsWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the storage, actions and reset groups around the stored list.
     * Button presses are captured by the group lambdas and acted on once at the end,
     * because take/restore/reset write the shared device staging buffer the solver
     * thread also uses: they run only when an action actually fired, and only with
     * the solver parked. A pause that could not be confirmed skips the action
     * instead of racing the run. Restoring can grow an envelope slot or rebuild
     * device storage, so the matrix and envelope registries are rebuilt afterwards
     * to drop their now-dangling pointers.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @note The rename modal must be begun in this window's scope, so its popup id
     * matches the one the Rename button opens.
     */
    void render( GuiContext& ctx );

   private:
    int reset_flags_ = PHOENIX::SystemParameters::ResetAll; ///< Which parts "Reset to Initial" / "Restore Selected" revert. Mirrors SystemParameters::ResetFlag bit values.

    char rename_buf_[256] = {}; ///< Reusable rename-modal buffer, avoiding a shared function-local static.

    /**
     * @brief Draws the restore-scope dropdown and reports whether the selection changed.
     * @param[in] id [const char*] ImGui id of the combo.
     * @param[in] for_reset [bool] selects context-appropriate tooltips (Reset to Initial vs
     * Restore Selected).
     * @return [bool] true when the user changed the selection.
     */
    bool renderResetFlagsPopup( const char* id, bool for_reset );
};

}

#endif
