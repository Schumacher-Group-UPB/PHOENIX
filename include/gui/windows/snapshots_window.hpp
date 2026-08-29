#pragma once

#ifdef SFML_RENDER

#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// "Snapshots" window: take / delete / rename / restore wavefunction snapshots
// and reset the run to its initial state. Split out of the Control window,
// which used to carry this section verbatim.
//
// Listed in BOTH app modes. Snapshots are host copies and stay readable after a
// Stop; only the actions that touch device state are disabled without a solver.
class SnapshotsWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

   private:
    // Which parts "Reset to Initial" / "Restore Selected" revert. Mirrors
    // SystemParameters::ResetFlag bit values.
    int reset_flags_ = PHOENIX::SystemParameters::ResetAll;

    // Reusable buffer for the rename modal (avoids a function-local static
    // shared across instances/frames).
    char rename_buf_[256] = {};

    // Dropdown (three checkboxes) for selecting which state parts to restore.
    // Returns true when the user changed the selection. `for_reset` selects
    // context-appropriate tooltips (Reset to Initial vs Restore Selected).
    bool renderResetFlagsPopup( const char* id, bool for_reset );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
