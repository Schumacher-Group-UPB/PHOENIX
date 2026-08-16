#pragma once

#ifdef SFML_RENDER

#include <deque>

#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// "Control" window (docked left): simulation stats with dt mini-plot and
// ETA, pause/resume, snapshot management, output controls and view list.
class ControlWindow {
   public:
    void render( GuiContext& ctx, double sim_t, double elapsed, size_t iter );

   private:
    // ---- dt history for the mini-plot ----
    std::deque<float> dt_history_;
    static constexpr int kDtHistMax = 256;

    // ---- ETA rolling-average state ----
    struct RateSample {
        double sim_t;
        double elapsed;
    };
    std::deque<RateSample> rate_history_;
    static constexpr int kRateHistMax = 100;

    // Which parts "Reset to Initial" / "Restore Selected" revert. Mirrors
    // SystemParameters::ResetFlag bit values.
    int reset_flags_ = PHOENIX::SystemParameters::ResetAll;

    // Reusable buffer for the snapshot rename modal (avoids a function-local
    // static shared across instances/frames).
    char snap_rename_buf_[256] = {};

    void renderSimulationStats( GuiContext& ctx, double sim_t, double elapsed, size_t iter );
    void renderSimulationControls( GuiContext& ctx );
    void renderViewsSection( GuiContext& ctx );

    // Dropdown (three checkboxes) for selecting which state parts to restore.
    // Returns true when the user changed the selection.
    bool renderResetFlagsPopup( const char* label );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
