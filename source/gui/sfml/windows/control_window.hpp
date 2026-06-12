#pragma once

#ifdef SFML_RENDER

#include <deque>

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

    void renderSimulationStats( GuiContext& ctx, double sim_t, double elapsed, size_t iter );
    void renderSimulationControls( GuiContext& ctx );
    void renderViewsSection( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
