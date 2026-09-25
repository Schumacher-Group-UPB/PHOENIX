#pragma once

/**
 * @file analysis_window.hpp
 * @brief GUI window for the system-declared observables (M6.2) and the
 *        `--trackRadial` / `--trackMode` analysis tracks (M6.5).
 *
 * One tabbed window: Observables | Radial | Mode. Display + add controls; the
 * heavy lifting stays in the session's AnalysisEngine, which samples all three
 * on the `stats` channel. This window only reads the engine.
 *
 * It is a plain window: `bool open` + `render(GuiContext&)`, registered in
 * window_dispatch.cpp. Never rename its id.
 */

#ifdef SFML_RENDER

#include "imgui.h"

namespace PHOENIX::Gui {

struct GuiContext;

/** @brief ImGui window id; must match the dispatch-table registration exactly. */
constexpr const char* kAnalysisWindowId = "Analysis##analysis";

/** @brief Observables + radial/mode tracker window. */
class AnalysisWindow {
   public:
    bool open = false; ///< whether the window is shown

    /** @brief Render one frame (no-op when closed). */
    void render( GuiContext& ctx );

   private:
    void renderObservables( GuiContext& ctx );
    void renderRadial( GuiContext& ctx );
    void renderMode( GuiContext& ctx );

    // Observables tab state.
    bool show_all_observables_ = false; ///< overlay every observable in one plot
    int  selected_observable_  = 0;

    // Radial tab add-controls + selection.
    int   radial_matrix_ = 0;
    float radial_cx_     = 0.f, radial_cy_ = 0.f, radial_radius_ = 0.f;
    int   radial_bins_   = 64;
    int   radial_comp_   = 0; ///< 0=abs2 1=abs 2=re 3=im
    char  radial_tag_[64] = "";
    int   radial_selected_ = 0;
    int   radial_bin_sel_  = 0; ///< which radial bin to plot over time

    // Mode tab add-controls + selection.
    int   mode_matrix_ = 0;
    char  mode_ref_[512] = "";
    char  mode_tag_[64]  = "";
    int   mode_selected_ = 0;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
