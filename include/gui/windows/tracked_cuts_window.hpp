#pragma once

#ifdef SFML_RENDER

#include <algorithm>
#include <string>

namespace PHOENIX::Gui {

struct GuiContext;

// Stable ImGui window id / menu label for a kymograph FFT sub-window
// (k-space spatial FFT or f-space spectrogram) of tracked cut `cut_idx`.
// Shared by window_dispatch (which registers the entries) and renderFftWindow
// (which begins the window under the same id).
inline std::string kymoFftWindowId( int cut_idx, bool spatial ) {
    return spatial ? "Kymo k-FFT##sfft_" + std::to_string( cut_idx )
                   : "Kymo f-FFT##tfft_" + std::to_string( cut_idx );
}

// "Kymograph" window: space-time heatmaps of tracked line cuts, with
// optional k-space (spatial FFT) and spectrogram (temporal FFT) panels.
// The FFT panels are separate dispatch-table windows (see renderFftWindow)
// so each can be docked anywhere or popped into its own OS window.
class TrackedCutsWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

    // Renders one k-space / spectrogram window for tracked cut `cut_idx`.
    // Registered as a dispatch-table entry, so it docks and pops out exactly
    // like any other window. `spatial` selects the k-FFT (true) vs f-FFT
    // (false) panel.
    void renderFftWindow( GuiContext& ctx, int cut_idx, bool spatial );

    // Display-window depth (frames shown / FFT'd) — persisted with the layout
    // (plan 07). Distinct from the retained-buffer cap on TrackedCutSeries.
    int  windowDepth() const { return hist_window_; }
    void setWindowDepth( int w ) { hist_window_ = std::max( 10, w ); }

   private:
    int   hist_window_    = 256;
    float fft_interval_s_ = 0.5f; // "Default FFT rate": seeded into each cut's cadences on first sight

    // Short-lived export feedback (subplan 10): the message from the last
    // Export CSV, faded by exportStatusLine() after ~5 s.
    std::string last_export_;
    float       last_export_age_ = 0.f;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
