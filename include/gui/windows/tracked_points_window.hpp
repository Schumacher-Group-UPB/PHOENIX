#pragma once

#ifdef SFML_RENDER

#include <map>
#include <string>
#include <vector>
#include "imgui.h"

namespace PHOENIX::Gui {

struct GuiContext;
struct TrackedPoint;

// "Time Evolution" window: time series and FFT spectra of all tracked
// points, with window functions, autoscale handling and peak analysis.
class TrackedPointsWindow {
   public:
    bool open = false;

    // True while the time-series plot is hovered; the matrix panels read this
    // to highlight their tracked-point markers.
    bool ts_hovered = false;

    void render( GuiContext& ctx );

   private:
    // Peak-analysis sub-window state (FFT spectra cached per tracked point).
    struct PeakAnalysisUI {
        bool  show      = false;
        float threshold = 0.05f;
        int   max_peaks = 8;
        struct Cache { std::vector<float> freq, mag; std::string point_name; ImVec4 col; };
        std::map<int, Cache> cache;
    };

    bool  overlay_mode_    = true; // true = all in one graph, false = individual
    int   hist_window_     = 1024; // how many samples to show and FFT
    bool  show_fft_        = false;
    bool  autoscale_ts_    = true;
    bool  autoscale_fft_   = true;
    bool  fft_hovered_     = false;
    bool  show_window_fn_  = false; // show the window-function panel
    bool  apply_smoothing_ = false; // apply custom window to FFT
    bool  smooth_preview_  = false; // also apply window to time-series line plots
    int   window_fn_type_  = 3;     // 0=Gaussian 1=Hann 2=Blackman 3=Flat
    float window_fn_sigma_ = 0.4f;  // Gaussian sigma (fraction of half-window)
    int   window_fn_power_ = 1;     // super-Gaussian exponent N in exp(-(x²)^N)

    PeakAnalysisUI peak_ui_;

    // State for the point rename modal (members, not function-locals, so they
    // are per-window and never go stale across delete/erase).
    int    rename_idx_ = -1;
    char   rename_buf_[256] = {};

    void renderControlsRow( GuiContext& ctx );
    void renderWindowFnPanel();
    void renderPointList( GuiContext& ctx );
    void renderPeakAnalysisWindow();
    void exportCsv( GuiContext& ctx, const std::string& path );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
