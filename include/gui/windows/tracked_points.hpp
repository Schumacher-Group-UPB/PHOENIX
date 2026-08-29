#pragma once

#ifdef SFML_RENDER

#include <deque>
#include <string>
#include <vector>
#include "imgui.h"

namespace PHOENIX::Gui {

struct GuiContext;

// ImGui window id of the Time Evolution window (subplan 02, Task 7). Must match
// the dispatch-table registration and beginWindow() exactly — never rename.
constexpr const char* kTimeEvolutionWindowId = "Time Evolution##tev";

// Time-series of a single pixel across matrices.
struct TrackedPoint {
    int         matrix_idx = 0;            // index into the matrix registry
    int         col = 0, row = 0;          // pixel coords in original matrix (ci, ri)
    float       x_phys = 0.f, y_phys = 0.f; // physical coordinates at time of creation
    std::string label;                     // e.g. "Psi+ @ (100, 50)  t₀=5.2 ps"
    bool        enabled    = true;
    bool        is_complex = false;

    std::deque<float> times;
    std::deque<float> values_abs, values_re, values_im, values_arg;
    static constexpr int kMaxHist = 8192;

    // Which components to show in the time-evolution plot
    bool show_abs  = true;
    bool show_abs2 = false;
    bool show_re   = false;
    bool show_im   = false;
    bool show_arg  = false;

    // Which components to show in the FFT sub-plot (independent of time series)
    bool fft_show_abs  = true;
    bool fft_show_abs2 = false;
    bool fft_show_z    = false; // complex FFT: |FFT(Re + i·Im)|
    bool fft_show_re   = false;
    bool fft_show_im   = false;
    bool fft_show_arg  = false;

    ImVec4 color = { 1.f, 1.f, 1.f, 1.f }; // per-point display color; auto-assigned, user-editable
};

// All tracked points plus their per-frame sampling. Points are created from
// the matrix panels (right-click) and rendered by the Time Evolution window.
class TrackedPointSeries {
   public:
    std::vector<TrackedPoint> points;
    int                       max_hist = 1024; // FIFO depth, user-settable

    // Set by the matrix view's crosshair context menu ("Jump To", subplan 02
    // Task 7); consumed by the Time Evolution point list, which scrolls that
    // point into view and then resets the field to -1.
    int focus_point_request = -1;

    // Append with an auto-assigned HSV-cycled color.
    void add( TrackedPoint tp );

    // Sample every enabled point from the synced host matrices (locks the
    // display mutex when a solver thread is attached).
    void sample( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
