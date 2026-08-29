#pragma once

#ifdef SFML_RENDER

#include <deque>
#include <string>
#include <vector>
#include "imgui.h"
#include "gui/widgets/plot_controls.hpp" // CompBits / CompAbs / ...

namespace PHOENIX::Gui {

struct GuiContext;

// ImGui window ids of the Time Evolution window and its FFT popout (subplan
// 04). Must match the dispatch-table registrations and beginWindow() calls
// exactly — never rename.
constexpr const char* kTimeEvolutionWindowId    = "Time Evolution##tev";
constexpr const char* kTimeEvolutionFftWindowId = "Time Evolution FFT##tevfft";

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

    // Which components to show in the time-evolution plot / FFT popout, as
    // CompBits masks (the legacy individual show_* bools migrated 2026-08-29;
    // accessors below keep call sites readable).
    unsigned ts_mask  = CompAbs;
    unsigned fft_mask = CompAbs; // CompZ is only meaningful for complex matrices

    bool showAbs()  const { return ( ts_mask  & CompAbs  ) != 0; }
    bool showAbs2() const { return ( ts_mask  & CompAbs2 ) != 0; }
    bool showRe()   const { return ( ts_mask  & CompRe   ) != 0; }
    bool showIm()   const { return ( ts_mask  & CompIm   ) != 0; }
    bool showArg()  const { return ( ts_mask  & CompArg  ) != 0; }
    bool fftShowAbs()  const { return ( fft_mask & CompAbs  ) != 0; }
    bool fftShowAbs2() const { return ( fft_mask & CompAbs2 ) != 0; }
    bool fftShowZ()    const { return ( fft_mask & CompZ    ) != 0; }
    bool fftShowRe()   const { return ( fft_mask & CompRe   ) != 0; }
    bool fftShowIm()   const { return ( fft_mask & CompIm   ) != 0; }
    bool fftShowArg()  const { return ( fft_mask & CompArg  ) != 0; }

    // Point-card state (subplan 04): collapsed/expanded, focus flash frames.
    bool expanded     = false;
    int  flash_frames = 0;

    ImVec4 color = { 1.f, 1.f, 1.f, 1.f }; // per-point display color; auto-assigned, user-editable

    // Dominant-peak track (subplan 04): simulation time / frequency / amplitude
    // of the strongest spectrum peak, appended on each FFT-popout recompute.
    // A short-time Fourier readout: the spectrum is already computed over the
    // trailing window, recording its dominant peak is nearly free.
    std::deque<float> peak_t;
    std::deque<float> peak_freq;
    std::deque<float> peak_amp;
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
