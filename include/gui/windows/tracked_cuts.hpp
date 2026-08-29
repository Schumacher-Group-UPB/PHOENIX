#pragma once

#ifdef SFML_RENDER

#include <chrono>
#include <complex>
#include <deque>
#include <string>
#include <vector>

#include "gui/widgets/plot_controls.hpp" // AxisFollow / FftCadence

namespace PHOENIX::Gui {

struct GuiContext;

// Kymograph (space-time) accumulation of a line cut.
struct TrackedCut {
    int         matrix_idx  = 0;
    int         slice_axis  = 0; // 0 = fixed col (vary Y), 1 = fixed row (vary X)
    int         slice_index = 0; // column or row index in original matrix
    int         slice_len   = 0; // spatial width of the cut (N_r or N_c)
    std::string label;
    bool        enabled    = true;
    bool        is_complex = false;

    std::deque<float>              times;
    std::deque<std::vector<float>> frames_abs;
    std::deque<std::vector<float>> frames_re;
    std::deque<std::vector<float>> frames_im;
    std::deque<std::vector<float>> frames_arg;

    static constexpr int kMaxHist = 8192; // buffer ceiling (owner: "max should be ~8k")

    // NOTE: ordering differs from Gui::DisplayMode (Abs first) — do not merge.
    enum class DisplayComp { Abs = 0, Abs2, Re, Im, Arg } display_comp = DisplayComp::Abs;

    bool   use_manual_range = false;
    double manual_min = 0.0, manual_max = 1.0;
    int    colormap_idx = -1; // -1 = auto

    // The FFT toggles double as the open flags of the k-FFT / f-FFT windows:
    // checking one registers a dispatch-table window (dockable, poppable),
    // closing that window (X) clears the toggle again.
    bool show_spatial_fft  = false;
    bool show_temporal_fft = false;

    // What a spectrum heatmap displays for each FFT bin.
    enum class FftComponent { Abs = 0, Abs2, Re, Im };
    // Per-heatmap display filters for the two FFT windows.
    FftComponent sfft_comp = FftComponent::Abs;
    FftComponent tfft_comp = FftComponent::Abs;
    bool sfft_log = false;
    bool tfft_log = false;

    // Per-heatmap view state (each kymograph heatmap zooms independently).
    // x = horizontal axis, y = vertical axis. Follow is cleared per-axis by
    // breakFollowOnInteraction when the user zooms/pans that axis; the shared
    // Kymograph uses Auto Y (time, scrolling) + Auto X (position, constant).
    AxisFollow main_follow; // main heatmap axes follow the newest data
    AxisFollow sfft_follow; // k-FFT axes follow the newest data
    AxisFollow tfft_follow; // f-FFT axes follow the newest data
    bool main_minimap = true; // corner minimap on the main heatmap
    bool sfft_minimap = true; // corner minimap on the k-FFT heatmap
    bool tfft_minimap = true; // corner minimap on the f-FFT heatmap
    // Main-heatmap overlays
    bool main_track = true;   // position of the maximum |value| per frame, as a line
    bool main_now   = true;   // horizontal cursor at the current simulation time

    // ---- Per-transform recompute cadence (each FFT popout owns its own) ----
    // Seeded from the Kymograph's "Default FFT rate" on first sight
    // (cadence_seeded); the FftCadence default (0.5 s) is the fallback for
    // cuts created outside the Kymograph.
    FftCadence sfft_cadence; // k-FFT: spatial transform of each frame
    FftCadence tfft_cadence; // f-FFT: temporal transform of each column
    bool cadence_seeded = false;

    // ---- FFT caches (each rebuilt at most once per fft interval) ----
    // The cached data is the COMPLEX spectrum; the displayed component (abs /
    // abs² / re / im) and log scale are applied per frame, so switching a
    // filter never needs a re-FFT.
    std::chrono::steady_clock::time_point sfft_last_time {}; // epoch → first compute
    std::chrono::steady_clock::time_point tfft_last_time {};
    // Spatial FFT cache: n_frames × sfft_half_s complex bins.
    std::vector<std::complex<float>> sfft_cmplx;
    int  sfft_half_s = 0;
    int  sfft_cache_offset = -1, sfft_cache_n = -1; // window the cache was built from
    double sfft_k_max = 1.0;
    // Temporal FFT cache: tfft_half_t × tfft_n_cols complex bins.
    std::vector<std::complex<float>> tfft_cmplx;
    int  tfft_half_t = 0;
    int  tfft_n_cols = 0;
    int  tfft_cache_offset = -1, tfft_cache_n = -1; // window the cache was built from
    double tfft_f_max = 1.0;
};

// All tracked cuts plus their per-frame sampling. Cuts are created from the
// matrix panels (line-cut mode) and rendered by the Kymograph window.
class TrackedCutSeries {
   public:
    std::vector<TrackedCut> cuts;
    int                     max_hist = 1024; // FIFO depth, user-settable (cap TrackedCut::kMaxHist)

    // Extract one spatial slice per enabled cut from the synced host matrices
    // (locks the display mutex when a solver thread is attached).
    void sample( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
