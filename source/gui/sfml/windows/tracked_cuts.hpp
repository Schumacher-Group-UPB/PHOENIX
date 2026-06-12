#pragma once

#ifdef SFML_RENDER

#include <chrono>
#include <deque>
#include <string>
#include <vector>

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

    static constexpr int kMaxHist = 1024;

    // NOTE: ordering differs from Gui::DisplayMode (Abs first) — do not merge.
    enum class DisplayComp { Abs = 0, Abs2, Re, Im, Arg } display_comp = DisplayComp::Abs;

    bool   use_manual_range = false;
    double manual_min = 0.0, manual_max = 1.0;
    int    colormap_idx = -1; // -1 = auto

    bool show_spatial_fft  = false;
    bool show_temporal_fft = false;

    // ---- FFT cache (rebuilt at most once per fft interval) ----
    std::chrono::steady_clock::time_point last_fft_time {}; // default = epoch (triggers first compute)
    // Spatial FFT cache
    std::vector<float> sfft_flat;
    int                sfft_half_s = 0;
    double             sfft_vmin = 0.0, sfft_vmax = 1.0;
    double             sfft_k_max = 1.0;
    // Temporal FFT cache
    std::vector<float> tfft_flat;
    int                tfft_half_t = 0;
    int                tfft_n_cols = 0;
    double             tfft_vmin = 0.0, tfft_vmax = 1.0;
    double             tfft_f_max = 1.0;
    // Remember which data window the caches were built from (to detect stale caches)
    int fft_cache_frame_offset = -1;
    int fft_cache_n_frames     = -1;
};

// All tracked cuts plus their per-frame sampling. Cuts are created from the
// matrix panels (line-cut mode) and rendered by the Kymograph window.
class TrackedCutSeries {
   public:
    std::vector<TrackedCut> cuts;
    int                     max_hist = TrackedCut::kMaxHist; // FIFO depth, user-settable

    // Extract one spatial slice per enabled cut from the synced host matrices
    // (locks the display mutex when a solver thread is attached).
    void sample( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
