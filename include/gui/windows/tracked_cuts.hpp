#pragma once

/**
 * @file tracked_cuts.hpp
 * @brief Tracked-cut model: kymograph accumulation and per-cut FFT caches.
 */

#ifdef SFML_RENDER

#include <chrono>
#include <complex>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "gui/widgets/plot_controls.hpp" // AxisFollow / FftCadence

namespace PHOENIX::Gui {

struct GuiContext;

/** @brief Kymograph (space-time) accumulation of a line cut. */
struct TrackedCut {
    int         matrix_idx  = 0; ///< index into the matrix registry
    int         engine_idx  = -1; ///< index into the session's measurement store
    int         slice_axis  = 0; ///< 0 = fixed col (vary Y), 1 = fixed row (vary X)
    int         slice_index = 0; ///< column or row index in original matrix
    int         slice_len   = 0; ///< spatial width of the cut (N_r or N_c)
    std::string label;           ///< user-facing label
    bool        enabled    = true; ///< whether the cut is sampled and plotted
    bool        is_complex = false; ///< whether the source matrix is complex

    std::deque<float>              times;      ///< simulation times of the frames
    std::deque<std::vector<float>> frames_abs; ///< |z| per frame
    std::deque<std::vector<float>> frames_re;  ///< Re per frame
    std::deque<std::vector<float>> frames_im;  ///< Im per frame
    std::deque<std::vector<float>> frames_arg; ///< arg per frame
    std::uint64_t                  engine_version = 0; ///< store append version last mirrored (copy gating)

    /** @brief Ordering differs from Gui::DisplayMode (Abs first); do not merge them. */
    enum class DisplayComp {
        Abs = 0, ///< |z|
        Abs2,    ///< |z|²
        Re,      ///< Re(z)
        Im,      ///< Im(z)
        Arg,     ///< arg(z)
    } display_comp = DisplayComp::Abs;

    bool   use_manual_range = false;          ///< whether the manual range is used
    double manual_min = 0.0, manual_max = 1.0; ///< manual color range
    int    colormap_idx = -1;                 ///< -1 = auto

    /**
     * @brief The FFT toggles double as the open flags of the k-FFT / f-FFT windows:
     *        checking one registers a dispatch-table window (dockable, poppable),
     *        closing that window (X) clears the toggle again.
     */
    bool show_spatial_fft  = false; ///< open flag of the k-FFT window
    bool show_temporal_fft = false; ///< open flag of the f-FFT window

    /** @brief What a spectrum heatmap displays for each FFT bin. */
    enum class FftComponent {
        Abs = 0, ///< |z|
        Abs2,    ///< |z|²
        Re,      ///< Re(z)
        Im,      ///< Im(z)
    };
    /** @brief Per-heatmap display filters for the two FFT windows. */
    FftComponent sfft_comp = FftComponent::Abs; ///< k-FFT displayed component
    FftComponent tfft_comp = FftComponent::Abs; ///< f-FFT displayed component
    bool sfft_log = false;                      ///< k-FFT log scale
    bool tfft_log = false;                      ///< f-FFT log scale

    /**
     * @brief Per-heatmap view state (each kymograph heatmap zooms independently).
     *        x = horizontal axis, y = vertical axis. Follow is cleared per-axis by
     *        breakFollowOnInteraction when the user zooms/pans that axis; the shared
     *        Kymograph uses Auto Y (time, scrolling) + Auto X (position, constant).
     */
    AxisFollow main_follow; ///< main heatmap axes follow the newest data
    AxisFollow sfft_follow; ///< k-FFT axes follow the newest data
    AxisFollow tfft_follow; ///< f-FFT axes follow the newest data
    bool main_minimap = true; ///< corner minimap on the main heatmap
    bool sfft_minimap = true; ///< corner minimap on the k-FFT heatmap
    bool tfft_minimap = true; ///< corner minimap on the f-FFT heatmap
    /** @brief Main-heatmap overlays */
    bool main_track = true;   ///< position of the maximum |value| per frame, as a line
    bool main_now   = true;   ///< horizontal cursor at the current simulation time

    /**
     * @brief Per-transform recompute cadence (each FFT popout owns its own).
     *        Seeded from the Kymograph's "Default FFT rate" on first sight
     *        (cadence_seeded); the FftCadence default (0.5 s) is the fallback for
     *        cuts created outside the Kymograph.
     */
    FftCadence sfft_cadence; ///< k-FFT: spatial transform of each frame
    FftCadence tfft_cadence; ///< f-FFT: temporal transform of each column
    bool cadence_seeded = false; ///< whether the cadences were seeded from the Kymograph rate

    /**
     * @brief FFT caches (each rebuilt at most once per fft interval).
     *        The cached data is the COMPLEX spectrum; the displayed component (abs /
     *        abs² / re / im) and log scale are applied per frame, so switching a
     *        filter never needs a re-FFT.
     */
    std::chrono::steady_clock::time_point sfft_last_time {}; ///< epoch → first compute
    std::chrono::steady_clock::time_point tfft_last_time {}; ///< epoch → first compute
    /** @brief Spatial FFT cache: n_frames × sfft_half_s complex bins. */
    std::vector<std::complex<float>> sfft_cmplx;
    int  sfft_half_s = 0;                                ///< half the spatial FFT length
    int  sfft_cache_offset = -1, sfft_cache_n = -1;      ///< window the cache was built from
    double sfft_k_max = 1.0;                             ///< maximum k of the spatial FFT
    /** @brief Temporal FFT cache: tfft_half_t × tfft_n_cols complex bins. */
    std::vector<std::complex<float>> tfft_cmplx;
    int  tfft_half_t = 0;                                ///< half the temporal FFT length
    int  tfft_n_cols = 0;                                ///< number of transformed columns
    int  tfft_cache_offset = -1, tfft_cache_n = -1;      ///< window the cache was built from
    double tfft_f_max = 1.0;                             ///< maximum f of the temporal FFT
};

/**
 * @brief All tracked cuts plus their per-frame sampling.
 *
 * Cuts are created from the matrix panels (line-cut mode) and rendered by the
 * Kymograph window.
 */
class TrackedCutSeries {
   public:
    std::vector<TrackedCut> cuts;              ///< all tracked cuts
    int                     max_hist = 1024;   ///< FIFO depth, user-settable (no hard ceiling)

    /**
     * @brief Append a cut. When @p ctx is non-null it is also registered with the
     *        session's shared measurement store (sampled on the `cuts` channel);
     *        @p engine_idx is passed by the CLI-seeding path.
     */
    void add( TrackedCut tc, GuiContext* ctx = nullptr, int engine_idx = -1 );

    /**
     * @brief Pull every enabled cut's frames from the shared measurement store
     *        (falls back to the synced display mirror). Locks the display mutex.
     */
    void sample( GuiContext& ctx );

    /**
     * @brief Set the FIFO cap and propagate it to every store entity. Locks the
     *        display mutex.
     */
    void setMaxHist( GuiContext& ctx, int new_max );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
