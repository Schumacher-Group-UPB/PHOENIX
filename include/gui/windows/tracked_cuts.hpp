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

#include "analysis/analysis_specs.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Kymograph (space-time) accumulation of a line cut.
 */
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

    /**
     * @brief Ordering differs from Gui::DisplayMode (Abs first); do not merge them.
     */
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

    bool show_spatial_fft  = false; ///< The FFT toggles double as the open flags of the k-FFT / f-FFT windows: checking one registers a dispatch-table window (dockable, poppable), and closing that window (X) clears the toggle again. Never rename these ids.
    bool show_temporal_fft = false; ///< open flag of the f-FFT window

    /**
     * @brief What a spectrum heatmap displays for each FFT bin.
     */
    enum class FftComponent {
        Abs = 0, ///< |z|
        Abs2,    ///< |z|²
        Re,      ///< Re(z)
        Im,      ///< Im(z)
    };
    FftComponent sfft_comp = FftComponent::Abs; ///< Per-heatmap display filters for the two FFT windows.
    FftComponent tfft_comp = FftComponent::Abs; ///< f-FFT displayed component
    bool sfft_log = false;                      ///< k-FFT log scale
    bool tfft_log = false;                      ///< f-FFT log scale

    AxisFollow main_follow; ///< Per-heatmap view state; each kymograph heatmap zooms independently. @note Follow is cleared per-axis by breakFollowOnInteraction when the user zooms/pans that axis.
    AxisFollow sfft_follow; ///< k-FFT axes follow the newest data
    AxisFollow tfft_follow; ///< f-FFT axes follow the newest data
    bool main_minimap = true; ///< corner minimap on the main heatmap
    bool sfft_minimap = true; ///< corner minimap on the k-FFT heatmap
    bool tfft_minimap = true; ///< corner minimap on the f-FFT heatmap
    bool main_track = true;   ///< position of the maximum |value| per frame, as a line
    bool main_now   = true;   ///< horizontal cursor at the current simulation time

    FftCadence sfft_cadence; ///< Per-transform recompute cadence (each FFT popout owns its own). @note Seeded from the Kymograph's "Default FFT rate" on first sight; the FftCadence default (0.5 s) is the fallback for cuts created outside the Kymograph.
    FftCadence tfft_cadence; ///< f-FFT: temporal transform of each column
    bool cadence_seeded = false; ///< whether the cadences were seeded from the Kymograph rate

    std::chrono::steady_clock::time_point sfft_last_time {}; ///< FFT caches, each rebuilt at most once per fft interval. @note The cached data is the COMPLEX spectrum; the displayed component and log scale are applied per frame, so switching a filter never needs a re-FFT.
    std::chrono::steady_clock::time_point tfft_last_time {}; ///< epoch → first compute
    std::vector<std::complex<float>> sfft_cmplx; ///< Spatial FFT cache: n_frames × sfft_half_s complex bins.
    int  sfft_half_s = 0;                                ///< half the spatial FFT length
    int  sfft_cache_offset = -1, sfft_cache_n = -1;      ///< window the cache was built from
    double sfft_k_max = 1.0;                             ///< maximum k of the spatial FFT
    std::vector<std::complex<float>> tfft_cmplx; ///< Temporal FFT cache: tfft_half_t × tfft_n_cols complex bins.
    int  tfft_half_t = 0;                                ///< half the temporal FFT length
    int  tfft_n_cols = 0;                                ///< number of transformed columns
    int  tfft_cache_offset = -1, tfft_cache_n = -1;      ///< window the cache was built from
    double tfft_f_max = 1.0;                             ///< maximum f of the temporal FFT
    std::uint64_t sfft_serial = 0;                       ///< bumped whenever sfft_cmplx is recomputed
    std::uint64_t tfft_serial = 0;                       ///< bumped whenever tfft_cmplx is recomputed

    /**
     * @brief A heatmap's display buffer, colour range and track, rebuilt only when the inputs named by `key` change.
     * The buffer is sanitised once at rebuild, so the per-frame draw only hands it to ImPlot.
     */
    struct HeatmapCache {
        std::string        key;            ///< inputs the buffer was built from; empty until the first build
        std::vector<float> data;           ///< row-major display values, all finite
        double             vmin = 0.0, vmax = 1.0; ///< colour range
        std::vector<float> track_x, track_y; ///< argmax track over the main heatmap
    };
    HeatmapCache main_cache; ///< main kymograph heatmap
    HeatmapCache sfft_cache; ///< k-FFT heatmap
    HeatmapCache tfft_cache; ///< f-FFT heatmap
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
    PHOENIX::Analysis::CutTrackSpec new_spec;  ///< Keywords of the next tracked cut (`comp`, `track`, `out`); the matrix, axis, index, tag and buffer depth are filled in per cut.

    /**
     * @brief Append a cut. When @p ctx is non-null it is also registered with the
     * session's shared measurement store (sampled on the `cuts` channel).
     * Registration needs the declared matrix name, so an out-of-range @p tc.matrix_idx
     * registers the cut with an empty matrix key rather than aborting the append.
     * @param[in] tc [TrackedCut] Cut to append.
     * @param[in,out] ctx [GuiContext*] GUI context supplying the analysis engine and registries; nullptr skips store registration.
     * @param[in] engine_idx [int] Existing store index; a negative value makes the call create one.
     */
    void add( TrackedCut tc, GuiContext* ctx = nullptr, int engine_idx = -1 );

    /**
     * @brief Pull every enabled cut's frames from the analysis engine. Locks the display mutex.
     * A cut is copied only when `cutVersion` moved, and only the frames newer than the
     * last mirrored one are appended; the mirror is rebuilt when its tail left the engine series.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the analysis engine and display lock.
     */
    void sample( GuiContext& ctx );

    /**
     * @brief Set the FIFO cap and propagate it to every store entity. Locks the display
     * mutex.
     * The `max( 10, ... )` floor keeps a typed 0 from discarding every frame a cut
     * holds, since trimFront() drops everything above the cap.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the analysis engine and display lock.
     * @param[in] new_max [int] New FIFO cap in samples.
     */
    void setMaxHist( GuiContext& ctx, int new_max );
};

}

#endif
