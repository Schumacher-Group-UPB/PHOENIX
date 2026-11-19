#pragma once

/**
 * @file tracked_points.hpp
 * @brief Tracked-point model: per-pixel time series and their peak tracks.
 */

#ifdef SFML_RENDER

#include <cstdint>
#include <deque>
#include <string>
#include <vector>
#include "imgui.h"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

constexpr const char* kTimeEvolutionWindowId    = "Time Evolution##tev"; ///< ImGui window ids of the Time Evolution window and its FFT popout. @note Must match the dispatch-table registrations and beginWindow() calls exactly — never rename.
constexpr const char* kTimeEvolutionFftWindowId = "Time Evolution FFT##tevfft"; ///< ImGui window id of the Time Evolution FFT popout.

/**
 * @brief Time-series of a single pixel across matrices.
 */
struct TrackedPoint {
    int         matrix_idx = 0;             ///< index into the matrix registry
    int         engine_idx = -1;            ///< index into the session's measurement store
    int         col = 0, row = 0;           ///< pixel coords in original matrix (ci, ri)
    float       x_phys = 0.f, y_phys = 0.f; ///< physical coordinates at time of creation
    std::string label;                      ///< e.g. "Psi+ @ (100, 50) t₀=5.2 ps"
    bool        enabled    = true;          ///< whether the point is sampled and plotted
    bool        is_complex = false;         ///< whether the source matrix is complex

    std::deque<float> times;                ///< simulation times of the samples
    std::deque<float> values_abs, values_re, values_im, values_arg; ///< |z|, Re, Im, arg series
    std::uint64_t     engine_version = 0;   ///< store append version last mirrored (copy gating)

    unsigned ts_mask  = CompRe; ///< Which components to show in the time-evolution plot / FFT popout, as CompBits masks. CompZ is only meaningful for complex matrices.
    unsigned fft_mask = CompRe; ///< Components shown in the FFT popout, as CompBits masks.

    /**
     * @brief Whether |z| is shown in the time-evolution plot.
     * @return [bool] True when the component is selected in the mask.
     */
    bool showAbs()  const { return ( ts_mask  & CompAbs  ) != 0; }
    /**
     * @brief Whether |z|² is shown in the time-evolution plot.
     * @return [bool] True when the component is selected in the mask.
     */
    bool showAbs2() const { return ( ts_mask  & CompAbs2 ) != 0; }
    /**
     * @brief Whether Re is shown in the time-evolution plot.
     * @return [bool] True when the component is selected in the mask.
     */
    bool showRe()   const { return ( ts_mask  & CompRe   ) != 0; }
    /**
     * @brief Whether Im is shown in the time-evolution plot.
     * @return [bool] True when the component is selected in the mask.
     */
    bool showIm()   const { return ( ts_mask  & CompIm   ) != 0; }
    /**
     * @brief Whether arg is shown in the time-evolution plot.
     * @return [bool] True when the component is selected in the mask.
     */
    bool showArg()  const { return ( ts_mask  & CompArg  ) != 0; }
    /**
     * @brief Whether |z| is shown in the FFT popout.
     * @return [bool] True when the component is selected in the mask.
     */
    bool fftShowAbs()  const { return ( fft_mask & CompAbs  ) != 0; }
    /**
     * @brief Whether |z|² is shown in the FFT popout.
     * @return [bool] True when the component is selected in the mask.
     */
    bool fftShowAbs2() const { return ( fft_mask & CompAbs2 ) != 0; }
    /**
     * @brief Whether the complex (CompZ) component is shown in the FFT popout.
     * @return [bool] True when the component is selected in the mask.
     */
    bool fftShowZ()    const { return ( fft_mask & CompZ    ) != 0; }
    /**
     * @brief Whether Re is shown in the FFT popout.
     * @return [bool] True when the component is selected in the mask.
     */
    bool fftShowRe()   const { return ( fft_mask & CompRe   ) != 0; }
    /**
     * @brief Whether Im is shown in the FFT popout.
     * @return [bool] True when the component is selected in the mask.
     */
    bool fftShowIm()   const { return ( fft_mask & CompIm   ) != 0; }
    /**
     * @brief Whether arg is shown in the FFT popout.
     * @return [bool] True when the component is selected in the mask.
     */
    bool fftShowArg()  const { return ( fft_mask & CompArg  ) != 0; }

    bool expanded     = false; ///< Point-card state: collapsed/expanded, focus flash frames.
    int  flash_frames = 0;     ///< frames left of the focus flash highlight

    ImVec4 color = { 1.f, 1.f, 1.f, 1.f }; ///< per-point display color; auto-assigned, user-editable

    /**
     * @brief One frequency-continuity peak track of this point.
     * @note Each activated peak is followed across recompute frames by nearest-frequency
     * match within a tolerance window (Analysis::matchPeakTracks).
     */
    struct PeakTrack {
        int      id      = 0;        ///< stable 1-based id within the point
        bool     alive   = true;     ///< user-activated and still shown
        bool     dropped = false;    ///< continuity lost (gap >= max_gap)
        std::string label;           ///< "P1", "P2", ...
        ImVec4   color = { 1.f, 1.f, 1.f, 1.f }; ///< auto-assigned, distinguishes tracks
        float    last_freq = -1.f;   ///< continuity anchor (1/ps)
        int      gap       = 0;      ///< consecutive unmatched frames
        std::deque<float> t, freq, amp, fwhm, q, rel_power; ///< per-frame track series
    };
    std::vector<PeakTrack> peak_tracks; ///< active tracks of this point
    int  next_peak_id = 1;              ///< next id to assign
    static constexpr int kMaxTracks = 8; ///< per-point cap on simultaneous tracks

    std::deque<float> scat_t, scat_freq, scat_amp, scat_fwhm, scat_q, scat_rel_power; ///< Loose (unmapped) peak tracking: every detected peak of this point is dumped here on each FFT recompute, so the "Scatter" track mode can show the whole energy landscape without associating peaks.
};

/**
 * @brief All tracked points plus their per-frame sampling.
 *
 * Points are created from the matrix panels (right-click) and rendered by the
 * Time Evolution window.
 */
class TrackedPointSeries {
   public:
    std::vector<TrackedPoint> points;          ///< all tracked points
    int                       max_hist = 1024; ///< FIFO depth, user-settable

    int focus_point_request = -1; ///< Set by the matrix view's crosshair context menu ("Jump To"); consumed by the Time Evolution point list, which scrolls that point into view and then resets the field to -1.

    /**
     * @brief Append with an auto-assigned HSV-cycled color.
     *
     * When @p ctx is non-null the point is also registered with the session's shared
     * measurement store. @p engine_idx is passed by the CLI-seeding path, which binds to
     * the store entities built from the same specs, in order.
     * A GUI-created point registers a fresh store entity, while a CLI-seeded point
     * binds to the entity the session already built from the same spec in the same
     * order. Creating the entity mutates the store vector the worker samples, so
     * the solver is parked and the display lock held for the duration.
     * @param[in] tp [TrackedPoint] Point to append; any colour it carries is overwritten.
     * @param[in,out] ctx [GuiContext*] Context owning the analysis engine; null leaves the point unbound.
     * @param[in] engine_idx [int] Existing store entity to bind to, or -1 to create one.
     */
    void add( TrackedPoint tp, GuiContext* ctx = nullptr, int engine_idx = -1 );

    /**
     * @brief Pull every enabled point's series from the shared measurement store, falling
     * back to the synced display mirror. Locks the display mutex.
     * The store is the preferred source; the synced display mirror is read only
     * when the point has no store entity. Taking the display lock is best-effort —
     * when the solver is publishing, the frame is skipped rather than blocked. The
     * store copy is gated on its append version so an unchanged history is not
     * recopied every frame.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the analysis engine and display lock.
     */
    void sample( GuiContext& ctx );

    /**
     * @brief Set the FIFO cap and propagate it to every store entity, so the backend
     * actually keeps that many samples. Locks the display mutex.
     * Trimming here only shrinks the series already mirrored in the window, so the
     * cap is also pushed to the store — which keeps its own retention — under the
     * display lock, to avoid mutating it while it is being sampled.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the analysis engine and display lock.
     * @param[in] new_max [int] Requested depth; clamped to at least 10 samples.
     */
    void setMaxHist( GuiContext& ctx, int new_max );
};

}

#endif
