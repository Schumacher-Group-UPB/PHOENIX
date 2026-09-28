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
#include "gui/widgets/plot_controls.hpp" // CompBits / CompAbs / ...

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief ImGui window ids of the Time Evolution window and its FFT popout. Must match
 *        the dispatch-table registrations and beginWindow() calls exactly — never
 *        rename.
 */
constexpr const char* kTimeEvolutionWindowId    = "Time Evolution##tev";
constexpr const char* kTimeEvolutionFftWindowId = "Time Evolution FFT##tevfft";

/** @brief Time-series of a single pixel across matrices. */
struct TrackedPoint {
    int         matrix_idx = 0;             ///< index into the matrix registry
    int         engine_idx = -1;            ///< index into the session's measurement store
    int         col = 0, row = 0;           ///< pixel coords in original matrix (ci, ri)
    float       x_phys = 0.f, y_phys = 0.f; ///< physical coordinates at time of creation
    std::string label;                      ///< e.g. "Psi+ @ (100, 50)  t₀=5.2 ps"
    bool        enabled    = true;          ///< whether the point is sampled and plotted
    bool        is_complex = false;         ///< whether the source matrix is complex

    std::deque<float> times;                ///< simulation times of the samples
    std::deque<float> values_abs, values_re, values_im, values_arg; ///< |z|, Re, Im, arg series
    std::uint64_t     engine_version = 0;   ///< store append version last mirrored (copy gating)

    /**
     * @brief Which components to show in the time-evolution plot / FFT popout,
     *        as CompBits masks; the accessors below keep call sites readable.
     */
    unsigned ts_mask  = CompAbs;
    unsigned fft_mask = CompAbs; ///< CompZ is only meaningful for complex matrices

    /** @brief Whether |z| is shown in the time-evolution plot. */
    bool showAbs()  const { return ( ts_mask  & CompAbs  ) != 0; }
    /** @brief Whether |z|² is shown in the time-evolution plot. */
    bool showAbs2() const { return ( ts_mask  & CompAbs2 ) != 0; }
    /** @brief Whether Re is shown in the time-evolution plot. */
    bool showRe()   const { return ( ts_mask  & CompRe   ) != 0; }
    /** @brief Whether Im is shown in the time-evolution plot. */
    bool showIm()   const { return ( ts_mask  & CompIm   ) != 0; }
    /** @brief Whether arg is shown in the time-evolution plot. */
    bool showArg()  const { return ( ts_mask  & CompArg  ) != 0; }
    /** @brief Whether |z| is shown in the FFT popout. */
    bool fftShowAbs()  const { return ( fft_mask & CompAbs  ) != 0; }
    /** @brief Whether |z|² is shown in the FFT popout. */
    bool fftShowAbs2() const { return ( fft_mask & CompAbs2 ) != 0; }
    /** @brief Whether the complex (CompZ) component is shown in the FFT popout. */
    bool fftShowZ()    const { return ( fft_mask & CompZ    ) != 0; }
    /** @brief Whether Re is shown in the FFT popout. */
    bool fftShowRe()   const { return ( fft_mask & CompRe   ) != 0; }
    /** @brief Whether Im is shown in the FFT popout. */
    bool fftShowIm()   const { return ( fft_mask & CompIm   ) != 0; }
    /** @brief Whether arg is shown in the FFT popout. */
    bool fftShowArg()  const { return ( fft_mask & CompArg  ) != 0; }

    /** @brief Point-card state: collapsed/expanded, focus flash frames. */
    bool expanded     = false; ///< whether the point card is expanded
    int  flash_frames = 0;     ///< frames left of the focus flash highlight

    ImVec4 color = { 1.f, 1.f, 1.f, 1.f }; ///< per-point display color; auto-assigned, user-editable

    /**
     * @brief One frequency-continuity peak track of this point.
     *
     * Each activated peak is followed across recompute frames by frequency
     * continuity (nearest-frequency match within a tolerance window, see
     * Analysis::matchPeakTracks). A short-time Fourier readout: the spectrum is
     * already computed over the trailing window, so recording each activated
     * peak's attributes is nearly free.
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

    /**
     * @brief Loose (unmapped) peak tracking.
     *
     * Every detected peak of this point is dumped here on each FFT recompute, so
     * the "Scatter" track mode can show the whole energy landscape without
     * associating peaks, and the scatter graph can be exported on its own.
     */
    std::deque<float> scat_t, scat_freq, scat_amp, scat_fwhm, scat_q, scat_rel_power;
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

    /**
     * @brief Set by the matrix view's crosshair context menu ("Jump To"); consumed by
     *        the Time Evolution point list, which scrolls that point into view and
     *        then resets the field to -1.
     */
    int focus_point_request = -1;

    /**
     * @brief Append with an auto-assigned HSV-cycled color.
     *
     * When @p ctx is non-null the point is also registered with the session's
     * shared measurement store (so it is sampled at the `points` channel
     * cadence). @p engine_idx is passed by the CLI-seeding path, which binds to
     * the store entities built from the same specs, in order.
     */
    void add( TrackedPoint tp, GuiContext* ctx = nullptr, int engine_idx = -1 );

    /**
     * @brief Pull every enabled point's series from the shared measurement store
     *        (falls back to the synced display mirror when the store has no
     *        entity). Locks the display mutex.
     */
    void sample( GuiContext& ctx );

    /**
     * @brief Set the FIFO cap and propagate it to every store entity, so the
     *        backend actually keeps that many samples. Locks the display mutex.
     */
    void setMaxHist( GuiContext& ctx, int new_max );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
