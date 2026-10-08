#pragma once

/**
 * @file tracked_points_window.hpp
 * @brief "Time Evolution" window and its FFT popout.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <complex>
#include <map>
#include <string>
#include <vector>
#include "imgui.h"
#include "analysis/spectrum.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/plot_controls.hpp" // AxisFollow / FftCadence / CompBits

namespace PHOENIX::Gui {

struct GuiContext;
struct TrackedPoint;

/**
 * @brief "Time Evolution" window: time series of all tracked points, plus the
 *        FFT popout ("Time Evolution FFT##tevfft") that owns the spectral
 *        analysis.
 */
class TrackedPointsWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief True while the time-series plot is hovered; the matrix panels read this
     *        to highlight their tracked-point markers.
     */
    bool ts_hovered = false;

    /**
     * @brief FFT popout open flag. Doubles as the dispatch-table registration flag
     *        (window_dispatch.cpp): while true, "Time Evolution FFT##tevfft" is
     *        listed; closing that window clears it, which de-registers it next frame.
     */
    bool show_fft_ = false;

    /** @brief Render the window body. */
    void render( GuiContext& ctx );

    /**
     * @brief Render the FFT popout. Registered as a dispatch-table entry only while
     *        show_fft_ is true; closing the window clears show_fft_, which
     *        de-registers it next frame — same lifecycle as the Kymo FFT popouts.
     *        Implemented in tracked_points_fft_window.cpp.
     */
    void renderFftWindow( GuiContext& ctx );

    /**
     * @brief The FFT popout's tabs (label + body). Single source for rendering
     *        and for the screenshot candidate list.
     */
    std::vector<TabPage> fftTabs( GuiContext& ctx );

    /**
     * @brief Display-window depth (samples shown / FFT'd). Distinct from the
     *        retained-buffer cap on TrackedPointSeries.
     */
    int  windowDepth() const { return hist_window_; }
    /** @brief Set the display-window depth (clamped to a minimum of 10). */
    void setWindowDepth( int w ) { hist_window_ = std::max( 10, w ); }

   private:
    /**
     * @brief Shared window-function settings: edited in the FFT popout's "Window" tab,
     *        applied to the popout spectra (apply_smoothing_) AND to the main-window
     *        time-series preview (smooth_preview_). The coupling is deliberate: the
     *        preview flag belongs to the main plot, the FFT flag to the popout.
     */
    bool  apply_smoothing_ = false; ///< apply the custom window to FFT spectra
    bool  smooth_preview_  = false; ///< also multiply the time-series plots
    int   window_fn_type_  = 3;     ///< 0=Gaussian 1=Hann 2=Blackman 3=Flat
    float window_fn_sigma_ = 0.4f;  ///< Gaussian sigma (fraction of half-window)
    int   window_fn_power_ = 1;     ///< super-Gaussian exponent N in exp(-(x²)^N)

    int  hist_window_    = 1024;    ///< how many samples to show and FFT
    bool overlay_mode_   = true;    ///< true = all in one graph, false = individual
    AxisFollow autoscale_ts_;       ///< autoscale state of the time-series plot

    float list_h_           = 0.f; ///< point-list pane height; 0 = auto-fit to content
    float list_h_effective_ = 0.f; ///< height used last frame (seeds the first drag)

    /** @brief State of the FFT popout (persists while the popout is open). */
    struct FftUI {
        int    db_mode         = 0;     ///< 0 Linear, 1 Log, 2 dB
        bool   show_band       = false; ///< show the draggable frequency band
        double band_lo         = 0.0, band_hi = 1.0; ///< frequency band (drag lines)
        double cursor_f        = 0.0;                ///< frequency cursor (drag line)
        bool   show_peaks      = true;               ///< annotate peaks on the spectrum
        float  peak_threshold  = 0.05f;              ///< peak-detection threshold
        int    max_peaks       = 8;                  ///< peak-annotation cap

        bool   show_peak_track     = false; ///< show the peak-track sub-plot
        bool   show_peak_track_fft = false; ///< show the peak-track-FFT sub-plot
        bool   show_amplitude      = false; ///< amp on the Y2 axis of the track

        float  track_tolerance = 0.f;  ///< association window (1/ps); lazy-seeded to ~2.5·df
        float  onset_frac      = 0.5f; ///< onset threshold as a fraction of track max
        int    max_gap         = 6;    ///< frames a track survives unmatched before dropping
        bool   overlay_chirp   = false; ///< dashed df/dt fit over each track
        bool   overlay_growth  = false; ///< exp(γ·t) envelope over each track
        bool   show_fwhm       = false; ///< extra row: FWHM(narrowing) vs t
        bool   show_relpow     = false; ///< extra row: relative-power share vs t
        bool   show_spacing    = false; ///< extra row: |f_a - f_b| between two tracks
        bool   auto_track_new  = false; ///< auto-activate any new peak (up to kMaxTracks)
        int    peak_track_mode = 0;     ///< 0 = Mapped (frequency-continuity), 1 = Scatter (loose)
        int    space_point = -1;        ///< point index for the spacing row (tracks live per point)
        int    space_a = -1, space_b = -1; ///< track ids for the spacing row

        AxisFollow fft_follow;      ///< spectrum sub-plot
        AxisFollow peak_follow;     ///< peak-track sub-plot
        AxisFollow peakfft_follow;  ///< peak-track-FFT sub-plot
        AxisFollow fwhm_follow;     ///< FWHM-narrowing sub-plot
        AxisFollow relpow_follow;   ///< relative-power sub-plot
        AxisFollow spacing_follow;  ///< mode-spacing sub-plot

        /** @brief Same FftCadence protocol as the Kymograph. */
        FftCadence cadence;
        bool       cadence_seeded = false; ///< whether cadence was seeded from the live data
        FftTimePoint last_time {};         ///< time of the last recompute

        /**
         * @brief Height of the sub-plot stack in px; the user drags the splitter line
         *        between the graphs and the Peaks/Cursor/Window tabs to change it.
         */
        float subplot_h = 280.f;

        /** @brief Cached spectra per point, rebuilt on cadence/data change. */
        struct Cache {
            /**
             * @brief Primary spectrum: the highest-priority enabled component. Raw
             *        complex bins drive the phase/band-power readouts; the plotted
             *        magnitude is abs(bin)/n (linear), transformed per frame by the
             *        Linear/Log/dB selector.
             */
            std::vector<float>               freq; ///< bin frequencies
            std::vector<std::complex<float>> bins; ///< raw complex bins
            /**
             * @brief Every enabled component as (CompBits bit, (freq, mag)) for
             *        plotting — magnitudes are linear; display transform is per frame.
             */
            std::vector<std::pair<unsigned, std::pair<std::vector<float>, std::vector<float>>>> comps;
            /**
             * @brief Per-track FFT of each activated peak's frequency drift (freq, mag),
             *        keyed by track id, computed at rebuild from that track's freq series.
             */
            std::map<int, std::vector<std::pair<float, float>>> track_pkfft;
            std::string point_name;                    ///< label of the point
            ImVec4      col;                           ///< point color
            bool        is_complex = false;            ///< whether the source matrix is complex
            int         win_offset = -1, win_n = -1;   ///< window the cache was built from
            unsigned    mask_seen  = 0;                ///< point's fft_mask at build time
        };
        std::map<int, Cache> cache; ///< per-point cached spectra
        int  n_points_seen = -1;    ///< forces a rebuild when the point list changes
    };
    FftUI fft_ui_; ///< FFT popout UI state

    /**
     * @brief FFT popout collapsed-toolbar group flags (one per bubble; several may
     *        be open). The Peaks and Window tabs each have a single widget, so those
     *        two default to expanded.
     */
    bool fft_card_spectrum_ = false, fft_card_peaks_ = true,
         fft_card_export_ = false, fft_card_window_ = true,
         fft_card_plot_ = false, fft_card_buffer_ = false;

    /**
     * @brief Point rename modal state.
     *
     * Members, not function-locals, so they are per-window and never go stale
     * across delete/erase.
     */
    int  rename_idx_ = -1;          ///< index of the point being renamed
    char rename_buf_[256] = {};     ///< rename edit buffer

    /** @brief Render the list of tracked points and their cards. */
    void renderPointList( GuiContext& ctx );
    /** @brief Export the visible time series to CSV at @p path. */
    bool exportCsv( GuiContext& ctx, const std::string& path );
    /** @brief Render the window-function panel (FFT popout's "Window" tab). */
    void renderWindowFnPanel();
    /** @brief Render the FFT popout's Peaks tab. */
    void renderPeaksTab( GuiContext& ctx );
    /** @brief Render the FFT popout's Analysis tab. */
    void renderAnalysisTab( GuiContext& ctx );
    /** @brief Render the FFT popout's Cursor tab. */
    void renderCursorTab( GuiContext& ctx );

    /** @brief Message from the last Export CSV, faded by exportStatusLine() after ~5 s. */
    std::string last_export_;
    float       last_export_age_ = 0.f; ///< seconds since the last export message

    /** @brief Collapsed-toolbar group flags (one per bubble; several may be open). */
    bool card_view_ = false, card_points_ = false, card_export_ = false,
         card_buffer_ = false;

    /**
     * @brief Trim every point's history + peak track to @p cap under the display
     *        lock (buffer shrink).
     *
     * Shared by the main window and the FFT popout's window row.
     */
    void trimHistoryLocked( GuiContext& ctx, int cap );

    /** @brief Analyse the cached primary spectrum of point @p idx (empty if none). */
    std::vector<PHOENIX::Analysis::SpectralPeak> pointPeaks( int idx ) const;

    /**
     * @brief Activate a PeakTrack for @p peak on point @p tp.
     *
     * Shared by the Peaks-tab toggle and the auto-track-new-peaks path. Returns
     * false when the point has no sample time yet or the per-point track cap is
     * reached.
     */
    bool addPeakTrack( TrackedPoint& tp, const PHOENIX::Analysis::SpectralPeak& peak );

    /** @brief Which graph row a per-graph "Export CSV" button targets. */
    enum class PeakGraph {
        Spectrum,  ///< the spectrum plot.
        PeakTrack, ///< the peak-track plot.
        Scatter,   ///< the scatter plot.
        PeakFft,   ///< the peak-track-FFT plot.
        Fwhm,      ///< the FWHM-narrowing row.
        RelPow,    ///< the relative-power row.
        Spacing,   ///< the mode-spacing row.
    };

    /** @brief Write the current contents of one graph row to CSV. */
    void exportPeakGraph( GuiContext& ctx, PeakGraph graph );

    /** @brief Recompute every enabled point's spectra + peak track (FFT popout). */
    void rebuildFftSpectra( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
