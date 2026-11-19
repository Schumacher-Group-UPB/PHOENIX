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
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/tracked_points.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Time Evolution" window: time series of all tracked points, plus the FFT popout
 * ("Time Evolution FFT##tevfft") that owns the spectral analysis.
 */
class TrackedPointsWindow {
   public:
    bool open = false; ///< whether the window is open

    bool ts_hovered = false; ///< True while the time-series plot is hovered; matrix panels read this to highlight their tracked-point markers.

    bool show_fft_ = false; ///< FFT popout open flag, doubling as its dispatch-table registration flag: while true "Time Evolution FFT##tevfft" is listed, and closing that window clears it, de-registering it next frame.

    /**
     * @brief Draws the toolbar, the point cards and the time-series plots.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     */
    void render( GuiContext& ctx );

    /**
     * @brief Render the FFT popout, registered as a dispatch-table entry only while
     * show_fft_ is true.
     * The recompute gate follows the same FftCadence protocol as the Kymograph: a
     * changed window, component mask or point count forces an immediate rebuild.
     * The rows are shown by their toggles and the X axes are deliberately not
     * linked, because rows 1 and 3 are frequency axes of different scale while row 2
     * is time. Each primary line's own maximum drives its dB scale and its peak
     * annotations.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     */
    void renderFftWindow( GuiContext& ctx );

    /**
     * @brief The FFT popout's tabs (label + body). Single source for rendering and for
     * the screenshot candidate list.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     * @return [std::vector<TabPage>] Peaks, Cursor, Analysis and Window tab pages.
     */
    std::vector<TabPage> fftTabs( GuiContext& ctx );

    /**
     * @brief Display-window depth (samples shown / FFT'd), distinct from the
     * retained-buffer cap on TrackedPointSeries.
     * @return [int] Number of samples shown and transformed.
     */
    int  windowDepth() const { return hist_window_; }
    /**
     * @brief Set the display-window depth (clamped to a minimum of 10).
     * @param[in] w [int] Requested depth in samples.
     */
    void setWindowDepth( int w ) { hist_window_ = std::max( 10, w ); }

   private:
    bool  apply_smoothing_ = false; ///< Shared window-function settings: edited in the FFT popout's "Window" tab and applied to both the popout spectra (apply_smoothing_) and the main-window time-series preview (smooth_preview_).
    bool  smooth_preview_  = false; ///< also multiply the time-series plots
    int   window_fn_type_  = 3;     ///< 0=Gaussian 1=Hann 2=Blackman 3=Flat
    float window_fn_sigma_ = 0.4f;  ///< Gaussian sigma (fraction of half-window)
    int   window_fn_power_ = 1;     ///< super-Gaussian exponent N in exp(-(x²)^N)

    int  hist_window_    = 1024;    ///< how many samples to show and FFT
    bool overlay_mode_   = true;    ///< true = all in one graph, false = individual
    AxisFollow autoscale_ts_;       ///< autoscale state of the time-series plot

    float list_h_           = 0.f; ///< point-list pane height; 0 = auto-fit to content
    float list_h_effective_ = 0.f; ///< height used last frame (seeds the first drag)

    /**
     * @brief State of the FFT popout (persists while the popout is open).
     */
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

        FftCadence cadence; ///< Same FftCadence protocol as the Kymograph.
        bool       cadence_seeded = false; ///< whether cadence was seeded from the live data
        FftTimePoint last_time {};         ///< time of the last recompute

        float subplot_h = 280.f; ///< Height of the sub-plot stack in px, adjusted by the draggable splitter between the graphs and the Peaks/Cursor/Window tabs.

        /**
         * @brief Cached spectra per point, rebuilt on cadence/data change.
         */
        struct Cache {
            std::vector<float>               freq; ///< Primary spectrum: the highest-priority enabled component. Raw complex bins drive the phase/band-power readouts; the plotted magnitude is abs(bin)/n, transformed per frame by the Linear/Log/dB selector.
            std::vector<std::complex<float>> bins; ///< raw complex bins
            std::vector<std::pair<unsigned, std::pair<std::vector<float>, std::vector<float>>>> comps; ///< Every enabled component as (CompBits bit, (freq, mag)) for plotting; magnitudes are linear and the display transform is per frame.
            std::map<int, std::vector<std::pair<float, float>>> track_pkfft; ///< Per-track FFT of each activated peak's frequency drift (freq, mag), keyed by track id, computed at rebuild from that track's freq series.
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

    bool fft_card_spectrum_ = false, fft_card_peaks_ = true,
         fft_card_export_ = false, fft_card_window_ = true,
         fft_card_plot_ = false, fft_card_buffer_ = false; ///< FFT popout collapsed-toolbar group flags (several may be open). The Peaks and Window tabs each have a single widget, so those two default to expanded.

    int  rename_idx_ = -1;          ///< index of the point being renamed @note Members, not function-locals, so they are per-window and never go stale across delete/erase.
    char rename_buf_[256] = {};     ///< rename edit buffer

    /**
     * @brief Render the list of tracked points and their cards.
     * The label is truncated by popping bytes and then backed up to a character
     * boundary, so a multi-byte glyph is never split. The compact component picker
     * is only drawn while the card is collapsed; expanded cards show the full
     * Series row, which covers the same selection.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     */
    void renderPointList( GuiContext& ctx );
    /**
     * @brief Export the visible time series to CSV at @p path.
     * The row count follows the shortest enabled series, so no row mixes samples
     * from different times.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points.
     * @param[in] path [const std::string&] Destination file.
     * @return [bool] false when the file cannot be written.
     */
    bool exportCsv( GuiContext& ctx, const std::string& path );
    /**
     * @brief Draws the window-function controls and a preview of the chosen shape.
     */
    void renderWindowFnPanel();
    /**
     * @brief Draws the peak detection controls and the per-peak tracking table.
     * Resetting the peak analysis also clears the spectrum cache and invalidates the
     * seen-point count, which forces a recompute on the next cadence.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     */
    void renderPeaksTab( GuiContext& ctx );
    /**
     * @brief Draws the fit/animation toggles, the spacing pair selectors and the summary table.
     * The spacing pair is re-validated every frame, because a combo can still hold
     * the id of a track that has since been dropped.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     */
    void renderAnalysisTab( GuiContext& ctx );
    /**
     * @brief Draws the cursor readout table and its CSV export buttons.
     * Magnitude, phase, band power and total power all come from the cached complex
     * bins, so dragging the cursor never recomputes an FFT.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     */
    void renderCursorTab( GuiContext& ctx );

    std::string last_export_; ///< Message from the last Export CSV, faded by exportStatusLine() after ~5 s.
    float       last_export_age_ = 0.f; ///< seconds since the last export message

    bool card_view_ = false, card_points_ = false, card_export_ = false,
         card_buffer_ = false; ///< Collapsed-toolbar group flags (one per bubble; several may be open).

    /**
     * @brief Trim every point's history + peak track to @p cap under the display lock.
     * sample() also caps on push, but a paused solver would keep the oversized
     * deques until its next push, so a capacity reduction trims immediately under
     * the display lock.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     * @param[in] cap [int] Maximum samples kept per series.
     * @note Shared by the main window and the FFT popout's window row.
     */
    void trimHistoryLocked( GuiContext& ctx, int cap );

    /**
     * @brief Analyse the cached primary spectrum of point @p idx (empty if none).
     * Peaks are always analysed on the linear magnitudes, whatever display mode is
     * active.
     * @param[in] idx [int] Tracked-point index.
     * @return [std::vector<PHOENIX::Analysis::SpectralPeak>] The detected peaks, strongest first.
     */
    std::vector<PHOENIX::Analysis::SpectralPeak> pointPeaks( int idx ) const;

    /**
     * @brief Activate a PeakTrack for @p peak on point @p tp.
     * @param[in,out] tp [TrackedPoint&] Point that receives the track.
     * @param[in] peak [const PHOENIX::Analysis::SpectralPeak&] Peak whose frequency, amplitude, FWHM, Q and relative power seed the track's first sample at the point's latest time.
     * @return [bool] false when the point has no sample time yet or the per-point track cap is
     * reached. Shared by the Peaks-tab toggle and the auto-track-new-peaks path.
     */
    bool addPeakTrack( TrackedPoint& tp, const PHOENIX::Analysis::SpectralPeak& peak );

    /**
     * @brief Which graph row a per-graph "Export CSV" button targets.
     */
    enum class PeakGraph {
        Spectrum,  ///< the spectrum plot.
        PeakTrack, ///< the peak-track plot.
        Scatter,   ///< the scatter plot.
        PeakFft,   ///< the peak-track-FFT plot.
        Fwhm,      ///< the FWHM-narrowing row.
        RelPow,    ///< the relative-power row.
        Spacing,   ///< the mode-spacing row.
    };

    /**
     * @brief Write the current contents of one graph row to CSV.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points.
     * @param[in] graph [PeakGraph] Which graph's current contents to write.
     */
    void exportPeakGraph( GuiContext& ctx, PeakGraph graph );

    /**
     * @brief Recompute every enabled point's spectra + peak track (FFT popout).
     * The primary (highest-priority enabled) component keeps its complex bins for
     * the phase and band-power readouts; the others are magnitude-only. Tracks only
     * append when the series actually advanced, so a paused solver does not fill the
     * deques with duplicates, and continuation runs even when nothing is detected
     * this frame so an expired mode is eventually dropped rather than frozen. The
     * per-track FFT of the frequency drift is mean-subtracted, because the DC term
     * of a peak-frequency series would swamp everything else.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the FFT UI state.
     */
    void rebuildFftSpectra( GuiContext& ctx );

    /**
     * @brief Draws the FFT popout's toolbar bubbles: Spectrum, Plot, Buffer and Export.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the FFT UI state.
     */
    void renderFftToolbar( GuiContext& ctx );

    /**
     * @brief Whether the point list or any enabled point's FFT window or component mask differs from the cache.
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to compare against the cache.
     * @return [bool] true when the spectra must be rebuilt regardless of the cadence.
     */
    bool fftInputsChanged( const std::vector<TrackedPoint>& points ) const;

    /**
     * @brief Draws the stacked sub-plots enabled by the FFT UI toggles, in a fixed row order.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points.
     * @param[in] n_rows [int] Number of enabled rows.
     * @param[in] sub_h [float] Height of the sub-plot stack in px.
     */
    void renderFftSubplots( GuiContext& ctx, int n_rows, float sub_h );

    /**
     * @brief Spectrum row: every enabled component line, band, cursor and peak annotations.
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to draw.
     */
    void plotFftSpectrum( const std::vector<TrackedPoint>& points );

    /**
     * @brief Peak-track row: mapped tracks with optional amplitude, chirp and growth overlays, or the scatter view.
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to draw.
     */
    void plotFftPeakTrack( const std::vector<TrackedPoint>& points );

    /**
     * @brief Peak-track-FFT row: spectrum of each alive track's frequency drift.
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to draw.
     */
    void plotFftPeakFft( const std::vector<TrackedPoint>& points );

    /**
     * @brief One time-series row of a per-track deque (FWHM or relative power).
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to draw.
     * @param[in] pid [const char*] ImPlot id of the row.
     * @param[in] xlab [const char*] X axis label.
     * @param[in] ylab [const char*] Y axis label.
     * @param[in,out] follow [AxisFollow&] Autoscale state of the row.
     * @param[in] mem [std::deque<float> TrackedPoint::PeakTrack::*] Track series to plot against its time axis.
     */
    void plotFftTrackSeries( const std::vector<TrackedPoint>& points, const char* pid, const char* xlab,
                             const char* ylab, AxisFollow& follow,
                             std::deque<float> TrackedPoint::PeakTrack::* mem );

    /**
     * @brief Mode-spacing row: |f_a - f_b| between the two tracks selected on the Analysis tab.
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to draw.
     */
    void plotFftSpacing( const std::vector<TrackedPoint>& points );

    /**
     * @brief Draws the cursor readout table (value, band power, centroid and total power per point).
     */
    void renderCursorTable();

    /**
     * @brief Draws the Cursor tab's CSV export buttons and their status line.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points.
     */
    void renderCursorExports( GuiContext& ctx );

    /**
     * @brief Advances the peak tracks of one point from the freshly analysed peaks.
     * Matches existing tracks by frequency continuity, auto-activates new peaks when enabled,
     * appends to the scatter series and trims every series to the retained-buffer cap. Series
     * only append when the point's time advanced.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked-point history cap.
     * @param[in,out] tp [TrackedPoint&] Point whose tracks and scatter series are updated.
     * @param[in] peaks [const std::vector<PHOENIX::Analysis::SpectralPeak>&] Peaks of the primary spectrum.
     * @param[in] df [float] Frequency resolution of the primary spectrum in 1/ps.
     */
    void updatePointTracks( GuiContext& ctx, TrackedPoint& tp,
                            const std::vector<PHOENIX::Analysis::SpectralPeak>& peaks, float df );

    /**
     * @brief Fills the cache with the FFT of each alive track's mean-subtracted frequency series.
     * @param[in,out] c [FftUI::Cache&] Cache entry whose track_pkfft map is rebuilt.
     * @param[in] tp [const TrackedPoint&] Point owning the tracks.
     */
    void buildTrackDriftSpectra( FftUI::Cache& c, const TrackedPoint& tp );
};

}

#endif
