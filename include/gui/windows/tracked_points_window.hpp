#pragma once

/**
 * @file tracked_points_window.hpp
 * @brief "Time Evolution" window and its FFT popout.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <complex>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>
#include "imgui.h"
#include "analysis/spectral_analysis.hpp"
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
    bool open = true; ///< whether the window is open (the Time Evolution editor is part of every built-in workbench)

    bool ts_hovered = false; ///< True while the time-series plot is hovered; matrix panels read this to highlight their tracked-point markers.

    bool show_fft_ = false; ///< FFT popout open flag, doubling as its dispatch-table registration flag: while true "Time Evolution FFT##tevfft" is listed, and closing that window clears it, de-registering it next frame.

    /**
     * @brief Draws the toolbar, the point cards and the time-series plots, or the empty state.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     */
    void render( GuiContext& ctx );

    /**
     * @brief Render the FFT popout, registered as a dispatch-table entry only while
     * show_fft_ is true.
     * The recompute gate follows the same FftCadence protocol as the Kymograph: a
     * changed window, component mask or point count forces an immediate rebuild.
     * The plots enabled by their toggles are the reorderable tabs of one tab bar (Spectrum first); a plot can be
     * popped out into its own window and returns to the bar when that window is closed. The X axes are
     * deliberately not linked, because the spectrum and drift plots are frequency axes of different scale while
     * the track plots are time. Each primary line's own maximum drives its dB scale and its peak annotations.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     */
    void renderFftWindow( GuiContext& ctx );

    /**
     * @brief The FFT popout's tabs (label + body). Single source for rendering and for
     * the screenshot candidate list.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     * @return [std::vector<TabPage>] Peaks, Cursor and Analysis tab pages.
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
    void setWindowDepth( int w ) {
        hist_window_ = std::max( 10, w );
        markSpectralEdited( false );
    }

    /**
     * @brief Removes a tracked point from the analysis engine and from the list, re-indexing the engine indices behind it.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the engine.
     * @param[in] index [int] Index of the point in the list.
     */
    void removePoint( GuiContext& ctx, int index );

   private:
    PHOENIX::Analysis::SpectralConfig spectral_cfg_; ///< Spectral settings shared by every point, pushed to the analysis engine. The window-function fields are edited in the FFT popout's "Window" popover; they are also applied to the main-window time-series preview when smooth_preview_ is set.
    bool          spectral_seeded_ = false; ///< whether spectral_cfg_ was adopted from the engine
    bool          spectral_edited_ = false; ///< whether a setting was edited; until then each point keeps its own engine settings
    bool          depth_edited_    = false; ///< whether the window depth was changed; until then a CLI-defined point keeps its own FFT window
    std::uint64_t spectral_gen_    = 0;     ///< bumped on every push-worthy change
    bool          smooth_preview_  = false; ///< also multiply the time-series plots

    int  hist_window_    = 1024;    ///< how many samples to show and FFT
    bool overlay_mode_   = true;    ///< true = all in one graph, false = individual
    AxisFollow autoscale_ts_;       ///< autoscale state of the time-series plot

    float list_h_           = 0.f; ///< point-list pane height; 0 = auto-fit to content
    float list_h_effective_ = 0.f; ///< height used last frame (seeds the first drag)

    /**
     * @brief The plots of the FFT popout, in their default tab order.
     */
    enum class FftPlot {
        Spectrum = 0, ///< spectrum of every enabled point; always available.
        PeakTrack,    ///< frequency of every followed peak over time.
        PeakFft,      ///< spectrum of each track's frequency drift.
        Fwhm,         ///< linewidth of every track over time.
        RelPower,     ///< relative power share of every track over time.
        Spacing,      ///< frequency difference of the two tracks picked on the Analysis tab.
        Count         ///< number of plots; not a plot.
    };

    /**
     * @brief State of the FFT popout (persists while the popout is open).
     */
    struct FftUI {
        int    db_mode         = 0;     ///< 0 Linear, 1 Log, 2 dB
        bool   show_band       = false; ///< show the draggable frequency band
        double band_lo         = 0.0, band_hi = 1.0; ///< frequency band (drag lines)
        double cursor_f        = 0.0;                ///< frequency cursor (drag line)
        bool   show_peaks      = true;               ///< annotate peaks on the spectrum

        bool   show_peak_track     = false; ///< show the peak-track sub-plot
        bool   show_peak_track_fft = false; ///< show the peak-track-FFT sub-plot
        bool   show_amplitude      = false; ///< amp on the Y2 axis of the track

        bool   overlay_chirp   = false; ///< dashed df/dt fit over each track
        bool   overlay_growth  = false; ///< exp(γ·t) envelope over each track
        bool   show_fwhm       = false; ///< extra row: FWHM(narrowing) vs t
        bool   show_relpow     = false; ///< extra row: relative-power share vs t
        bool   show_spacing    = false; ///< extra row: |f_a - f_b| between two tracks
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

        bool plot_floating[(int)FftPlot::Count] = {}; ///< Whether a plot was popped out of the tab bar into its own window.

        float subplot_h = 280.f; ///< Height of the sub-plot stack in px, adjusted by the draggable splitter between the graphs and the Peaks/Cursor/Window tabs.

        /**
         * @brief Snapshot of one point's engine analysis, refreshed on cadence/data change.
         */
        struct Cache {
            PHOENIX::Analysis::PointSpectrum spectrum;  ///< spectrum of the trailing window; the primary component's raw complex bins drive the phase and band-power readouts
            PHOENIX::Analysis::PeakTracker   tracker;   ///< mapped peak tracks and scatter dump
            PHOENIX::Analysis::SpectralConfig cfg;      ///< settings the spectrum was computed with
            std::vector<PHOENIX::Analysis::SpectralPeak> peaks; ///< peaks of the primary spectrum
            std::map<int, std::vector<std::pair<float, float>>> track_pkfft; ///< per-track FFT of the frequency drift, keyed by track id
            std::string point_name;                     ///< label of the point
            ImVec4      col;                            ///< point color
            std::uint64_t version = 0;                  ///< engine version the snapshot was taken at

            double        cursor_f = -1.0, band_lo = -1.0, band_hi = -1.0; ///< readout key
            std::uint64_t readout_version = 0;          ///< snapshot version of the cached readouts
            bool          readout_valid = false;        ///< whether the readouts below match the key
            PHOENIX::Analysis::CursorReadout cursor;    ///< readout at cursor_f
            PHOENIX::Analysis::BandStats     band;      ///< statistics of [band_lo, band_hi]
        };
        std::map<int, Cache> cache; ///< per-point snapshots
        int  n_points_seen = -1;    ///< forces a refresh when the point list changes
        bool dirty         = false; ///< a settings or track edit forces a refresh on the next frame
    };
    FftUI fft_ui_; ///< FFT popout UI state

    int  rename_idx_ = -1;          ///< index of the point being renamed @note Members, not function-locals, so they are per-window and never go stale across delete/erase.
    char rename_buf_[256] = {};     ///< rename edit buffer

    /**
     * @brief Draws the compact toolbar: spectrum toggle, View, Points, Buffer and Export.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     */
    void renderToolbar( GuiContext& ctx );

    /**
     * @brief Draws one point's series, one line per selected component.
     * @param[in] tp [const TrackedPoint&] Point whose newest samples are drawn.
     * @param[in] use_point_color [bool] true to colour and name lines by the point (overlay graph), false by component.
     * @param[in] name [const std::string&] Legend prefix used when @p use_point_color is set.
     */
    void plotPointSeries( const TrackedPoint& tp, bool use_point_color, const std::string& name );

    /**
     * @brief Draws the time-series plots: all points in one graph or one graph per point.
     * Sets ts_hovered while a plot is hovered.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the matrix registry.
     * @param[in] active [const std::vector<int>&] Indices of the enabled points that have samples.
     */
    void renderPlots( GuiContext& ctx, const std::vector<int>& active );

    /**
     * @brief Render the list of tracked points and their cards.
     * Sizes the scrolling list from the number of expanded cards, then draws one row per point and
     * applies a requested deletion after the loop.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     */
    void renderPointList( GuiContext& ctx );
    /**
     * @brief One point's header row: expand caret, enable switch, colour, truncated label, context menu, series picker, "Show on matrix" icon and delete button.
     * The label is truncated to a UTF-8 boundary. The series picker is only drawn while the card is collapsed
     * and the row is wide enough to keep a readable label; expanded cards show it in the details instead.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points.
     * @param[in] i [int] Index of the point.
     * @param[in] row_h [float] Row height in pixels, for the card background.
     * @param[in,out] to_delete [int&] Set to @p i when the user asks to delete the point.
     */
    void renderPointRow( GuiContext& ctx, int i, float row_h, int& to_delete );
    /**
     * @brief Right-click menu of a point (rename, delete, go to pixel) and its rename dialog.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the panels.
     * @param[in] i [int] Index of the point.
     * @param[in,out] to_delete [int&] Set to @p i when the user picks Delete.
     */
    void renderPointContextMenu( GuiContext& ctx, int i, int& to_delete );
    /**
     * @brief Expanded part of a point's card: series and FFT component pickers (the FFT picker wraps below the series one at narrow widths) and the sample summary.
     * @param[in,out] ctx [GuiContext&] Context owning the panels.
     * @param[in,out] tp [TrackedPoint&] Point being shown.
     */
    void renderPointDetails( GuiContext& ctx, TrackedPoint& tp );
    /**
     * @brief Body of the FFT popout's Window popover: window shape, its parameters, the apply switches and a preview of the weights.
     */
    void renderWindowFnMenu();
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
     * @brief Draws the cursor hint and readout table.
     * Magnitude, phase, band power and total power all come from the cached complex
     * bins, so dragging the cursor never recomputes an FFT. The CSV exports live in the
     * popout toolbar's Export popover.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     */
    void renderCursorTab( GuiContext& ctx );

    ExportStatus last_export_; ///< Message from the last export, shown for about 5 s.

    /**
     * @brief Trim every point's mirrored history to @p cap under the display lock.
     * sample() also caps on push, but a paused solver would keep the oversized
     * deques until its next push, so a capacity reduction trims immediately under
     * the display lock.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the window state.
     * @param[in] cap [int] Maximum samples kept per series.
     * @note Shared by the main window and the FFT popout's window row.
     */
    void trimHistoryLocked( GuiContext& ctx, int cap );

    /**
     * @brief Pushes the window's spectral settings to the analysis engine for every point whose last push is stale.
     * The spectrum is recomputed by the engine, so the window never transforms anything itself.
     * The FFT is enabled in the engine only while the popout is open. The first call
     * adopts the engine's settings of the first point, so the controls show what the CLI computes.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the engine.
     */
    void syncSpectral( GuiContext& ctx );

    /**
     * @brief Records that a spectral input changed, so the next sync pushes it and the cache refreshes.
     * @param[in] setting [bool] true for an edit of spectral_cfg_, which makes the shared settings override each point's own; false for a window-depth change.
     */
    void markSpectralEdited( bool setting = true ) {
        spectral_edited_ = spectral_edited_ || setting;
        depth_edited_    = depth_edited_ || !setting;
        ++spectral_gen_;
        fft_ui_.dirty = true;
    }

    /**
     * @brief Starts, or stops, following @p peak of point @p idx in the engine.
     * @param[in,out] ctx [GuiContext&] Context owning the engine.
     * @param[in] idx [int] Tracked-point index.
     * @param[in] peak [const PHOENIX::Analysis::SpectralPeak&] Peak to follow or release.
     * @param[in] follow [bool] true to start a track, false to remove the one near the peak.
     */
    void setPeakFollowed( GuiContext& ctx, int idx, const PHOENIX::Analysis::SpectralPeak& peak, bool follow );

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
     * @brief Writes the given engine CSV files of every enabled point shown in the FFT popout.
     * Sets the export status line.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the engine.
     * @param[in] kinds [std::initializer_list<PHOENIX::Analysis::PointFile>] Files to write per point.
     */
    void writePointFiles( GuiContext& ctx, std::initializer_list<PHOENIX::Analysis::PointFile> kinds );

    /**
     * @brief Writes one graph row through the analysis engine's point writers, one file per enabled point.
     * The spectrum, track, scatter, FWHM and relative-power rows are the engine's `_spectrum`,
     * `_peaks` and `_scatter` files, so they match a CLI export of the same point; the drift
     * spectra are `_peakfft`, and the spacing row is written from the backend's track spacing.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the engine.
     * @param[in] graph [PeakGraph] Which graph's current contents to write.
     */
    void exportPeakGraph( GuiContext& ctx, PeakGraph graph );

    /**
     * @brief Refreshes the per-point snapshots of the engine's spectrum and peak tracker.
     * A point is copied only when its engine version changed; the peaks of the primary
     * spectrum and the drift spectra of the tracks are derived by the backend outside the display lock.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points, the engine and the FFT UI state.
     */
    void refreshFftCache( GuiContext& ctx );

    /**
     * @brief Brings the spectrum cache up to date: seeds the refresh cadence, syncs the spectral settings,
     * recomputes the cache when it is due and orders the integration band.
     * Runs for the visible Spectrum window and, while plots are popped out, for the hidden one.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the FFT UI state.
     */
    void updateFftCache( GuiContext& ctx );

    /**
     * @brief Draws the FFT popout's compact toolbar: Spectrum, Plot, Window, Buffer and Export popovers.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points and the FFT UI state.
     */
    void renderFftToolbar( GuiContext& ctx );

    /**
     * @brief Whether the FFT UI toggles currently offer @p plot.
     * @param[in] plot [FftPlot] Plot to query.
     * @return [bool] true when the plot has a tab (or floating window).
     */
    bool fftPlotEnabled( FftPlot plot ) const;

    /**
     * @brief Draws the enabled plots as a reorderable tab bar, one tab per plot.
     * A tab's context menu and the trailing pop-out button of the bar move the selected plot to a floating window;
     * plots already floating have no tab.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points.
     * @param[in] height [float] Height in px of the tab bar plus the plot below it.
     */
    void renderFftPlots( GuiContext& ctx, float height );

    /**
     * @brief Draws every plot that was popped out of the tab bar in its own dockable window; closing that window
     * puts the plot back into the tab bar. Call outside the Spectrum editor's window scope, once per frame, also
     * while the Spectrum window is hidden or collapsed. Without tracked points each window shows an empty state.
     * @param[in,out] ctx [GuiContext&] Context owning the tracked points.
     */
    void renderFloatingFftPlots( GuiContext& ctx );

    /**
     * @brief Draws one plot of the popout.
     * @param[in] plot [FftPlot] Plot to draw.
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to draw.
     * @param[in] size [const ImVec2&] Plot size; a negative component fills the remaining space.
     */
    void drawFftPlot( FftPlot plot, const std::vector<TrackedPoint>& points, const ImVec2& size );

    /**
     * @brief Spectrum plot: every enabled component line, band, cursor and peak annotations; the legend sits beside the plot.
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to draw.
     * @param[in] size [const ImVec2&] Plot size.
     */
    void plotFftSpectrum( const std::vector<TrackedPoint>& points, const ImVec2& size );

    /**
     * @brief Peak-track plot: mapped tracks with optional amplitude, chirp and growth overlays, or the scatter view.
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to draw.
     * @param[in] size [const ImVec2&] Plot size.
     */
    void plotFftPeakTrack( const std::vector<TrackedPoint>& points, const ImVec2& size );

    /**
     * @brief Peak-track-FFT plot: spectrum of each alive track's frequency drift.
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to draw.
     * @param[in] size [const ImVec2&] Plot size.
     */
    void plotFftPeakFft( const std::vector<TrackedPoint>& points, const ImVec2& size );

    /**
     * @brief One time-series plot of a per-track deque (FWHM or relative power).
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to draw.
     * @param[in] size [const ImVec2&] Plot size.
     * @param[in] pid [const char*] ImPlot id of the plot.
     * @param[in] xlab [const char*] X axis label.
     * @param[in] ylab [const char*] Y axis label.
     * @param[in,out] follow [AxisFollow&] Autoscale state of the plot.
     * @param[in] mem [std::deque<float> PHOENIX::Analysis::PointPeakTrack::*] Track series to plot against its time axis.
     */
    void plotFftTrackSeries( const std::vector<TrackedPoint>& points, const ImVec2& size, const char* pid,
                             const char* xlab, const char* ylab, AxisFollow& follow,
                             std::deque<float> PHOENIX::Analysis::PointPeakTrack::* mem );

    /**
     * @brief Mode-spacing plot: |f_a - f_b| between the two tracks selected on the Analysis tab.
     * @param[in] points [const std::vector<TrackedPoint>&] Tracked points to draw.
     * @param[in] size [const ImVec2&] Plot size.
     */
    void plotFftSpacing( const std::vector<TrackedPoint>& points, const ImVec2& size );

    /**
     * @brief Draws the cursor readout table (value, band power, centroid and total power per point).
     * The backend readouts are cached per point and recomputed only when the cursor, the band or the snapshot changes.
     */
    void renderCursorTable();

};

}

#endif
