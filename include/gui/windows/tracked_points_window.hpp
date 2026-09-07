#pragma once

#ifdef SFML_RENDER

#include <algorithm>
#include <complex>
#include <map>
#include <string>
#include <vector>
#include "imgui.h"
#include "analysis/spectrum.hpp"
#include "gui/widgets/plot_controls.hpp" // AxisFollow / FftCadence / CompBits

namespace PHOENIX::Gui {

struct GuiContext;
struct TrackedPoint;

// "Time Evolution" window: time series of all tracked points, plus the FFT
// popout ("Time Evolution FFT##tevfft") that owns the spectral analysis.
class TrackedPointsWindow {
   public:
    bool open = false;

    // True while the time-series plot is hovered; the matrix panels read this
    // to highlight their tracked-point markers.
    bool ts_hovered = false;

    // FFT popout open flag. Doubles as the dispatch-table registration flag
    // (window_dispatch.cpp): while true, "Time Evolution FFT##tevfft" is
    // listed; closing that window clears it, which de-registers it next frame.
    bool show_fft_ = false;

    void render( GuiContext& ctx );

    // The FFT popout (subplan 04). Registered as a dispatch-table entry only
    // while show_fft_ is true; closing the window clears show_fft_, which
    // de-registers it next frame — same lifecycle as the Kymo FFT popouts.
    // Implemented in tracked_points_fft_window.cpp.
    void renderFftWindow( GuiContext& ctx );

    // Display-window depth (samples shown / FFT'd) — persisted with the layout
    // (plan 07). Distinct from the retained-buffer cap on TrackedPointSeries.
    int  windowDepth() const { return hist_window_; }
    void setWindowDepth( int w ) { hist_window_ = std::max( 10, w ); }

   private:
    // Shared window-function settings: edited in the FFT popout's "Window" tab,
    // applied to the popout spectra (apply_smoothing_) AND to the main-window
    // time-series preview (smooth_preview_). The coupling is deliberate: the
    // preview flag belongs to the main plot, the FFT flag to the popout.
    bool  apply_smoothing_ = false; // apply the custom window to FFT spectra
    bool  smooth_preview_  = false; // also multiply the time-series plots
    int   window_fn_type_  = 3;     // 0=Gaussian 1=Hann 2=Blackman 3=Flat
    float window_fn_sigma_ = 0.4f;  // Gaussian sigma (fraction of half-window)
    int   window_fn_power_ = 1;     // super-Gaussian exponent N in exp(-(x²)^N)

    int  hist_window_    = 1024; // how many samples to show and FFT
    bool overlay_mode_   = true; // true = all in one graph, false = individual
    AxisFollow autoscale_ts_;    // was bool autoscale_ts_

    // State of the FFT popout (persists while the popout is open).
    struct FftUI {
        // ---- display ----
        int    db_mode         = 0; // 0 Linear, 1 Log, 2 dB
        bool   show_band       = false;
        double band_lo         = 0.0, band_hi = 1.0; // frequency band (drag lines)
        double cursor_f        = 0.0;                // frequency cursor (drag line)
        bool   show_peaks      = true;               // annotate peaks on the spectrum
        float  peak_threshold  = 0.05f;
        int    max_peaks       = 8;

        // ---- sub-plots ----
        bool   show_peak_track     = false;
        bool   show_peak_track_fft = false;
        bool   show_amplitude      = false; // amp on the Y2 axis of the track

        // ---- multi-peak tracking (replaces the old dominant-peak track) ----
        float  track_tolerance = 0.f; // association window (1/ps); lazy-seeded to ~2.5·df
        float  onset_frac      = 0.5f; // onset threshold as a fraction of track max
        int    max_gap         = 6;    // frames a track survives unmatched before dropping
        bool   overlay_chirp   = false; // dashed df/dt fit over each track
        bool   overlay_growth  = false; // exp(γ·t) envelope over each track
        bool   show_fwhm       = false; // extra row: FWHM(narrowing) vs t
        bool   show_relpow     = false; // extra row: relative-power share vs t
        bool   show_spacing    = false; // extra row: |f_a - f_b| between two tracks
        bool   auto_track_new  = false; // auto-activate any new peak (up to kMaxTracks)
        int    peak_track_mode = 0;     // 0 = Mapped (frequency-continuity), 1 = Scatter (loose)
        int    space_point = -1;        // point index for the spacing row (tracks live per point)
        int    space_a = -1, space_b = -1; // track ids for the spacing row

        AxisFollow fft_follow;      // spectrum sub-plot
        AxisFollow peak_follow;     // peak-track sub-plot
        AxisFollow peakfft_follow;  // peak-track-FFT sub-plot
        AxisFollow fwhm_follow;     // FWHM-narrowing sub-plot
        AxisFollow relpow_follow;   // relative-power sub-plot
        AxisFollow spacing_follow;  // mode-spacing sub-plot

        // ---- recompute cadence (same FftCadence protocol as the Kymograph) ----
        FftCadence cadence;
        bool       cadence_seeded = false;
        FftTimePoint last_time {};

        // Height of the sub-plot stack in px; the user drags the splitter line
        // between the graphs and the Peaks/Cursor/Window tabs to change it.
        float subplot_h = 280.f;

        // ---- cached spectra per point, rebuilt on cadence/data change ----
        struct Cache {
            // Primary spectrum: the highest-priority enabled component. Raw
            // complex bins drive the phase/band-power readouts; the plotted
            // magnitude is abs(bin)/n (linear), transformed per frame by the
            // Linear/Log/dB selector.
            std::vector<float>               freq;
            std::vector<std::complex<float>> bins;
            // Every enabled component as (CompBits bit, (freq, mag)) for
            // plotting — magnitudes are linear; display transform is per frame.
            std::vector<std::pair<unsigned, std::pair<std::vector<float>, std::vector<float>>>> comps;
            // Per-track FFT of each activated peak's frequency drift (freq, mag),
            // keyed by track id, computed at rebuild from that track's freq series.
            std::map<int, std::vector<std::pair<float, float>>> track_pkfft;
            std::string point_name;
            ImVec4      col;
            bool        is_complex = false;
            int         win_offset = -1, win_n = -1; // window the cache was built from
            unsigned    mask_seen  = 0;              // point's fft_mask at build time
        };
        std::map<int, Cache> cache;
        int  n_points_seen = -1; // forces a rebuild when the point list changes
    };
    FftUI fft_ui_;

    // Point rename modal (members, not function-locals, so they are per-window
    // and never go stale across delete/erase).
    int  rename_idx_ = -1;
    char rename_buf_[256] = {};

    void renderControlsRow( GuiContext& ctx );
    void renderPointList( GuiContext& ctx );
    bool exportCsv( GuiContext& ctx, const std::string& path );
    void renderWindowFnPanel(); // shown inside the FFT popout's "Window" tab
    void renderPeaksTab( GuiContext& ctx );
    void renderAnalysisTab( GuiContext& ctx );
    void renderCursorTab( GuiContext& ctx );

    // Short-lived export feedback (subplan 10): the message from the last
    // Export CSV, faded by exportStatusLine() after ~5 s.
    std::string last_export_;
    float       last_export_age_ = 0.f;

    // Trim every point's history + peak track to `cap` under the display lock
    // (buffer shrink). Shared by the main window and the FFT popout's window row.
    void trimHistoryLocked( GuiContext& ctx, int cap );

    // Analyse the cached primary spectrum of point `idx` (empty if none).
    std::vector<PHOENIX::Analysis::SpectralPeak> pointPeaks( int idx ) const;

    // Activate a PeakTrack for `peak` on point `tp` (shared by the Peaks-tab
    // toggle and the auto-track-new-peaks path). Returns false when the point has
    // no sample time yet or the per-point track cap is reached.
    bool addPeakTrack( TrackedPoint& tp, const PHOENIX::Analysis::SpectralPeak& peak );

    // Which graph row a per-graph "Export CSV" button targets.
    enum class PeakGraph { Spectrum, PeakTrack, Scatter, PeakFft, Fwhm, RelPow, Spacing };

    // Write the current contents of one graph row to CSV (one button per graph).
    void exportPeakGraph( GuiContext& ctx, PeakGraph graph );

    // Recompute every enabled point's spectra + peak track (FFT popout).
    void rebuildFftSpectra( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
