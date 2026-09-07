#pragma once

// Spectral analysis over tracked point time series for PHOENIX::Analysis.
//
// Extracted from the GUI's "Time Evolution FFT" window (rebuildFftSpectra,
// renderCursorTab, renderPeaksTab) and the Δf/f_max buffer readout, so the same
// computation is available to the headless analysis engine. GUI-independent:
// no ImGui, no display state. Peak detection / peak matching / window functions
// come from analysis/spectrum.hpp; FFTs run through Compute::Host::FFT.

#include <complex>
#include <map>
#include <vector>
#include "analysis/series.hpp"
#include "analysis/spectrum.hpp"

namespace PHOENIX::Analysis {

// Tunable spectral-analysis configuration (mirrors the GUI's FFT-control state
// that affects the analysis, not the display).
struct SpectralConfig {
    float threshold_rel = 0.05f;   // peak detection threshold (fraction of max)
    int   max_peaks     = 8;       // max detected peaks per point
    float track_tolerance = 0.f;   // frequency-continuation window (1/ps); 0 = auto 2.5·df
    int   max_gap       = 6;       // frames a track survives unmatched before dropping
    bool  auto_track_new = false;  // auto-activate newly detected peaks
    float onset_frac    = 0.5f;    // onset = first time amp reaches frac·max
    bool  apply_smoothing = false; // apply the window function before the FFT
    int   window_fn_type = WindowFnFlat;    // Gaussian/Hann/Blackman/Flat
    float window_fn_sigma = 0.4f;
    int   window_fn_power  = 1;
    bool  dump_scatter  = true;    // record every detected peak (loose landscape)
    int   max_tracks    = 8;       // per-point track cap
};

// One point's cached spectrum. The PRIMARY component (highest-priority enabled
// bit) keeps RAW complex bins for phase / band-power readouts; every enabled
// component gets a magnitude series.
struct PointSpectrum {
    std::vector<float> freq;   // 1/ps (primary axis)
    std::vector<std::complex<float>> bins;
    // (comp bit, (freq, mag)) — magnitudes are linear, windowed, /n normalised.
    std::vector<std::pair<unsigned, std::pair<std::vector<float>, std::vector<float>>>> comps;
    int  win_offset = -1, win_n = -1;
    unsigned mask_seen = 0;
    bool is_complex = false;
    std::string point_name;

    bool empty() const { return comps.empty(); }
    float df() const { return freq.size() >= 2 ? freq[1] - freq[0] : 1.f; }
    const std::vector<float>* primaryMag() const;
};

// Rebuild the cached spectrum for one point's trailing window. Returns false
// when the point has fewer than 2 usable samples or no enabled component.
bool computePointSpectrum( const PointSeries& s, int hist_window, const SpectralConfig& cfg,
                           PointSpectrum& out );

// A single frequency-continuation track of one activated peak.
struct PointPeakTrack {
    int  id      = 0;       // stable 1-based id within the point
    bool alive   = true;
    bool dropped = false;   // continuity lost (gap >= max_gap)
    std::string label;      // "P1", "P2", ...
    float last_freq = -1.f; // continuity anchor (1/ps)
    int   gap       = 0;
    std::deque<float> t, freq, amp, fwhm, q, rel_power;
};

// Loose (unmapped) scatter dump of every detected peak.
struct PointScatter {
    std::deque<float> t, freq, amp, fwhm, q, rel_power;
};

// Stateful per-point peak tracker: owns the alive tracks + scatter dump and
// advances them per FFT recompute by frequency continuity.
struct PeakTracker {
    std::vector<PointPeakTrack> tracks;
    PointScatter                scatter;
    int  next_id = 1;

    // Advance tracks + scatter given the freshly computed `spec` at the current
    // sample time `t` (taken from the series' last time). Returns, per track,
    // the FFT of that track's frequency drift (id -> (freq, mag)).
    std::map<int, std::vector<std::pair<float, float>>> update(
        const PointSeries& s, const PointSpectrum& spec, const SpectralConfig& cfg );

    void clear();
    void trimTo( int cap );
};

// Force-activate a track for `peak` (the Peaks-tab toggle / auto-track path).
// Returns false when the per-point cap is reached.
bool addPeakTrack( PeakTracker& tr, const SpectralPeak& peak );

// First enabled point's mean sample spacing, so the buff er readout matches the
// GUI's (Δf = 1/(N·Δt), f_max = 1/(2·Δt)). Returns false when no point has ≥2 samples.
bool frequencyResolution( const std::vector<PointSeries>& points, int hist_window,
                          float* df, float* fmax, int* n_samples );

// --- Cursor / band readouts (renderCursorTab) -------------------------------

struct CursorReadout {
    bool  valid = false;
    float mag   = 0.f;   // |F| interpolated at the cursor frequency
    float phase = 0.f;   // phase at the cursor frequency
};
CursorReadout cursorReadout( const PointSpectrum& spec, float f );

struct BandStats {
    double band_pow   = 0.0; // Σ |F|² over [band_lo, band_hi] (normalised by /win_n²)
    double total_pow  = 0.0;
    double frac       = 0.0; // band_pow / total_pow
    double centroid   = 0.0; // Σ f·mag² / Σ mag² (1/ps)
};
BandStats bandStats( const PointSpectrum& spec, float band_lo, float band_hi );

// Δf of the two strongest detected peaks (mode-spacing readout). Returns 0 when
// fewer than two peaks are detected.
float modeSpacing( const PointSpectrum& spec, const SpectralConfig& cfg );

} // namespace PHOENIX::Analysis
