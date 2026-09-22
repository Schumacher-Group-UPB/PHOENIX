#pragma once

/**
 * @file spectral_analysis.hpp
 * @brief Spectral analysis over tracked point time series.
 *
 * GUI-independent: no ImGui, no display state. Peak detection / peak matching /
 * window functions come from analysis/spectrum.hpp; FFTs run through
 * Compute::Host::FFT.
 */

#include <complex>
#include <map>
#include <vector>
#include "analysis/series.hpp"
#include "analysis/spectrum.hpp"

namespace PHOENIX::Analysis {

/**
 * @brief Tunable spectral-analysis configuration (mirrors the GUI's FFT-control state
 * that affects the analysis, not the display).
 */
struct SpectralConfig {
    float threshold_rel = 0.05f;   ///< peak detection threshold (fraction of max)
    int   max_peaks     = 8;       ///< max detected peaks per point
    float track_tolerance = 0.f;   ///< frequency-continuation window (1/ps); 0 = auto 2.5·df
    int   max_gap       = 6;       ///< frames a track survives unmatched before dropping
    bool  auto_track_new = false;  ///< auto-activate newly detected peaks
    float onset_frac    = 0.5f;    ///< onset = first time amp reaches frac·max
    bool  apply_smoothing = false; ///< apply the window function before the FFT
    int   window_fn_type = WindowFnFlat;    ///< Gaussian/Hann/Blackman/Flat
    float window_fn_sigma = 0.4f;   ///< super-Gaussian width parameter
    int   window_fn_power  = 1;     ///< super-Gaussian exponent N
    bool  dump_scatter  = true;    ///< record every detected peak (loose landscape)
    int   max_tracks    = 8;       ///< per-point track cap
};

/**
 * @brief One point's cached spectrum. The PRIMARY component (highest-priority enabled
 * bit) keeps RAW complex bins for phase / band-power readouts; every enabled
 * component gets a magnitude series.
 */
struct PointSpectrum {
    std::vector<float> freq;   ///< 1/ps (primary axis)
    std::vector<std::complex<float>> bins; ///< raw complex bins of the primary component
    /** @brief (comp bit, (freq, mag)) — magnitudes are linear, windowed, /n normalised. */
    std::vector<std::pair<unsigned, std::pair<std::vector<float>, std::vector<float>>>> comps;
    int  win_offset = -1, win_n = -1; ///< sample window this cache was computed from
    unsigned mask_seen = 0;  ///< components present in the window
    bool is_complex = false; ///< the source matrix holds complex values
    std::string point_name;  ///< display label of the point

    /** @brief Whether any component magnitude series is cached. */
    bool empty() const { return comps.empty(); }
    /** @brief Frequency bin spacing (1/ps); 1 when unresolved. */
    float df() const { return freq.size() >= 2 ? freq[1] - freq[0] : 1.f; }
    /** @brief Magnitude series of the highest-priority cached component, or null. */
    const std::vector<float>* primaryMag() const;
};

/**
 * @brief Rebuild the cached spectrum for one point's trailing window. Returns false
 * when the point has fewer than 2 usable samples or no enabled component.
 */
bool computePointSpectrum( const PointSeries& s, int hist_window, const SpectralConfig& cfg,
                           PointSpectrum& out );

/** @brief A single frequency-continuation track of one activated peak. */
struct PointPeakTrack {
    int  id      = 0;       ///< stable 1-based id within the point
    bool alive   = true;    ///< the track is still being updated
    bool dropped = false;   ///< continuity lost (gap >= max_gap)
    std::string label;      ///< "P1", "P2", ...
    float last_freq = -1.f; ///< continuity anchor (1/ps)
    int   gap       = 0;    ///< frames since the last match
    std::deque<float> t, freq, amp, fwhm, q, rel_power; ///< per-sample track history
};

/** @brief Loose (unmapped) scatter dump of every detected peak. */
struct PointScatter {
    std::deque<float> t, freq, amp, fwhm, q, rel_power; ///< per-peak sample history
};

/**
 * @brief Stateful per-point peak tracker: owns the alive tracks + scatter dump and
 * advances them per FFT recompute by frequency continuity.
 */
struct PeakTracker {
    std::vector<PointPeakTrack> tracks; ///< alive frequency-continuation tracks
    PointScatter                scatter; ///< loose dump of every detected peak
    int  next_id = 1;                   ///< next stable track id

    /**
     * @brief Advance tracks + scatter given the freshly computed `spec` at the current
     * sample time `t` (taken from the series' last time). Returns, per track,
     * the FFT of that track's frequency drift (id -> (freq, mag)).
     */
    std::map<int, std::vector<std::pair<float, float>>> update(
        const PointSeries& s, const PointSpectrum& spec, const SpectralConfig& cfg );

    /** @brief Drop every track and scatter sample. */
    void clear();
    /** @brief Drop oldest samples of every track down to @p cap. */
    void trimTo( int cap );
};

/**
 * @brief Force-activate a track for `peak` (the Peaks-tab toggle / auto-track path).
 * Returns false when the per-point cap is reached.
 */
bool addPeakTrack( PeakTracker& tr, const SpectralPeak& peak );

/**
 * @brief First enabled point's mean sample spacing, so the buffer readout matches the
 * GUI's (Δf = 1/(N·Δt), f_max = 1/(2·Δt)). Returns false when no point has ≥2 samples.
 */
bool frequencyResolution( const std::vector<PointSeries>& points, int hist_window,
                          float* df, float* fmax, int* n_samples );

/** @brief Cursor readout (interpolated magnitude and phase at a frequency). */
struct CursorReadout {
    bool  valid = false; ///< false when the cursor lies outside the spectrum
    float mag   = 0.f;   ///< |F| interpolated at the cursor frequency
    float phase = 0.f;   ///< phase at the cursor frequency
};
/** @brief Interpolated magnitude/phase readout at frequency @p f. */
CursorReadout cursorReadout( const PointSpectrum& spec, float f );

/** @brief Band-power statistics over [band_lo, band_hi]. */
struct BandStats {
    double band_pow   = 0.0; ///< Σ |F|² over [band_lo, band_hi] (normalised by /win_n²)
    double total_pow  = 0.0; ///< Σ |F|² over the full spectrum.
    double frac       = 0.0; ///< band_pow / total_pow
    double centroid   = 0.0; ///< Σ f·mag² / Σ mag² (1/ps)
};
/** @brief Band-power statistics over [band_lo, band_hi]. */
BandStats bandStats( const PointSpectrum& spec, float band_lo, float band_hi );

/**
 * @brief Δf of the two strongest detected peaks (mode-spacing readout). Returns 0 when
 * fewer than two peaks are detected.
 */
float modeSpacing( const PointSpectrum& spec, const SpectralConfig& cfg );

} // namespace PHOENIX::Analysis
