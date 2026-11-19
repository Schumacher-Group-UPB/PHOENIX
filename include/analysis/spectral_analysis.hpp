#pragma once

/**
 * @file spectral_analysis.hpp
 * @brief Spectral analysis over tracked point time series.
 *
 * Peak detection and windowing live in spectrum.hpp; FFTs run through
 * Compute::Host::FFT.
 */

#include <complex>
#include <map>
#include <vector>
#include "analysis/series.hpp"
#include "analysis/spectrum.hpp"

namespace PHOENIX::Analysis {

/**
 * @brief Spectral settings that affect the result, not the display.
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
 * @brief One point's cached spectrum; the primary component keeps raw complex bins.
 */
struct PointSpectrum {
    std::vector<float> freq;   ///< 1/ps (primary axis)
    std::vector<std::complex<float>> bins; ///< raw complex bins of the primary component
    std::vector<std::pair<unsigned, std::pair<std::vector<float>, std::vector<float>>>> comps; ///< (comp bit, (freq, mag)) — magnitudes are linear, windowed, /n normalised.
    int  win_offset = -1, win_n = -1; ///< sample window this cache was computed from
    unsigned mask_seen = 0;  ///< components present in the window
    bool is_complex = false; ///< the source matrix holds complex values
    std::string point_name;  ///< display label of the point

    /**
     * @brief Whether any component magnitude series is cached.
     * @return [bool] True when no component spectrum is cached.
     */
    bool empty() const { return comps.empty(); }
    /**
     * @brief Frequency bin spacing (1/ps); 1 when unresolved.
     * @return [float] Spacing between the first two primary bins, or 1 with fewer than two bins.
     */
    float df() const { return freq.size() >= 2 ? freq[1] - freq[0] : 1.f; }
    /**
     * @brief Magnitude series of the highest-priority cached component, or null.
     * @return [const std::vector<float>*] Magnitude series of the first cached component, or null when the cache is empty.
     */
    const std::vector<float>* primaryMag() const;
};

/**
 * @brief Rebuilds the cached spectrum for the trailing window of @p s.
 * @param[in] s [const PointSeries&] Recorded series to transform.
 * @param[in] hist_window [int] Maximum number of trailing samples to transform.
 * @param[in] cfg [const SpectralConfig&] Windowing settings; the window function is applied only when apply_smoothing is set.
 * @param[out] out [PointSpectrum&] Receives the spectrum; left unchanged when the function returns false.
 * @return [bool] false below 2 usable samples or with no enabled component.
 * @note Fails when the trailing window has fewer than two samples or no component
 * produced bins.
 */
bool computePointSpectrum( const PointSeries& s, int hist_window, const SpectralConfig& cfg,
                           PointSpectrum& out );

/**
 * @brief A single frequency-continuation track of one activated peak.
 */
struct PointPeakTrack {
    int  id      = 0;       ///< stable 1-based id within the point
    bool alive   = true;    ///< the track is still being updated
    bool dropped = false;   ///< continuity lost (gap >= max_gap)
    std::string label;      ///< "P1", "P2", ...
    float last_freq = -1.f; ///< continuity anchor (1/ps)
    int   gap       = 0;    ///< frames since the last match
    std::deque<float> t, freq, amp, fwhm, q, rel_power; ///< per-sample track history
};

/**
 * @brief Loose (unmapped) scatter dump of every detected peak.
 */
struct PointScatter {
    std::deque<float> t, freq, amp, fwhm, q, rel_power; ///< per-peak sample history
};

/**
 * @brief Per-point peak tracker: owns the alive tracks and the scatter dump.
 */
struct PeakTracker {
    std::vector<PointPeakTrack> tracks; ///< alive frequency-continuation tracks
    PointScatter                scatter; ///< loose dump of every detected peak
    int  next_id = 1;                   ///< next stable track id

    /**
     * @brief Advances tracks and scatter from @p spec at the series' last sample time.
     * Every track advances at most once per distinct sample time, so repeated updates
     * within one frame neither duplicate samples nor inflate the drop gap.
     * @param[in] s [const PointSeries&] Series whose last sample time stamps the update and whose max_hist caps the histories.
     * @param[in] spec [const PointSpectrum&] Current spectrum of @p s; must hold at least one component.
     * @param[in] cfg [const SpectralConfig&] Peak-detection, tracking and scatter settings.
     * @return [std::map<int, std::vector<std::pair<float, float>>>] Per track, the FFT of its frequency drift as (track id, (freq, mag)).
     */
    std::map<int, std::vector<std::pair<float, float>>> update(
        const PointSeries& s, const PointSpectrum& spec, const SpectralConfig& cfg );

    /**
     * @brief Drops every track and the scatter dump, restarting the id sequence.
     */
    void clear();
    /**
     * @brief Trims every track and the scatter dump to @p cap samples.
     * @param[in] cap [int] Maximum number of samples kept per history, clamped to at least 10.
     */
    void trimTo( int cap );
};

/**
 * @brief Appends a new track seeded from @p peak.
 * @param[in,out] tr [PeakTracker&] Tracker that receives the track.
 * @param[in] peak [const SpectralPeak&] Peak whose frequency, amplitude, FWHM, Q and relative power seed the track.
 * @return [bool] false when the per-point track cap is already reached.
 * @note The seeded time sample is a placeholder for the caller to overwrite.
 */
bool addPeakTrack( PeakTracker& tr, const SpectralPeak& peak );

/**
 * @brief Mean sample spacing of the first usable point, for the Δf / f_max readout.
 * Only the first point with at least two samples is consulted, so the readout does
 * not depend on which points happen to be enabled.
 * @param[in] points [const std::vector<PointSeries>&] Tracked-point series; only the first with two or more samples is used.
 * @param[in] hist_window [int] Maximum number of trailing samples the FFT uses.
 * @param[out] df [float*] Receives the bin spacing 1/(N·Δt) in 1/ps, with N = min(@p hist_window, samples); must not be null.
 * @param[out] fmax [float*] Receives the Nyquist frequency in 1/ps; must not be null.
 * @param[out] n_samples [int*] Receives the sample count of the chosen point; may be null.
 * @return [bool] false when no point has at least 2 samples.
 * @note Δf = 1/(N·Δt) and f_max = 1/(2·Δt).
 */
bool frequencyResolution( const std::vector<PointSeries>& points, int hist_window,
                          float* df, float* fmax, int* n_samples );

/**
 * @brief Cursor readout (interpolated magnitude and phase at a frequency).
 */
struct CursorReadout {
    bool  valid = false; ///< false when the cursor lies outside the spectrum
    float mag   = 0.f;   ///< |F| interpolated at the cursor frequency
    float phase = 0.f;   ///< phase at the cursor frequency
};
/**
 * @brief Interpolated magnitude/phase readout at frequency @p f.
 * @param[in] spec [const PointSpectrum&] Spectrum holding the primary bins and frequency axis.
 * @param[in] f [float] Cursor frequency (1/ps).
 * @return [CursorReadout] Linearly interpolated magnitude (normalised by the window length) and phase in radians.
 * @note Out-of-range cursors and a malformed cache return an invalid readout.
 */
CursorReadout cursorReadout( const PointSpectrum& spec, float f );

/**
 * @brief Band-power statistics over a frequency band.
 */
struct BandStats {
    double band_pow   = 0.0; ///< Σ |F|² over [band_lo, band_hi] (normalised by /win_n²)
    double total_pow  = 0.0; ///< Σ |F|² over the full spectrum.
    double frac       = 0.0; ///< band_pow / total_pow
    double centroid   = 0.0; ///< Σ f·mag² / Σ mag² (1/ps)
};
/**
 * @brief Computes the band-power statistics of @p spec over [band_lo, band_hi].
 * The centroid weights by |F|², so it is recomputed over a second pass once the
 * total power is known.
 * @param[in] spec [const PointSpectrum&] Spectrum holding the primary bins and frequency axis.
 * @param[in] band_lo [float] Lower band edge (1/ps), inclusive.
 * @param[in] band_hi [float] Upper band edge (1/ps), inclusive.
 * @return [BandStats] Band power, total power, their ratio and the power-weighted centroid.
 */
BandStats bandStats( const PointSpectrum& spec, float band_lo, float band_hi );

/**
 * @brief Δf between the two strongest detected peaks, in 1/ps; 0 with fewer than two.
 * @param[in] spec [const PointSpectrum&] Spectrum whose primary magnitude series is searched for peaks.
 * @param[in] cfg [const SpectralConfig&] Peak-detection threshold and peak limit.
 * @return [float] Frequency difference (1/ps) of the first two peaks returned by the peak search, or 0 with fewer than two.
 */
float modeSpacing( const PointSpectrum& spec, const SpectralConfig& cfg );

}
