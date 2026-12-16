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
    int   fft_window    = 0;       ///< trailing samples transformed; 0 = the point's whole retained window

    /**
     * @brief Member-wise equality, used to detect a settings change.
     * @param[in] o [const SpectralConfig&] Settings to compare against.
     * @return [bool] True when every field is equal.
     */
    bool operator==( const SpectralConfig& o ) const = default;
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
     */
    void update( const PointSeries& s, const PointSpectrum& spec, const SpectralConfig& cfg );

    /**
     * @brief Whether an alive track already follows a peak near @p freq.
     * @param[in] freq [float] Peak frequency (1/ps).
     * @param[in] tol [float] Association tolerance (1/ps).
     * @return [bool] True when an alive track's last frequency is within @p tol of @p freq.
     */
    bool follows( float freq, float tol ) const;

    /**
     * @brief Removes the first alive track that follows @p freq.
     * @param[in] freq [float] Peak frequency (1/ps).
     * @param[in] tol [float] Association tolerance (1/ps).
     * @return [bool] True when a track was removed.
     */
    bool removeNear( float freq, float tol );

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
 * @brief SeriesComp bit of a component token.
 * @param[in] comp [const std::string&] `abs`, `abs2`, `re`, `im`, `arg` or `z`; anything else selects `abs`.
 * @return [unsigned] The single SeriesComp bit.
 */
unsigned componentMask( const std::string& comp );

/**
 * @brief Frequency-continuation tolerance in effect for @p spec.
 * @param[in] cfg [const SpectralConfig&] Settings; a positive track_tolerance is used as is.
 * @param[in] spec [const PointSpectrum&] Spectrum whose resolution sets the automatic tolerance.
 * @return [float] cfg.track_tolerance, or 2.5 times the bin spacing when that is not positive.
 */
float trackTolerance( const SpectralConfig& cfg, const PointSpectrum& spec );

/**
 * @brief Peaks of the primary magnitude series of @p spec.
 * @param[in] spec [const PointSpectrum&] Spectrum to search.
 * @param[in] cfg [const SpectralConfig&] Threshold and maximum peak count.
 * @return [std::vector<SpectralPeak>] Detected peaks, strongest first; empty when @p spec is empty.
 */
std::vector<SpectralPeak> detectPeaks( const PointSpectrum& spec, const SpectralConfig& cfg );

/**
 * @brief FFT of each alive track's mean-subtracted frequency series.
 * The DC term of a peak-frequency series would swamp everything else, so the mean
 * is removed first; the window function of @p cfg is applied when smoothing is on.
 * @param[in] tr [const PeakTracker&] Tracker whose tracks are transformed.
 * @param[in] cfg [const SpectralConfig&] Window settings.
 * @return [std::map<int, std::vector<std::pair<float, float>>>] Per track id, the (freq, mag) bins; tracks with fewer than four samples or no time span are omitted.
 */
std::map<int, std::vector<std::pair<float, float>>> trackDriftSpectra(
    const PeakTracker& tr, const SpectralConfig& cfg );

/**
 * @brief Per-track figures of merit shown beside a peak track.
 */
struct TrackSummary {
    float chirp     = 0.f; ///< slope of the linear frequency fit (1/ps^2); NaN when not computable
    float growth    = 0.f; ///< exponential amplitude growth rate (1/ps); NaN when not computable
    float onset     = 0.f; ///< first time the amplitude reaches the onset fraction of its maximum (ps); NaN when never
    float mean_fwhm = 0.f; ///< mean linewidth over the track (1/ps)
    float last_rel_power = 0.f; ///< relative power of the most recent sample
    int   samples   = 0;   ///< number of track samples
};

/**
 * @brief Summarises @p tr.
 * @param[in] tr [const PointPeakTrack&] Track to summarise.
 * @param[in] onset_frac [float] Fraction of the maximum amplitude that defines the onset.
 * @return [TrackSummary] Chirp, growth, onset and mean linewidth; the fit figures are NaN for fewer than three samples.
 */
TrackSummary summarizeTrack( const PointPeakTrack& tr, float onset_frac );

/**
 * @brief Exponential amplitude envelope a0*exp(gamma*(t - t0)) fitted to a track.
 */
struct GrowthFit {
    bool  valid = false; ///< false when no usable fit exists
    float a0    = 0.f;   ///< amplitude at t0 (the first sample)
    float gamma = 0.f;   ///< growth rate (1/ps)
    float t0    = 0.f;   ///< time of the first sample (ps)

    /**
     * @brief Evaluates the envelope.
     * @param[in] t [const std::vector<float>&] Times (ps).
     * @return [std::vector<float>] a0*exp(gamma*(t - t0)) per entry; empty when the fit is invalid.
     */
    std::vector<float> curve( const std::vector<float>& t ) const;
};

/**
 * @brief Fits the growth envelope of @p tr.
 * @param[in] tr [const PointPeakTrack&] Track whose amplitude series is fitted.
 * @return [GrowthFit] Invalid for fewer than three samples, a non-finite rate or a first amplitude at or below 1e-12.
 */
GrowthFit growthFit( const PointPeakTrack& tr );

/**
 * @brief Frequency spacing |f_a - f_b| of two tracks over their common times.
 * Samples of @p a are paired with the nearest sample of @p b closer than half a sample spacing of @p a.
 * @param[in] a [const PointPeakTrack&] First track.
 * @param[in] b [const PointPeakTrack&] Second track.
 * @param[out] t [std::vector<float>&] Receives the paired times.
 * @param[out] df [std::vector<float>&] Receives the spacings (1/ps).
 */
void trackSpacing( const PointPeakTrack& a, const PointPeakTrack& b,
                   std::vector<float>& t, std::vector<float>& df );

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
