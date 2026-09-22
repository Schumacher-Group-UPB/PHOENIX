#pragma once

/**
 * @file spectrum.hpp
 * @brief General-purpose spectral analysis helpers (PHOENIX::Analysis).
 *
 * Host-side and GUI-independent: used by the GUI's time-evolution and kymograph
 * windows, available to any other consumer. FFTs run through
 * PHOENIX::Compute::Host::FFT (FFTW-backed); the helpers themselves carry no
 * backend or display dependencies.
 */

#include <complex>
#include <utility>
#include <vector>

namespace PHOENIX::Analysis {

/**
 * @brief Window-function types selectable in the time-evolution window.
 * Gaussian uses the super-Gaussian formula exp(-(x²)^N); N=1 = standard
 * Gaussian, N>1 = flatter top.
 */
enum WindowFnType {
    WindowFnGaussian = 0, ///< super-Gaussian exp(-(x²)^N).
    WindowFnHann,         ///< Hann window.
    WindowFnBlackman,     ///< Blackman window.
    WindowFnFlat,         ///< rectangular (no window).
};

/** @brief Build a window function of length n into win[]. */
void buildWindowFn( std::vector<float>& win, int n, int type, float sigma, int power = 1 );

/**
 * @brief Zero-pads signal to next power-of-2, applies window, computes FFT,
 * then fills out_freq (1/ps) and out_mag (one-sided magnitude spectrum).
 * custom_win: optional per-sample window coefficients (length n); nullptr → Hann.
 */
void computeSpectrum( const float* samples, int n, float mean_dt_ps,
                      std::vector<float>& out_freq,
                      std::vector<float>& out_mag,
                      const float* custom_win = nullptr );

/** @brief Complex input: (re_s[], im_s[]) → one-sided |FFT(re + i·im)|. */
void computeComplexSpectrum( const float* re_s, const float* im_s, int n, float mean_dt_ps,
                             std::vector<float>& out_freq,
                             std::vector<float>& out_mag,
                             const float* custom_win = nullptr );

/**
 * @brief One-sided complex spectrum, RAW (unnormalized) FFT bins: magnitude =
 * abs(bins)/n, phase = std::arg(bins). Used by the Time Evolution FFT popout
 * for phase/band-power readouts — the magnitude-only helpers above are built
 * on top of these.
 */
void computeSpectrumBins( const float* samples, int n, float mean_dt_ps,
                          std::vector<float>& out_freq,
                          std::vector<std::complex<float>>& out_bins,
                          const float* custom_win = nullptr );
void computeComplexSpectrumBins( const float* re_s, const float* im_s, int n, float mean_dt_ps,
                                 std::vector<float>& out_freq,
                                 std::vector<std::complex<float>>& out_bins,
                                 const float* custom_win = nullptr );

/** @brief A characterised spectral peak. */
struct SpectralPeak {
    float freq      = 0.f; ///< parabolically interpolated, sub-bin
    float amplitude = 0.f; ///< interpolated peak magnitude
    int   bin       = 0;   ///< discrete bin the peak came from
    float fwhm      = 0.f; ///< full width at half maximum (frequency units); 0 if unresolved
    float q         = 0.f; ///< freq / fwhm (0 if fwhm == 0)
    float rel_power = 0.f; ///< this peak's band power / total power
};

/**
 * @brief Local maxima above threshold_rel * global_max, parabolically interpolated to
 * sub-bin precision and characterised (FWHM, Q, relative band power), sorted by
 * amplitude descending (strongest first).
 */
std::vector<SpectralPeak> analyzeSpectralPeaks(
    const std::vector<float>& freq, const std::vector<float>& mag,
    float threshold_rel, int max_count );

/**
 * @brief Sorted by magnitude descending. Implemented in terms of
 * analyzeSpectralPeaks (kept for any caller that only needs (freq, mag)).
 */
std::vector<std::pair<float, float>> findSpectralPeaks(
    const std::vector<float>& freq, const std::vector<float>& mag,
    float threshold_frac, int max_peaks );

/** @brief Least-squares linear fit y = slope·x + intercept (host, GUI-independent). */
struct LinearFit {
    float slope     = 0.f; ///< fitted slope.
    float intercept = 0.f; ///< fitted intercept.
    float r2        = 0.f; ///< coefficient of determination.
    bool  valid     = false; ///< false when the fit was not computable.
};
/** @brief Least-squares linear fit of @p y against @p x. */
LinearFit fitline( const std::vector<float>& x, const std::vector<float>& y );

/**
 * @brief Multi-peak tracking: match a current-frame set of detected peaks to the
 * previously-tracked peaks of a single point, by frequency continuity.
 * `track_last_freq` / `track_gap` are parallel arrays, one entry per alive
 * track. Each track adopts the nearest detected peak within `tolerance_ps`
 * (1/ps); assignment is greedy (smallest frequency distance first) and a
 * detected peak is claimed by at most one track. Tracks whose gap is already
 * >= `max_gap` are treated as expired and ignored, so a track that loses its
 * peak is never silently reassigned. Returns, per track, the matched peak
 * index, or -1 when there is no candidate within tolerance.
 */
std::vector<int> matchPeakTracks(
    const std::vector<SpectralPeak>& peaks,
    const std::vector<float>& track_last_freq,
    const std::vector<int>&   track_gap,
    float tolerance_ps, int max_gap );

/**
 * @brief Exponential growth/decay rate of a peak amplitude: fit log|amp| vs t and return
 * the slope (1/ps). Returns quiet_NaN when fewer than 3 positive samples.
 */
float growthRate( const std::vector<float>& t, const std::vector<float>& amp );

/**
 * @brief First time the amplitude reaches `frac * (track maximum)`, i.e. the onset of a
 * mode; quiet_NaN when the track never reaches it or has no data.
 */
float firstOnset( const std::vector<float>& t, const std::vector<float>& amp, float frac );

} // namespace PHOENIX::Analysis
