#pragma once

/**
 * @file spectrum.hpp
 * @brief Windowing, FFT and peak-characterisation helpers.
 */

#include <complex>
#include <utility>
#include <vector>

namespace PHOENIX::Analysis {

/**
 * @brief Window-function types; Gaussian is the super-Gaussian exp(-(x²)^N).
 */
enum WindowFnType {
    WindowFnGaussian = 0, ///< super-Gaussian exp(-(x²)^N).
    WindowFnHann,         ///< Hann window.
    WindowFnBlackman,     ///< Blackman window.
    WindowFnFlat,         ///< rectangular (no window).
};

/**
 * @brief Builds a window function of length @p n into @p win.
 * @param[out] win [std::vector<float>&] Receives @p n window coefficients; resized and overwritten.
 * @param[in] n [int] Window length in samples.
 * @param[in] type [int] WindowFnType selecting the window; unrecognised values select the super-Gaussian.
 * @param[in] sigma [float] Super-Gaussian width relative to the half window length.
 * @param[in] power [int] Super-Gaussian exponent N.
 * @note @p sigma and @p power only affect the super-Gaussian default.
 */
void buildWindowFn( std::vector<float>& win, int n, int type, float sigma, int power = 1 );

/**
 * @brief Zero-pads to the next power of two, windows, transforms, and fills the one-sided spectrum.
 * @param[in] samples [const float*] Real samples; may be null, which yields empty output.
 * @param[in] n [int] Number of samples; fewer than 2 yields empty output.
 * @param[in] mean_dt_ps [float] Mean sample spacing (ps); must be positive.
 * @param[out] out_freq [std::vector<float>&] Receives the bin frequencies (1/ps), k/(N·dt) for the padded length N.
 * @param[out] out_mag [std::vector<float>&] Receives the bin magnitudes |FFT|/@p n of the windowed samples.
 * @param[in] custom_win [const float*] Per-sample window coefficients of length @p n; nullptr selects Hann.
 */
void computeSpectrum( const float* samples, int n, float mean_dt_ps,
                      std::vector<float>& out_freq,
                      std::vector<float>& out_mag,
                      const float* custom_win = nullptr );

/**
 * @brief Complex input: (re_s[], im_s[]) → one-sided |FFT(re + i·im)|.
 * @param[in] re_s [const float*] Real parts of the samples.
 * @param[in] im_s [const float*] Imaginary parts of the samples.
 * @param[in] n [int] Number of samples; fewer than 2 yields empty output.
 * @param[in] mean_dt_ps [float] Mean sample spacing (ps); must be positive.
 * @param[out] out_freq [std::vector<float>&] Receives the bin frequencies (1/ps).
 * @param[out] out_mag [std::vector<float>&] Receives the bin magnitudes |FFT|/@p n.
 * @param[in] custom_win [const float*] Per-sample window coefficients of length @p n; nullptr selects Hann.
 */
void computeComplexSpectrum( const float* re_s, const float* im_s, int n, float mean_dt_ps,
                             std::vector<float>& out_freq,
                             std::vector<float>& out_mag,
                             const float* custom_win = nullptr );

/**
 * @brief One-sided spectrum of the windowed real samples as raw complex FFT bins.
 * @param[in] samples [const float*] Real samples; may be null, which yields empty output.
 * @param[in] n [int] Number of samples; fewer than 2 yields empty output.
 * @param[in] mean_dt_ps [float] Mean sample spacing (ps); must be positive.
 * @param[out] out_freq [std::vector<float>&] Receives the bin frequencies (1/ps).
 * @param[out] out_bins [std::vector<std::complex<float>>&] Receives the N/2+1 complex bins, unnormalised.
 * @param[in] custom_win [const float*] Per-sample window coefficients of length @p n; nullptr selects Hann.
 * @note The magnitude-only helpers above are built on these.
 */
void computeSpectrumBins( const float* samples, int n, float mean_dt_ps,
                          std::vector<float>& out_freq,
                          std::vector<std::complex<float>>& out_bins,
                          const float* custom_win = nullptr );
/**
 * @brief One-sided spectrum of the windowed complex samples (re + i·im) as raw complex FFT bins.
 * @param[in] re_s [const float*] Real parts of the samples.
 * @param[in] im_s [const float*] Imaginary parts of the samples.
 * @param[in] n [int] Number of samples; fewer than 2 yields empty output.
 * @param[in] mean_dt_ps [float] Mean sample spacing (ps); must be positive.
 * @param[out] out_freq [std::vector<float>&] Receives the bin frequencies (1/ps).
 * @param[out] out_bins [std::vector<std::complex<float>>&] Receives the N/2+1 complex bins, unnormalised.
 * @param[in] custom_win [const float*] Per-sample window coefficients of length @p n; nullptr selects Hann.
 * @note The magnitude-only helpers above are built on these.
 */
void computeComplexSpectrumBins( const float* re_s, const float* im_s, int n, float mean_dt_ps,
                                 std::vector<float>& out_freq,
                                 std::vector<std::complex<float>>& out_bins,
                                 const float* custom_win = nullptr );

/**
 * @brief A characterised spectral peak.
 */
struct SpectralPeak {
    float freq      = 0.f; ///< parabolically interpolated, sub-bin
    float amplitude = 0.f; ///< interpolated peak magnitude
    int   bin       = 0;   ///< discrete bin the peak came from
    float fwhm      = 0.f; ///< full width at half maximum (frequency units); 0 if unresolved
    float q         = 0.f; ///< freq / fwhm (0 if fwhm == 0)
    float rel_power = 0.f; ///< this peak's band power / total power
};

/**
 * @brief Peaks above @p threshold_rel of the global maximum, interpolated to sub-bin
 * precision and sorted by amplitude.
 * Frequency and amplitude are refined by a three-point parabola, falling back to the
 * centre bin on a flat top. FWHM walks outward to the half-amplitude crossing and is
 * left at zero when the spectrum ends first, and the relative power is the in-band
 * share of the total, using the three peak bins when the width is unresolved.
 * @param[in] freq [const std::vector<float>&] Bin frequencies (1/ps).
 * @param[in] mag [const std::vector<float>&] Bin magnitudes, same length as @p freq.
 * @param[in] threshold_rel [float] Minimum peak height as a fraction of the global maximum, clamped to [0, 1].
 * @param[in] max_count [int] Maximum number of peaks returned, strongest first.
 * @return [std::vector<SpectralPeak>] Peaks sorted by descending amplitude; empty when the spectrum is empty or all zero.
 */
std::vector<SpectralPeak> analyzeSpectralPeaks(
    const std::vector<float>& freq, const std::vector<float>& mag,
    float threshold_rel, int max_count );

/**
 * @brief (freq, magnitude) pairs of the detected peaks, sorted by magnitude.
 * @param[in] freq [const std::vector<float>&] Bin frequencies (1/ps).
 * @param[in] mag [const std::vector<float>&] Bin magnitudes, same length as @p freq.
 * @param[in] threshold_frac [float] Minimum peak height as a fraction of the global maximum.
 * @param[in] max_peaks [int] Maximum number of peaks returned.
 * @return [std::vector<std::pair<float, float>>] Interpolated (frequency, amplitude) per peak, strongest first.
 * @note Thin wrapper over analyzeSpectralPeaks.
 */
std::vector<std::pair<float, float>> findSpectralPeaks(
    const std::vector<float>& freq, const std::vector<float>& mag,
    float threshold_frac, int max_peaks );

/**
 * @brief Least-squares linear fit y = slope·x + intercept.
 */
struct LinearFit {
    float slope     = 0.f; ///< fitted slope.
    float intercept = 0.f; ///< fitted intercept.
    float r2        = 0.f; ///< coefficient of determination.
    bool  valid     = false; ///< false when the fit was not computable.
};
/**
 * @brief Fits a straight line through the two series and reports the goodness of fit.
 * @param[in] x [const std::vector<float>&] Abscissa values.
 * @param[in] y [const std::vector<float>&] Ordinate values; must have the same size as @p x.
 * @return [LinearFit] Fit; valid is false for fewer than two points, mismatched sizes or a degenerate abscissa.
 */
LinearFit fitline( const std::vector<float>& x, const std::vector<float>& y );

/**
 * @brief Matches detected peaks to existing tracks by frequency continuity.
 * Candidates are sorted once and consumed greedily, so a track and a peak are each
 * claimed at most once.
 * @param[in] peaks [const std::vector<SpectralPeak>&] Peaks detected in the current spectrum.
 * @param[in] track_last_freq [const std::vector<float>&] Last matched frequency of each track (1/ps).
 * @param[in] track_gap [const std::vector<int>&] Frames each track has gone unmatched, parallel to @p track_last_freq.
 * @param[in] tolerance_ps [float] Maximum frequency distance for a match (1/ps); non-positive disables matching.
 * @param[in] max_gap [int] Gap at which a track is no longer eligible.
 * @return [std::vector<int>] Per track, the matched peak index, or -1 when no candidate is in tolerance.
 * @note Assignment is greedy (smallest distance first) and exclusive; tracks whose gap
 * already reached @p max_gap are ignored.
 */
std::vector<int> matchPeakTracks(
    const std::vector<SpectralPeak>& peaks,
    const std::vector<float>& track_last_freq,
    const std::vector<int>&   track_gap,
    float tolerance_ps, int max_gap );

/**
 * @brief Exponential growth or decay rate of a peak amplitude from a log|amp| vs t fit.
 * @param[in] t [const std::vector<float>&] Sample times (ps).
 * @param[in] amp [const std::vector<float>&] Peak amplitudes, same length as @p t.
 * @return [float] The slope in 1/ps, or quiet_NaN with fewer than 3 positive samples.
 * @note Skips non-positive amplitudes; returns NaN when fewer than three remain.
 */
float growthRate( const std::vector<float>& t, const std::vector<float>& amp );

/**
 * @brief First sample time at which the amplitude reaches the fraction of its maximum.
 * @param[in] t [const std::vector<float>&] Sample times (ps).
 * @param[in] amp [const std::vector<float>&] Amplitudes, same length as @p t.
 * @param[in] frac [float] Fraction of the maximum amplitude, clamped to [0, 1].
 * @return [float] quiet_NaN when it never does, or when the track is empty.
 */
float firstOnset( const std::vector<float>& t, const std::vector<float>& amp, float frac );

}
