#pragma once

#ifdef SFML_RENDER

#include <complex>
#include <utility>
#include <vector>

namespace PHOENIX::Gui {

// FFT / spectral analysis helpers shared by the Time Evolution and
// Kymograph windows. CPU-side only; operates on display floats.

// Simple iterative Cooley-Tukey radix-2 FFT (in-place, power-of-2 length).
void fftInplace( std::vector<std::complex<float>>& x );

// Window-function types selectable in the Time Evolution window.
// Gaussian uses the super-Gaussian formula exp(-(x²)^N); N=1 = standard
// Gaussian, N>1 = flatter top.
enum WindowFnType { WindowFnGaussian = 0, WindowFnHann, WindowFnBlackman, WindowFnFlat };

// Build a window function of length n into win[].
void buildWindowFn( std::vector<float>& win, int n, int type, float sigma, int power = 1 );

// Zero-pads signal to next power-of-2, applies window, computes FFT,
// then fills out_freq (1/ps) and out_mag (one-sided magnitude spectrum).
// custom_win: optional per-sample window coefficients (length n); nullptr → Hann.
void computeDisplayFFT( const float* samples, int n, float mean_dt_ps,
                        std::vector<float>& out_freq,
                        std::vector<float>& out_mag,
                        const float* custom_win = nullptr );

// Complex FFT: input is (re_s[], im_s[]) → one-sided |FFT(re + i·im)|.
void computeComplexDisplayFFT( const float* re_s, const float* im_s, int n, float mean_dt_ps,
                               std::vector<float>& out_freq,
                               std::vector<float>& out_mag,
                               const float* custom_win = nullptr );

// Find local maxima above threshold_frac * global_max, sorted by magnitude descending.
std::vector<std::pair<float, float>> findSpectralPeaks(
    const std::vector<float>& freq, const std::vector<float>& mag,
    float threshold_frac, int max_peaks );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
