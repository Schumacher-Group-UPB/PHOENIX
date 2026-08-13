#pragma once

// General-purpose spectral analysis helpers (PHOENIX::Analysis).
//
// Host-side and GUI-independent: used by the GUI's time-evolution and kymograph
// windows, available to any other consumer. FFTs run through
// PHOENIX::Compute::Host::FFT (FFTW-backed); the helpers themselves carry no
// backend or display dependencies.

#include <complex>
#include <utility>
#include <vector>

namespace PHOENIX::Analysis {

// Window-function types selectable in the time-evolution window.
// Gaussian uses the super-Gaussian formula exp(-(x²)^N); N=1 = standard
// Gaussian, N>1 = flatter top.
enum WindowFnType { WindowFnGaussian = 0, WindowFnHann, WindowFnBlackman, WindowFnFlat };

// Build a window function of length n into win[].
void buildWindowFn( std::vector<float>& win, int n, int type, float sigma, int power = 1 );

// Zero-pads signal to next power-of-2, applies window, computes FFT,
// then fills out_freq (1/ps) and out_mag (one-sided magnitude spectrum).
// custom_win: optional per-sample window coefficients (length n); nullptr → Hann.
void computeSpectrum( const float* samples, int n, float mean_dt_ps,
                      std::vector<float>& out_freq,
                      std::vector<float>& out_mag,
                      const float* custom_win = nullptr );

// Complex input: (re_s[], im_s[]) → one-sided |FFT(re + i·im)|.
void computeComplexSpectrum( const float* re_s, const float* im_s, int n, float mean_dt_ps,
                             std::vector<float>& out_freq,
                             std::vector<float>& out_mag,
                             const float* custom_win = nullptr );

// Find local maxima above threshold_frac * global_max, sorted by magnitude descending.
std::vector<std::pair<float, float>> findSpectralPeaks(
    const std::vector<float>& freq, const std::vector<float>& mag,
    float threshold_frac, int max_peaks );

} // namespace PHOENIX::Analysis
