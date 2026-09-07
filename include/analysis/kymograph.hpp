#pragma once

// Kymograph (space-time) analysis for PHOENIX::Analysis.
//
// Extracted from the GUI's "Kymograph" window (tracked_cuts_window.cpp): the
// k-space (spatial FFT per frame) and f-space (temporal FFT per column)
// transforms and the per-frame argmax position track, computed directly in the
// GUI today. GUI-independent: no ImGui, no colormap, no display state. Operates
// on the plain frame buffers of analysis/CutSeries.

#include <complex>
#include <deque>
#include <vector>
#include "analysis/series.hpp"

namespace PHOENIX::Analysis {

// Which recorded component a kymograph display/transform reads.
enum class CutComp : int { Abs = 0, Abs2, Re, Im, Arg };

// CutComp -> the matching frame deque of a CutSeries. `do_abs2` is set when the
// selected component demands |z|² be applied (Abs2).
const std::deque<std::vector<float>>* cutComponent( const CutSeries& c, CutComp comp, bool* do_abs2 );

// Extract the displayed 2D buffer (frame-major: out[r*n_cols + c]) of a cut over
// the trailing `hist_window` frames, applying the selected component. Sets
// n_frames / n_cols / frame_offset (index into CutSeries::times).
std::vector<float> cutDisplay( const CutSeries& c, int hist_window, CutComp comp,
                               int* n_frames, int* n_cols, int* frame_offset );

// Hann window coefficient for sample i of n (the same window computeSpectrum uses).
float hannCoeff( int i, int n );

// --- k-space kymograph (spatial FFT of each frame) --------------------------
struct KymoSpatialFft {
    std::vector<std::complex<float>> cmplx; // n_frames × half_s complex bins
    int  half_s       = 0;
    int  n_frames     = 0;
    int  cache_offset = -1, cache_n = -1;
    double k_max      = 1.0;
    bool  empty() const { return cmplx.empty(); }
};
// `flat` is the frame-major display buffer (n_frames × n_cols). `phys_len` is the
// physical extent along the cut's spatial axis; if <= 0 the transform is skipped.
void computeKymoSpatialFft( const std::vector<float>& flat, int n_frames, int n_cols,
                            double phys_len, KymoSpatialFft& out );

// --- f-space spectrogram (temporal FFT of each column) ----------------------
struct KymoTemporalFft {
    std::vector<std::complex<float>> cmplx; // half_t × n_cols complex bins
    int  half_t       = 0;
    int  n_cols       = 0;
    int  cache_offset = -1, cache_n = -1;
    double f_max      = 1.0;
    bool  empty() const { return cmplx.empty(); }
};
// `flat` is frame-major (n_frames × n_cols); `times` / `frame_offset` give the
// per-frame simulation times for the mean spacing.
void computeKymoTemporalFft( const std::vector<float>& flat, int n_frames, int n_cols,
                             const std::deque<float>& times, int frame_offset,
                             KymoTemporalFft& out );

// Per-frame argmax position of the displayed component.
struct ArgmaxTrack {
    std::vector<float> x, y; // physical position (um) and time (ps)
    bool empty() const { return x.empty(); }
};
// `flat` is frame-major (n_frames × n_cols); `times`/`frame_offset` index the
// per-frame times; `phys_len` the spatial extent. Frames with < 2 points are skipped.
void argmaxTrack( const std::vector<float>& flat, int n_frames, int n_cols,
                  const std::deque<float>& times, int frame_offset,
                  double phys_len, ArgmaxTrack& out );

} // namespace PHOENIX::Analysis
