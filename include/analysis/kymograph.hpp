#pragma once

/**
 * @file kymograph.hpp
 * @brief Kymograph (space-time) analysis for PHOENIX::Analysis.
 *
 * The k-space (spatial FFT per frame) and f-space (temporal FFT per column)
 * transforms and the per-frame argmax position track. GUI-independent: no ImGui,
 * no colormap, no display state. Operates on the plain frame buffers of
 * analysis/CutSeries.
 */

#include <complex>
#include <deque>
#include <vector>
#include "analysis/series.hpp"

namespace PHOENIX::Analysis {

/** @brief Which recorded component a kymograph display/transform reads. */
enum class CutComp : int {
    Abs = 0, ///< |z|.
    Abs2,    ///< |z|².
    Re,      ///< real part.
    Im,      ///< imaginary part.
    Arg,     ///< phase.
};

/**
 * @brief CutComp -> the matching frame deque of a CutSeries. `do_abs2` is set when the
 * selected component demands |z|² be applied (Abs2).
 */
const std::deque<std::vector<float>>* cutComponent( const CutSeries& c, CutComp comp, bool* do_abs2 );

/**
 * @brief Extract the displayed 2D buffer (frame-major: out[r*n_cols + c]) of a cut over
 * the trailing `hist_window` frames, applying the selected component. Sets
 * n_frames / n_cols / frame_offset (index into CutSeries::times).
 */
std::vector<float> cutDisplay( const CutSeries& c, int hist_window, CutComp comp,
                               int* n_frames, int* n_cols, int* frame_offset );

/** @brief Hann window coefficient for sample i of n (the same window computeSpectrum uses). */
float hannCoeff( int i, int n );

/** @brief k-space kymograph (spatial FFT of each frame). */
struct KymoSpatialFft {
    std::vector<std::complex<float>> cmplx; ///< n_frames × half_s complex bins
    int  half_s       = 0;  ///< number of frequency bins per frame
    int  n_frames     = 0;  ///< number of frames transformed
    int  cache_offset = -1, cache_n = -1; ///< frame window this cache covers
    double k_max      = 1.0; ///< maximum spatial frequency (1/length unit)
    /** @brief Whether the cache holds no bins. */
    bool  empty() const { return cmplx.empty(); }
};
/**
 * @brief `flat` is the frame-major display buffer (n_frames × n_cols). `phys_len` is the
 * physical extent along the cut's spatial axis; if <= 0 the transform is skipped.
 */
void computeKymoSpatialFft( const std::vector<float>& flat, int n_frames, int n_cols,
                            double phys_len, KymoSpatialFft& out );

/** @brief f-space spectrogram (temporal FFT of each column). */
struct KymoTemporalFft {
    std::vector<std::complex<float>> cmplx; ///< half_t × n_cols complex bins
    int  half_t       = 0;  ///< number of frequency bins per column
    int  n_cols       = 0;  ///< number of columns transformed
    int  cache_offset = -1, cache_n = -1; ///< frame window this cache covers
    double f_max      = 1.0; ///< maximum temporal frequency (1/time unit)
    /** @brief Whether the cache holds no bins. */
    bool  empty() const { return cmplx.empty(); }
};
/**
 * @brief `flat` is frame-major (n_frames × n_cols); `times` / `frame_offset` give the
 * per-frame simulation times for the mean spacing.
 */
void computeKymoTemporalFft( const std::vector<float>& flat, int n_frames, int n_cols,
                             const std::deque<float>& times, int frame_offset,
                             KymoTemporalFft& out );

/** @brief Per-frame argmax position of the displayed component. */
struct ArgmaxTrack {
    std::vector<float> x, y; ///< physical position (um) and time (ps)
    /** @brief Whether the track holds no samples. */
    bool empty() const { return x.empty(); }
};
/**
 * @brief `flat` is frame-major (n_frames × n_cols); `times`/`frame_offset` index the
 * per-frame times; `phys_len` the spatial extent. Frames with < 2 points are skipped.
 */
void argmaxTrack( const std::vector<float>& flat, int n_frames, int n_cols,
                  const std::deque<float>& times, int frame_offset,
                  double phys_len, ArgmaxTrack& out );

} // namespace PHOENIX::Analysis
