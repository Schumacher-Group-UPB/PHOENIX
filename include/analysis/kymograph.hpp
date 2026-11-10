#pragma once

/**
 * @file kymograph.hpp
 * @brief Kymograph (space-time) transforms over recorded cut frames.
 *
 * Owns the k-space and f-space spectrograms and the per-frame argmax track; it
 * holds no display state.
 */

#include <complex>
#include <deque>
#include <vector>
#include "analysis/series.hpp"

namespace PHOENIX::Analysis {

/**
 * @brief Which recorded component a kymograph display/transform reads.
 */
enum class CutComp : int {
    Abs = 0, ///< |z|.
    Abs2,    ///< |z|².
    Re,      ///< real part.
    Im,      ///< imaginary part.
    Arg,     ///< phase.
};

/**
 * @brief Frame deque of @p c that holds @p comp.
 * @param[in] c [const CutSeries&] TODO
 * @param[in] comp [CutComp] TODO
 * @param[out] do_abs2 [bool*] Set for @c CutComp::Abs2, which is squared by the caller.
 * @return [const std::deque<std::vector<float>>*] TODO
 */
const std::deque<std::vector<float>>* cutComponent( const CutSeries& c, CutComp comp, bool* do_abs2 );

/**
 * @brief Copies the trailing @p hist_window frames of @p c into a frame-major display buffer.
 * @param[in] c [const CutSeries&] TODO
 * @param[in] hist_window [int] TODO
 * @param[in] comp [CutComp] TODO
 * @param[out] n_frames [int*] Dimensions of the buffer; @p frame_offset indexes CutSeries::times.
 * @param[out] n_cols [int*] Dimensions of the buffer; @p frame_offset indexes CutSeries::times.
 * @param[in,out] frame_offset [int*] TODO
 * @return [std::vector<float>] TODO
 */
std::vector<float> cutDisplay( const CutSeries& c, int hist_window, CutComp comp,
                               int* n_frames, int* n_cols, int* frame_offset );

/**
 * @brief Half-cosine taper applied to sample @p i of @p n before each FFT.
 * @param[in] i [int] TODO
 * @param[in] n [int] TODO
 * @return [float] TODO
 */
float hannCoeff( int i, int n );

/**
 * @brief k-space kymograph (spatial FFT of each frame).
 */
struct KymoSpatialFft {
    std::vector<std::complex<float>> cmplx; ///< n_frames × half_s complex bins
    int  half_s       = 0;  ///< number of frequency bins per frame
    int  n_frames     = 0;  ///< number of frames transformed
    int  cache_offset = -1, cache_n = -1; ///< frame window this cache covers
    double k_max      = 1.0; ///< maximum spatial frequency (1/length unit)
    /**
     * @brief Whether the cache holds no bins.
     * @return [bool] TODO
     */
    bool  empty() const { return cmplx.empty(); }
};
/**
 * @brief Spatial FFT of each frame; @p phys_len is the cut's physical extent.
 * Each row is Hann-windowed and zero-padded to the next power of two, and the
 * bins are scaled by 1/n_cols so amplitudes are comparable across cut widths.
 * @param[in] flat [const std::vector<float>&] TODO
 * @param[in] n_frames [int] TODO
 * @param[in] n_cols [int] TODO
 * @param[in] phys_len [double] TODO
 * @param[in,out] out [KymoSpatialFft&] TODO
 * @note Nothing is transformed when @p phys_len <= 0.
 */
void computeKymoSpatialFft( const std::vector<float>& flat, int n_frames, int n_cols,
                            double phys_len, KymoSpatialFft& out );

/**
 * @brief f-space spectrogram (temporal FFT of each column).
 */
struct KymoTemporalFft {
    std::vector<std::complex<float>> cmplx; ///< half_t × n_cols complex bins
    int  half_t       = 0;  ///< number of frequency bins per column
    int  n_cols       = 0;  ///< number of columns transformed
    int  cache_offset = -1, cache_n = -1; ///< frame window this cache covers
    double f_max      = 1.0; ///< maximum temporal frequency (1/time unit)
    /**
     * @brief Whether the cache holds no bins.
     * @return [bool] TODO
     */
    bool  empty() const { return cmplx.empty(); }
};
/**
 * @brief Temporal FFT of each column, using the frame spacing from @p times.
 * Columns are Hann-windowed and zero-padded to the next power of two; the output
 * index is frequency-major, and bins are scaled by 1/n_frames.
 * @param[in] flat [const std::vector<float>&] TODO
 * @param[in] n_frames [int] TODO
 * @param[in] n_cols [int] TODO
 * @param[in] times [const std::deque<float>&] TODO
 * @param[in] frame_offset [int] TODO
 * @param[in,out] out [KymoTemporalFft&] TODO
 */
void computeKymoTemporalFft( const std::vector<float>& flat, int n_frames, int n_cols,
                             const std::deque<float>& times, int frame_offset,
                             KymoTemporalFft& out );

/**
 * @brief Per-frame argmax position of the displayed component.
 */
struct ArgmaxTrack {
    std::vector<float> x, y; ///< physical position (um) and time (ps)
    /**
     * @brief Whether the track holds no samples.
     * @return [bool] TODO
     */
    bool empty() const { return x.empty(); }
};
/**
 * @brief Locates the peak column of each frame and maps it to position and time.
 * @param[in] flat [const std::vector<float>&] TODO
 * @param[in] n_frames [int] TODO
 * @param[in] n_cols [int] TODO
 * @param[in] times [const std::deque<float>&] TODO
 * @param[in] frame_offset [int] TODO
 * @param[in] phys_len [double] TODO
 * @param[in,out] out [ArgmaxTrack&] TODO
 * @note Frames with fewer than 2 points are skipped.
 * @note Nothing is produced when @p phys_len is not positive.
 */
void argmaxTrack( const std::vector<float>& flat, int n_frames, int n_cols,
                  const std::deque<float>& times, int frame_offset,
                  double phys_len, ArgmaxTrack& out );

}
