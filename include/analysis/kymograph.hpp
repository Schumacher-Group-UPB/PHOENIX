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
 * @param[in] c [const CutSeries&] Recorded cut whose frames are read.
 * @param[in] comp [CutComp] Component to select; Abs2 selects the abs frames.
 * @param[out] do_abs2 [bool*] Set for @c CutComp::Abs2, which is squared by the caller.
 * @return [const std::deque<std::vector<float>>*] Pointer into @p c (never null); the abs frames for any component other than Re, Im and Arg.
 */
const std::deque<std::vector<float>>* cutComponent( const CutSeries& c, CutComp comp, bool* do_abs2 );

/**
 * @brief Copies the trailing @p hist_window frames of @p c into a frame-major display buffer.
 * @param[in] c [const CutSeries&] Recorded cut whose frames are read.
 * @param[in] hist_window [int] Maximum number of trailing frames to take.
 * @param[in] comp [CutComp] Component to extract; Abs2 is squared during the copy.
 * @param[out] n_frames [int*] Dimensions of the buffer; @p frame_offset indexes CutSeries::times.
 * @param[out] n_cols [int*] Dimensions of the buffer; @p frame_offset indexes CutSeries::times.
 * @param[out] frame_offset [int*] Receives the index into CutSeries::times of the first copied frame.
 * @return [std::vector<float>] Row-major n_frames x n_cols values; rows shorter than the slice length are zero-padded.
 */
std::vector<float> cutDisplay( const CutSeries& c, int hist_window, CutComp comp,
                               int* n_frames, int* n_cols, int* frame_offset );

/**
 * @brief Half-cosine taper applied to sample @p i of @p n before each FFT.
 * @param[in] i [int] Sample index in [0, @p n).
 * @param[in] n [int] Window length; must be greater than 1.
 * @return [float] Window weight in [0, 1], zero at both ends.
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
     * @return [bool] True when no bins are stored.
     */
    bool  empty() const { return cmplx.empty(); }
};
/**
 * @brief Spatial FFT of each frame; @p phys_len is the cut's physical extent.
 * Each row is Hann-windowed and zero-padded to the next power of two, and the
 * bins are scaled by 1/n_cols so amplitudes are comparable across cut widths.
 * @param[in] flat [const std::vector<float>&] Frame-major display buffer of n_frames x n_cols samples.
 * @param[in] n_frames [int] Number of rows (frames) in @p flat.
 * @param[in] n_cols [int] Number of columns (cut points) in @p flat; fewer than 4 transforms nothing.
 * @param[in] phys_len [double] Physical length of the cut (um).
 * @param[out] out [KymoSpatialFft&] Receives the result; reset to an empty state first.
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
     * @return [bool] True when no bins are stored.
     */
    bool  empty() const { return cmplx.empty(); }
};
/**
 * @brief Temporal FFT of each column, using the frame spacing from @p times.
 * Columns are Hann-windowed and zero-padded to the next power of two; the output
 * index is frequency-major, and bins are scaled by 1/n_frames.
 * @param[in] flat [const std::vector<float>&] Frame-major display buffer of n_frames x n_cols samples.
 * @param[in] n_frames [int] Number of rows (frames) in @p flat; fewer than 4 transforms nothing.
 * @param[in] n_cols [int] Number of columns (cut points) in @p flat.
 * @param[in] times [const std::deque<float>&] Per-frame simulation times (ps).
 * @param[in] frame_offset [int] Index into @p times of the first frame in @p flat.
 * @param[out] out [KymoTemporalFft&] Receives the result; reset to an empty state first.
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
     * @return [bool] True when no bins are stored.
     */
    bool empty() const { return x.empty(); }
};
/**
 * @brief Locates the peak column of each frame and maps it to position and time.
 * @param[in] flat [const std::vector<float>&] Frame-major display buffer of n_frames x n_cols samples.
 * @param[in] n_frames [int] Number of rows (frames) in @p flat.
 * @param[in] n_cols [int] Number of columns (cut points) in @p flat.
 * @param[in] times [const std::deque<float>&] Per-frame simulation times (ps).
 * @param[in] frame_offset [int] Index into @p times of the first frame in @p flat.
 * @param[in] phys_len [double] Physical length of the cut (um); the nodes span [-phys_len/2, +phys_len/2] with the solver spacing phys_len / (n_cols - 1).
 * @param[out] out [ArgmaxTrack&] Receives one position and one time per frame; reset to an empty state first.
 * @note Frames with fewer than 2 points are skipped.
 * @note Nothing is produced when @p phys_len is not positive.
 */
void argmaxTrack( const std::vector<float>& flat, int n_frames, int n_cols,
                  const std::deque<float>& times, int frame_offset,
                  double phys_len, ArgmaxTrack& out );

}
