#pragma once

/**
 * @file series.hpp
 * @brief Recorded time-series buffers for tracked pixels and line cuts.
 */

#include <complex>
#include <cstddef>
#include <deque>
#include <string>
#include <vector>
#include "core/types.hpp"

namespace PHOENIX::Analysis {

template <typename T>
/**
 * @brief Trims @p dq from the front down to @p max_size, dropping the oldest first.
 * @tparam T Element type of the deque.
 * @param[in,out] dq [std::deque<T>&] Deque trimmed in place.
 * @param[in] max_size [size_t] Maximum number of elements to keep.
 */
void trimFront( std::deque<T>& dq, size_t max_size ) {
    while ( dq.size() > max_size ) dq.pop_front();
}

/**
 * @brief Component selection bits, with the same layout as Gui::CompBits.
 * @note The two definitions must stay in sync so masks can cross the GUI boundary.
 */
enum SeriesComp : unsigned {
    SER_ABS  = 1u << 0, ///< |z|.
    SER_ABS2 = 1u << 1, ///< computed from abs (not stored)
    SER_RE   = 1u << 2, ///< real part.
    SER_IM   = 1u << 3, ///< imaginary part.
    SER_ARG  = 1u << 4, ///< phase.
    SER_Z    = 1u << 5, ///< complex-input FFT (re + i·im)
};

/**
 * @brief The recorded scalar components of one complex (or real) sample.
 */
struct ScalarComponents {
    float abs = 0.f, re = 0.f, im = 0.f, arg = 0.f; ///< |z|, real, imaginary, phase
};

/**
 * @brief Decompose a complex sample into its scalar components.
 * @param[in] z [const Type::complex&] Complex sample.
 * @return [ScalarComponents] abs, re, im and arg of @p z; arg in radians.
 */
inline ScalarComponents decomposeComplex( const Type::complex& z ) {
    const float re = (float)Math::real( z );
    const float im = (float)Math::imag( z );
    ScalarComponents c;
    c.abs = (float)Math::sqrt( Math::abs2( z ) );
    c.re  = re;
    c.im  = im;
    c.arg = (float)Math::arg( z );
    return c;
}

/**
 * @brief Decompose a real sample into its scalar components.
 * @param[in] x [float] Real sample.
 * @return [ScalarComponents] abs and re equal to @p x, im and arg zero.
 */
inline ScalarComponents decomposeReal( float x ) {
    ScalarComponents c;
    c.abs = x;
    c.re  = x;
    return c;
}

/**
 * @brief One tracked pixel: its recorded component series plus capture config.
 */
struct PointSeries {
    std::string matrix;                    ///< matrix name/label (transport-side key)
    int  col = 0, row = 0;                 ///< pixel in the original matrix
    int  max_hist = 1024;                  ///< FIFO capacity
    bool is_complex = true;                ///< matrix holds complex (vs real) values
    unsigned ts_mask  = SER_ABS;           ///< which components are shown
    unsigned fft_mask = SER_ABS;           ///< which components feed the FFT

    std::deque<float> times, values_abs, values_re, values_im, values_arg; ///< parallel sample rings

    /**
     * @brief Whether any sample has been recorded.
     * @return [bool] True when at least one sample is stored.
     */
    bool hasData() const { return !times.empty(); }
    /**
     * @brief Number of recorded samples.
     * @return [int] Count of stored samples.
     */
    int  size() const { return (int)times.size(); }

    /**
     * @brief Append one decomposed sample at time @p t.
     * @param[in] t [float] Sample time (ps).
     * @param[in] c [const ScalarComponents&] Components appended to the matching value rings.
     */
    void push( float t, const ScalarComponents& c ) {
        times.push_back( t );
        values_abs.push_back( c.abs );
        values_re.push_back( c.re );
        values_im.push_back( c.im );
        values_arg.push_back( c.arg );
        trim();
    }

    /**
     * @brief Drop oldest samples down to the FIFO capacity.
     */
    void trim() {
        while ( (int)times.size() > max_hist ) {
            times.pop_front(); values_abs.pop_front(); values_re.pop_front();
            values_im.pop_front(); values_arg.pop_front();
        }
    }

    /**
     * @brief Drop all samples.
     */
    void clear() {
        times.clear(); values_abs.clear(); values_re.clear();
        values_im.clear(); values_arg.clear();
    }

    /**
     * @brief Last @p n samples of component @p comp into @p re_out and @p im_out.
     * @param[in] comp [unsigned] Component selector (one SeriesComp bit).
     * @param[in] n [int] Number of most recent samples wanted; clamped to [1, size()].
     * @param[out] re_out [std::vector<float>&] Receives the real part (or the selected real component); cleared first.
     * @param[out] im_out [std::vector<float>&] Receives the imaginary part for @c SER_Z; cleared and left empty otherwise.
     * @param[out] complex_input [bool&] Set true only for @c SER_Z.
     * @note Abs2 is computed from abs on the fly; on real input only @p re_out is populated.
     * @note An unrecognised component mask falls back to @c SER_ABS.
     */
    void componentSamples( unsigned comp, int n, std::vector<float>& re_out,
                           std::vector<float>& im_out, bool& complex_input ) const;

    /**
     * @brief Mean sample spacing over the whole history in ps; 0 with fewer than 2 samples.
     * @return [float] Zero when fewer than two samples exist.
     */
    float meanDt() const;
};

/**
 * @brief One tracked line cut: the recorded space-time frames, one N-point slice each.
 */
struct CutSeries {
    std::string matrix;          ///< matrix name/label (transport-side key)
    int slice_axis  = 0;   ///< 0 = fixed col (vary row), 1 = fixed row (vary col)
    int slice_index = 0;   ///< column or row index in the original matrix
    int slice_len   = 0;   ///< spatial width of the cut
    int max_hist    = 1024; ///< FIFO capacity

    std::deque<float>              times; ///< per-frame simulation times
    std::deque<std::vector<float>> frames_abs, frames_re, frames_im, frames_arg; ///< per-frame component slices

    /**
     * @brief Whether any frame has been recorded.
     * @return [bool] True when at least one frame is stored.
     */
    bool hasData() const { return !times.empty(); }
    /**
     * @brief Number of recorded frames.
     * @return [int] Count of stored frames.
     */
    int  size() const { return (int)times.size(); }

    /**
     * @brief Append one frame's four component slices at time @p t.
     * @param[in] t [float] Frame time (ps).
     * @param[in] abs [std::vector<float>] Slice of |z| along the cut.
     * @param[in] re [std::vector<float>] Slice of the real part.
     * @param[in] im [std::vector<float>] Slice of the imaginary part.
     * @param[in] arg [std::vector<float>] Slice of the phase.
     */
    void push( float t, std::vector<float> abs, std::vector<float> re,
               std::vector<float> im, std::vector<float> arg ) {
        times.push_back( t );
        frames_abs.push_back( std::move( abs ) );
        frames_re.push_back( std::move( re ) );
        frames_im.push_back( std::move( im ) );
        frames_arg.push_back( std::move( arg ) );
        trim();
    }

    /**
     * @brief Drop oldest frames down to the FIFO capacity.
     */
    void trim() {
        while ( (int)times.size() > max_hist ) {
            times.pop_front(); frames_abs.pop_front(); frames_re.pop_front();
            frames_im.pop_front(); frames_arg.pop_front();
        }
    }

    /**
     * @brief Drop all frames.
     */
    void clear() {
        times.clear(); frames_abs.clear(); frames_re.clear();
        frames_im.clear(); frames_arg.clear();
    }

    /**
     * @brief Number of frames a window covers, storing its offset into times in @p offset.
     * @param[in] hist_window [int] Requested window length in frames; clamped to size().
     * @param[in,out] offset [int*] Receives the index of the first frame in the window.
     * @return [int] Number of frames in the window, min(@p hist_window, size()).
     */
    int windowFrames( int hist_window, int* offset ) const;
};

}
