#pragma once

/**
 * @file series.hpp
 * @brief Tracked time-series data structures for PHOENIX::Analysis.
 *
 * GUI-independent: used by the GUI's Time Evolution / Kymograph windows AND by
 * the headless analysis engine. They carry the recorded numeric state (times +
 * component series + config) but no display state (colours, ImGui view state),
 * which lives on the GUI wrappers that embed them.
 */

#include <complex>
#include <cstddef>
#include <deque>
#include <string>
#include <vector>
#include "core/types.hpp"

namespace PHOENIX::Analysis {

/** @brief Trim a deque from the front down to `max_size` (drop oldest first). */
template <typename T>
void trimFront( std::deque<T>& dq, size_t max_size ) {
    while ( dq.size() > max_size ) dq.pop_front();
}

/**
 * @brief Component selection bits — the GUI-independent mirror of Gui::CompBits, so the
 * core never depends on ImGui / plot_controls. Same bit layout.
 */
enum SeriesComp : unsigned {
    SER_ABS  = 1u << 0, ///< |z|.
    SER_ABS2 = 1u << 1, ///< computed from abs (not stored)
    SER_RE   = 1u << 2, ///< real part.
    SER_IM   = 1u << 3, ///< imaginary part.
    SER_ARG  = 1u << 4, ///< phase.
    SER_Z    = 1u << 5, ///< complex-input FFT (re + i·im)
};

/** @brief The recorded scalar components of one complex (or real) sample. */
struct ScalarComponents {
    float abs = 0.f, re = 0.f, im = 0.f, arg = 0.f; ///< |z|, real, imaginary, phase
};

/** @brief Decompose a complex sample into its scalar components. */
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

/** @brief Decompose a real sample into its scalar components. */
inline ScalarComponents decomposeReal( float x ) {
    ScalarComponents c;
    c.abs = x;
    c.re  = x;
    return c;
}

/**
 * @brief One tracked pixel: the recorded |z|/Re/Im/arg time series plus config.
 * No peak-track / scatter state here — that lives in spectral_analysis.hpp.
 */
struct PointSeries {
    std::string matrix;                    ///< matrix name/label (transport-side key)
    int  col = 0, row = 0;                 ///< pixel in the original matrix
    int  max_hist = 1024;                  ///< FIFO capacity
    bool is_complex = true;                ///< matrix holds complex (vs real) values
    unsigned ts_mask  = SER_ABS;           ///< which components are shown
    unsigned fft_mask = SER_ABS;           ///< which components feed the FFT

    std::deque<float> times, values_abs, values_re, values_im, values_arg; ///< parallel sample rings

    /** @brief Whether any sample has been recorded. */
    bool hasData() const { return !times.empty(); }
    /** @brief Number of recorded samples. */
    int  size() const { return (int)times.size(); }

    /** @brief Append one decomposed sample at time @p t. */
    void push( float t, const ScalarComponents& c ) {
        times.push_back( t );
        values_abs.push_back( c.abs );
        values_re.push_back( c.re );
        values_im.push_back( c.im );
        values_arg.push_back( c.arg );
        trim();
    }

    /** @brief Drop oldest samples down to the FIFO capacity. */
    void trim() {
        while ( (int)times.size() > max_hist ) {
            times.pop_front(); values_abs.pop_front(); values_re.pop_front();
            values_im.pop_front(); values_arg.pop_front();
        }
    }

    /** @brief Drop all samples. */
    void clear() {
        times.clear(); values_abs.clear(); values_re.clear();
        values_im.clear(); values_arg.clear();
    }

    /**
     * @brief Last `n` samples of component `comp` (abs2 is computed abs² on the fly).
     * On a real (single) component only re is populated.
     */
    void componentSamples( unsigned comp, int n, std::vector<float>& re_out,
                           std::vector<float>& im_out, bool& complex_input ) const;

    /** @brief Mean sample spacing over the FULL recorded history (ps); 0 when < 2 samples. */
    float meanDt() const;
};

/**
 * @brief One tracked line cut: the recorded space-time (kymograph) frame series.
 * Each frame is an N-point slice of one component. The FFT caches are kept
 * separately (kymograph.hpp) so this stays a pure buffer.
 */
struct CutSeries {
    std::string matrix;          ///< matrix name/label (transport-side key)
    int slice_axis  = 0;   ///< 0 = fixed col (vary row), 1 = fixed row (vary col)
    int slice_index = 0;   ///< column or row index in the original matrix
    int slice_len   = 0;   ///< spatial width of the cut
    int max_hist    = 1024; ///< FIFO capacity

    std::deque<float>              times; ///< per-frame simulation times
    std::deque<std::vector<float>> frames_abs, frames_re, frames_im, frames_arg; ///< per-frame component slices

    /** @brief Whether any frame has been recorded. */
    bool hasData() const { return !times.empty(); }
    /** @brief Number of recorded frames. */
    int  size() const { return (int)times.size(); }

    /** @brief Append one frame's four component slices at time @p t. */
    void push( float t, std::vector<float> abs, std::vector<float> re,
               std::vector<float> im, std::vector<float> arg ) {
        times.push_back( t );
        frames_abs.push_back( std::move( abs ) );
        frames_re.push_back( std::move( re ) );
        frames_im.push_back( std::move( im ) );
        frames_arg.push_back( std::move( arg ) );
        trim();
    }

    /** @brief Drop oldest frames down to the FIFO capacity. */
    void trim() {
        while ( (int)times.size() > max_hist ) {
            times.pop_front(); frames_abs.pop_front(); frames_re.pop_front();
            frames_im.pop_front(); frames_arg.pop_front();
        }
    }

    /** @brief Drop all frames. */
    void clear() {
        times.clear(); frames_abs.clear(); frames_re.clear();
        frames_im.clear(); frames_arg.clear();
    }

    /**
     * @brief Slice of the history a window covers: offset (into times) and the frame count.
     * Returns frame count n and sets `offset`. The caller indexes times[offset + f].
     */
    int windowFrames( int hist_window, int* offset ) const;
};

} // namespace PHOENIX::Analysis
