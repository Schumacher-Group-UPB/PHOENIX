#pragma once

/**
 * @file matrix_source.hpp
 * @brief Transport abstraction that resolves matrix names to host snapshots for the analysis engine.
 */

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "analysis/matrix_stats.hpp"
#include "analysis/series.hpp"
#include "core/types.hpp"

namespace PHOENIX::Analysis {

/**
 * @brief A resolved snapshot of one matrix at a given time. Exactly one of cdata/rdata
 * is non-null.
 */
struct MatrixSlice {
    const Type::complex* cdata = nullptr; ///< complex snapshot (when is_complex)
    const Type::real*    rdata = nullptr; ///< real snapshot (when !is_complex)
    size_t n = 0;               ///< total elements (n_c * n_r)
    int    n_c = 0, n_r = 0;    ///< grid dims
    bool   is_complex = false;  ///< cdata when true, rdata when false
    /**
     * @brief Whether the slice holds a usable snapshot.
     * @return [bool] True when a data pointer is set and all extents are positive.
     */
    bool   ok() const { return ( cdata || rdata ) && n > 0 && n_c > 0 && n_r > 0; }
};

/**
 * @brief The four component vectors of one device-side line read.
 */
struct CutSamples {
    std::vector<float> abs, re, im, arg; ///< parallel component series (slice length)
};

/**
 * @brief Transport abstraction: resolves a matrix name to a host snapshot.
 */
class MatrixSource {
   public:
    /**
     * @brief Virtual destructor.
     */
    virtual ~MatrixSource() = default;
    /**
     * @brief Resolves a matrix name to a host snapshot.
     * @param[in] name [const std::string&] Matrix name as known to the source.
     * @param[in,out] out [MatrixSlice&] Receives the snapshot pointers and shape.
     * @return [bool] True when @p name resolved to a usable snapshot.
     * @note Implementations may require the caller to hold the display lock.
     */
    virtual bool resolve( const std::string& name, MatrixSlice& out ) const = 0;
    /**
     * @brief Optional device-side statistics for @p name.
     * @param[in] name [const std::string&] Matrix name as known to the source.
     * @param[in,out] out [MatrixStatsFrame&] Receives the device-reduced statistics frame.
     * @return [bool] false when the source cannot reduce on device; the caller then scans the
     * host snapshot instead.
     */
    virtual bool stats( const std::string& name, MatrixStatsFrame& out ) const {
        (void)name; (void)out; return false;
    }
    /**
     * @brief Whether stats() can reduce @p name on device.
     * @param[in] name [const std::string&] Matrix name as known to the source.
     * @return [bool] True when stats() can reduce @p name on device.
     */
    virtual bool supportsStats( const std::string& name ) const {
        (void)name; return false;
    }
    /**
     * @brief Optional device-side single-element read for a point track.
     * @param[in] name [const std::string&] Matrix name as known to the source.
     * @param[in] col [int] Column index in the original matrix.
     * @param[in] row [int] Row index in the original matrix.
     * @param[in,out] is_complex [bool&] Receives whether the matrix is complex.
     * @param[in,out] out [ScalarComponents&] Receives the decomposed sample.
     * @return [bool] false when the caller must fall back to the host snapshot.
     */
    virtual bool samplePoint( const std::string& name, int col, int row,
                              bool& is_complex, ScalarComponents& out ) const {
        (void)name; (void)col; (void)row; (void)is_complex; (void)out; return false;
    }
    /**
     * @brief Optional device-side line read for a cut track.
     * @param[in] name [const std::string&] Matrix name as known to the source.
     * @param[in] axis [int] 0 to fix the column and vary the row, 1 to fix the row and vary the column.
     * @param[in] index [int] Column or row index of the slice.
     * @param[in] len [int] Requested slice length; 0 selects the full extent.
     * @param[in,out] is_complex [bool&] Receives whether the matrix is complex.
     * @param[in,out] abs_f [std::vector<float>&] Receives the magnitude samples along the slice.
     * @param[in,out] re_f [std::vector<float>&] Receives the real-part samples along the slice.
     * @param[in,out] im_f [std::vector<float>&] Receives the imaginary-part samples along the slice.
     * @param[in,out] arg_f [std::vector<float>&] Receives the phase samples along the slice.
     * @return [bool] false when the caller must fall back to the host snapshot.
     */
    virtual bool sampleCut( const std::string& name, int axis, int index, int len,
                            bool& is_complex, std::vector<float>& abs_f, std::vector<float>& re_f,
                            std::vector<float>& im_f, std::vector<float>& arg_f ) const {
        (void)name; (void)axis; (void)index; (void)len; (void)is_complex;
        (void)abs_f; (void)re_f; (void)im_f; (void)arg_f; return false;
    }
    /**
     * @brief Batched device point read: every coordinate of one matrix in one round trip.
     * @param[in] name [const std::string&] Matrix name as known to the source.
     * @param[in] coords [const std::vector<std::pair<int, int>>&] (col, row) pixel coordinates, one per requested sample.
     * @param[in,out] is_complex [bool&] Receives whether the matrix is complex.
     * @param[in,out] out [std::vector<ScalarComponents>&] One decomposed sample per coordinate, in input order.
     * @return [bool] True when every coordinate was read; false when the caller must fall back per point.
     * @note The default loops samplePoint(); a false return makes the caller fall back per point.
     */
    virtual bool samplePointsBatch( const std::string& name,
                                    const std::vector<std::pair<int, int>>& coords,
                                    bool& is_complex, std::vector<ScalarComponents>& out ) const {
        out.resize( coords.size() );
        for ( std::size_t i = 0; i < coords.size(); ++i ) {
            ScalarComponents c;
            bool ic = false;
            if ( !samplePoint( name, coords[i].first, coords[i].second, ic, c ) ) return false;
            out[i] = c;
            is_complex = ic;
        }
        return true;
    }
    /**
     * @brief Batched device line read: every slice of one matrix in one round trip.
     * @param[in] name [const std::string&] Matrix name as known to the source.
     * @param[in] slices [const std::vector<std::pair<int, int>>&] (axis, index) pairs, one per requested slice.
     * @param[in,out] is_complex [bool&] Receives whether the matrix is complex.
     * @param[in,out] out [std::vector<CutSamples>&] One CutSamples per slice, in input order.
     * @return [bool] True when every slice was read; false when the caller must fall back per slice.
     * @note The default loops sampleCut().
     */
    virtual bool sampleCutsBatch( const std::string& name,
                                  const std::vector<std::pair<int, int>>& slices,
                                  bool& is_complex, std::vector<CutSamples>& out ) const {
        out.resize( slices.size() );
        for ( std::size_t i = 0; i < slices.size(); ++i ) {
            CutSamples s;
            bool ic = false;
            if ( !sampleCut( name, slices[i].first, slices[i].second, 0, ic, s.abs, s.re, s.im, s.arg ) ) return false;
            out[i] = std::move( s );
            is_complex = ic;
        }
        return true;
    }
    /**
     * @brief Physical extent along the columns, in the matrix's length unit.
     * @return [double] Extent along the columns.
     */
    virtual double physLenX() const = 0;
    /**
     * @brief Physical extent along the rows, in the matrix's length unit.
     * @return [double] Extent along the rows.
     */
    virtual double physLenY() const = 0;
    /**
     * @brief Whether the grid wraps around along x, for the observable derivatives.
     * @return [bool] True for a periodic x axis; false by default.
     */
    virtual bool periodicX() const { return false; }
    /**
     * @brief Whether the grid wraps around along y, for the observable derivatives.
     * @return [bool] True for a periodic y axis; false by default.
     */
    virtual bool periodicY() const { return false; }
};

}
