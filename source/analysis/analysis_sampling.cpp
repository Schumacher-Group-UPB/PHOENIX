/**
 * @file analysis_sampling.cpp
 * @brief Synchronous sampling of the point, cut and stats channels, with device batch reads and host fallbacks.
 */

#include "analysis/analysis_engine.hpp"

#include <algorithm>
#include <map>
#include <utility>

namespace PHOENIX::Analysis {

bool AnalysisEngine::hostSamplePoint( const std::string& matrix, int col, int row,
                                      bool& is_complex, ScalarComponents& out ) const {
    MatrixSlice m;
    if ( !src_->resolve( matrix, m ) || !m.ok() ) return false;
    is_complex = m.is_complex;
    if ( col < 0 || col >= m.n_c || row < 0 || row >= m.n_r ) return false;
    const size_t idx = (size_t)row * (size_t)m.n_c + (size_t)col;
    if ( idx >= m.n ) return false;
    if ( m.is_complex ) out = decomposeComplex( m.cdata[idx] );
    else                out = decomposeReal( m.rdata[idx] );
    return true;
}

bool AnalysisEngine::hostSampleCut( const CutTrackSpec& spec, bool& is_complex,
                                    std::vector<float>& abs_f, std::vector<float>& re_f,
                                    std::vector<float>& im_f, std::vector<float>& arg_f ) const {
    MatrixSlice m;
    if ( !src_->resolve( spec.matrix, m ) || !m.ok() ) return false;
    is_complex = m.is_complex;
    const int N_c = m.n_c, N_r = m.n_r;
    const int slice_len = ( spec.slice_axis == 0 ) ? N_r : N_c;
    if ( slice_len <= 0 ) return false;
    const int si = spec.slice_index;
    if ( si < 0 || si >= ( spec.slice_axis == 0 ? N_c : N_r ) ) return false;
    abs_f.assign( (size_t)slice_len, 0.0f ); re_f.assign( (size_t)slice_len, 0.0f );
    im_f.assign( (size_t)slice_len, 0.0f );  arg_f.assign( (size_t)slice_len, 0.0f );
    for ( int i = 0; i < slice_len; ++i ) {
        const size_t didx = ( spec.slice_axis == 0 )
            ? (size_t)i * (size_t)N_c + (size_t)si
            : (size_t)si * (size_t)N_c + (size_t)i;
        if ( didx >= m.n ) continue;
        ScalarComponents comp;
        if ( m.is_complex ) comp = decomposeComplex( m.cdata[didx] );
        else                comp = decomposeReal( m.rdata[didx] );
        abs_f[i] = comp.abs; re_f[i] = comp.re; im_f[i] = comp.im; arg_f[i] = comp.arg;
    }
    return true;
}

void AnalysisEngine::samplePoints( double t_ ) {
    if ( !src_ ) return;
    const float t = (float)t_;

    std::map<std::string, std::vector<int>> by_matrix;
    for ( int i = 0; i < (int)points_.size(); ++i ) {
        const PointState& p = points_[(std::size_t)i];
        if ( !p.series.times.empty() && p.series.times.back() == t ) continue;
        by_matrix[p.spec.matrix].push_back( i );
    }

    for ( auto& [matrix, indices] : by_matrix ) {
        std::vector<std::pair<int, int>> coords;
        coords.reserve( indices.size() );
        for ( int i : indices ) coords.emplace_back( points_[(std::size_t)i].spec.col, points_[(std::size_t)i].spec.row );

        bool is_complex = false;
        std::vector<ScalarComponents> sampled;
        const bool device_ok = src_->samplePointsBatch( matrix, coords, is_complex, sampled ) &&
                               sampled.size() == indices.size();

        for ( std::size_t k = 0; k < indices.size(); ++k ) {
            PointState& p = points_[(std::size_t)indices[k]];
            ScalarComponents comp;
            bool point_complex = p.series.is_complex;
            if ( device_ok ) {
                comp          = sampled[k];
                point_complex = is_complex;
            } else if ( !hostSamplePoint( p.spec.matrix, p.spec.col, p.spec.row, point_complex, comp ) ) {
                continue;
            }
            p.series.is_complex = point_complex;
            p.series.push( t, comp );
            ++p.version;

            if ( p.spec.enable_fft ) {
                PointSpectrum spec;
                if ( computePointSpectrum( p.series, p.spec.hist_window, p.cfg, spec ) )
                    p.spectrum = spec;
                if ( !p.spectrum.empty() )
                    p.tracker.update( p.series, p.spectrum, p.cfg );
            }
        }
    }
}

void AnalysisEngine::sampleCuts( double t_ ) {
    if ( !src_ ) return;
    const float t = (float)t_;

    std::map<std::string, std::vector<int>> by_matrix;
    for ( int i = 0; i < (int)cuts_.size(); ++i ) {
        const CutState& c = cuts_[(std::size_t)i];
        if ( !c.series.times.empty() && c.series.times.back() == t ) continue;
        by_matrix[c.spec.matrix].push_back( i );
    }

    for ( auto& [matrix, indices] : by_matrix ) {
        std::vector<std::pair<int, int>> slices;
        slices.reserve( indices.size() );
        for ( int i : indices ) slices.emplace_back( cuts_[(std::size_t)i].spec.slice_axis, cuts_[(std::size_t)i].spec.slice_index );

        bool is_complex = false;
        std::vector<CutSamples> sampled;
        const bool device_ok = src_->sampleCutsBatch( matrix, slices, is_complex, sampled ) &&
                               sampled.size() == indices.size();

        for ( std::size_t k = 0; k < indices.size(); ++k ) {
            CutState& c = cuts_[(std::size_t)indices[k]];
            std::vector<float> abs_f, re_f, im_f, arg_f;
            if ( device_ok ) {
                CutSamples& s = sampled[k];
                abs_f = std::move( s.abs ); re_f = std::move( s.re );
                im_f  = std::move( s.im );  arg_f = std::move( s.arg );
            } else if ( !hostSampleCut( c.spec, is_complex, abs_f, re_f, im_f, arg_f ) ) {
                continue;
            }
            const int slice_len = (int)abs_f.size();
            c.series.slice_len = slice_len;
            if ( slice_len <= 0 ) continue;
            c.series.push( t, std::move( abs_f ), std::move( re_f ),
                           std::move( im_f ), std::move( arg_f ) );
            ++c.version;
        }
    }
}

void AnalysisEngine::sampleStats( double t_ ) {
    if ( !src_ ) return;
    const float t = (float)t_;

    for ( auto& s : stats_ ) {
        if ( ++s.counter < std::max( 1, s.spec.every ) ) continue;
        MatrixStatsFrame f;
        if ( !src_->stats( s.spec.matrix, f ) ) {
            MatrixSlice m;
            if ( !src_->resolve( s.spec.matrix, m ) ) continue;
            if ( !m.ok() ) continue;
            if ( !scanMatrixStats( m.cdata, m.rdata, m.n, f ) ) continue;
        }
        if ( f.valid ) {
            s.series.push( t, f );
            ++s.version;
        }
    }
}

}
