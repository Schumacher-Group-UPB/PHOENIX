/**
 * @file analysis_compute.cpp
 * @brief Off-thread batch pipeline of the analysis engine: the observable, topology and mode
 * passes over an owned snapshot, and the commit of their results.
 */

#include "analysis/analysis_engine.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <utility>

#include "system/definition/active_system.hpp"

namespace PHOENIX::Analysis {

namespace {

/**
 * @brief Expression context over the slices resolved for one observable.
 * The accessors walk a small slice vector rather than a name-keyed map: the
 * evaluator calls matrixValue() per cell, so a map lookup would add a string
 * compare to the inner loop.
 */
struct SnapshotSliceCtx final : public ObservableContext {
    const std::vector<std::pair<std::string, MatrixSlice>>* slices  = nullptr; ///< Slices resolved for the observable, as (name, slice) pairs.
    const std::map<std::string, double>*                    scalars = nullptr; ///< Scalar values resolved for the observable, by name.

    /**
     * @brief Tells whether an identifier names a matrix.
     * @param[in] n [const std::string&] Identifier from the expression.
     * @return [bool] True when a resolved slice carries the name or the active system declares such a matrix.
     */
    bool isMatrix( const std::string& n ) const override {
        for ( const auto& s : *slices )
            if ( s.first == n ) return true;
        return PHOENIX::System::activeDocument().findMatrix( n ) >= 0;
    }
    /**
     * @brief Reads one cell of a resolved slice.
     * @param[in] n [const std::string&] Matrix name.
     * @param[in] c [int] Column index.
     * @param[in] r [int] Row index.
     * @return [std::complex<double>] The cell value, or zero for an unknown matrix or an out-of-range cell.
     */
    std::complex<double> matrixValue( const std::string& n, int c, int r ) const override {
        for ( const auto& s : *slices ) {
            if ( s.first != n ) continue;
            const MatrixSlice& m = s.second;
            if ( c < 0 || r < 0 || c >= m.n_c || r >= m.n_r ) return {};
            const std::size_t idx = (std::size_t)r * (std::size_t)m.n_c + (std::size_t)c;
            if ( idx >= m.n ) return {};
            return m.is_complex ? std::complex<double>( m.cdata[idx] )
                                : std::complex<double>( (double)m.rdata[idx], 0.0 );
        }
        return {};
    }
    /**
     * @brief Reads one resolved scalar.
     * @param[in] n [const std::string&] Scalar name.
     * @return [double] The scalar value, or zero when it was not resolved.
     */
    double scalarValue( const std::string& n ) const override {
        auto it = scalars->find( n );
        return it == scalars->end() ? 0.0 : it->second;
    }
};

}

void AnalysisEngine::compute( AnalysisBatch& batch ) const {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    computeObservables( batch );
    computeTopologies( batch );
    computeModes( batch );
}

void AnalysisEngine::computeObservables( AnalysisBatch& batch ) const {
    for ( int i : batch.observables_due ) {
        if ( i < 0 || i >= (int)observables_.size() ) continue;
        const ObservableState& o = observables_[(std::size_t)i];
        if ( !o.expr.valid() ) continue;

        std::vector<std::pair<std::string, MatrixSlice>> slices;
        bool ok = true;
        for ( const std::string& name : o.expr.identifiers() ) {
            if ( PHOENIX::System::activeDocument().findMatrix( name ) < 0 ) continue;
            auto it = batch.snapshot.matrices.find( name );
            if ( it == batch.snapshot.matrices.end() || it->second.empty() ) { ok = false; break; }
            MatrixSlice s;
            s.is_complex = it->second.complex;
            s.n_c        = (int)it->second.cols;
            s.n_r        = (int)it->second.rows;
            s.n          = (std::size_t)( s.n_c * s.n_r );
            if ( s.is_complex ) s.cdata = it->second.cdata.data();
            else                s.rdata = it->second.rdata.data();
            slices.emplace_back( name, s );
        }
        if ( !ok || slices.empty() ) continue;

        const int N_c = slices.front().second.n_c;
        const int N_r = slices.front().second.n_r;
        if ( N_c <= 0 || N_r <= 0 ) continue;
        const double dx = ( Lx_ > 0.0 ? Lx_ : (double)N_c ) / N_c;
        const double dy = ( Ly_ > 0.0 ? Ly_ : (double)N_r ) / N_r;

        SnapshotSliceCtx ctx;
        ctx.slices  = &slices;
        ctx.scalars = &batch.snapshot.scalars;

        double acc = 0.0, best = 0.0, worst = 0.0;
        bool   first = true;
        std::size_t count = 0;
        for ( int row = 0; row < N_r; ++row ) {
            const double y = -Ly_ / 2.0 + ( row + 0.5 ) * dy;
            for ( int col = 0; col < N_c; ++col ) {
                const double x = -Lx_ / 2.0 + ( col + 0.5 ) * dx;
                const std::complex<double> v = o.expr.eval( ctx, col, row, x, y );
                double rv = std::real( v );
                if ( o.spec.reducer == "absmax" ) rv = std::abs( v );
                if ( first ) { best = worst = rv; first = false; }
                else { best = std::max( best, rv ); worst = std::min( worst, rv ); }
                acc += rv;
                ++count;
            }
        }
        double value = 0.0;
        if ( o.spec.reducer == "sum" )       value = acc;
        else if ( o.spec.reducer == "mean" ) value = count ? acc / (double)count : 0.0;
        else if ( o.spec.reducer == "max" )  value = best;
        else if ( o.spec.reducer == "min" )  value = worst;
        else if ( o.spec.reducer == "absmax" ) value = best;

        batch.observables.push_back( { i, value } );
    }
}

void AnalysisEngine::computeTopologies( AnalysisBatch& batch ) const {
    for ( int i : batch.topologies_due ) {
        if ( i < 0 || i >= (int)topologies_.size() ) continue;
        const TopologyState& s = topologies_[(std::size_t)i];
        auto it = batch.snapshot.matrices.find( s.spec.matrix );
        if ( it == batch.snapshot.matrices.end() || !it->second.complex ) continue;
        const PHOENIX::Output::MatrixData& m = it->second;
        const int N_c = (int)m.cols, N_r = (int)m.rows;
        if ( N_c <= 1 || N_r <= 1 ) continue;

        const double Lx = Lx_ > 0.0 ? Lx_ : (double)N_c;
        const double Ly = Ly_ > 0.0 ? Ly_ : (double)N_r;
        const double dx = Lx / N_c, dy = Ly / N_r;

        const std::string comp = s.spec.comp.empty() ? std::string( "complex" ) : s.spec.comp;
        std::vector<Type::complex> transformed;
        const Type::complex*      data      = m.cdata.data();
        double                    threshold = s.spec.threshold;
        if ( comp != "complex" && comp != "cplx" ) {
            transformed.resize( m.elements() );
            for ( std::size_t k = 0; k < m.cdata.size(); ++k ) {
                const Type::complex z   = m.cdata[k];
                const double        mag = std::abs( z );
                if ( comp == "abs" || comp == "amplitude" ) {
                    transformed[k] = z;
                } else if ( comp == "abs2" || comp == "intensity" ) {
                    transformed[k] = z * mag;
                } else if ( comp == "arg" || comp == "phase" ) {
                    transformed[k] = ( mag > 0.0 ) ? Type::complex{ z / mag } : Type::complex{ 0.0, 0.0 };
                    threshold      = 0.0;
                } else if ( comp == "re" || comp == "real" ) {
                    transformed[k] = Type::complex{ z.real(), 0.0 };
                } else if ( comp == "im" || comp == "imag" ) {
                    transformed[k] = Type::complex{ 0.0, z.imag() };
                } else {
                    transformed[k] = z;
                }
            }
            data = transformed.data();
        }

        TopologyField f;
        f.data = data;
        f.n_c  = N_c;
        f.n_r  = N_r;
        f.x0   = -Lx / 2.0 + 0.5 * dx;
        f.y0   = -Ly / 2.0 + 0.5 * dy;
        f.dx   = dx;
        f.dy   = dy;

        std::vector<Vortex> found = findVortices( f, s.spec.min_radius, threshold, s.spec.min_dip,
                                                  s.spec.core_local_min, s.spec.min_size );

        const bool   region = ( s.spec.radius > 0.0 );
        const double r2     = region ? s.spec.radius * s.spec.radius : 0.0;
        std::vector<Vortex> kept;
        for ( const Vortex& v : found ) {
            if ( region ) {
                const double ddx = v.x - s.spec.center_x, ddy = v.y - s.spec.center_y;
                if ( ddx * ddx + ddy * ddy > r2 ) continue;
            }
            kept.push_back( v );
        }
        const double loop_r = region ? s.spec.radius : 0.45 * std::min( Lx, Ly );
        const double wind   = (double)windingNumber( f, s.spec.center_x, s.spec.center_y, loop_r );

        AnalysisBatch::TopologyResult r;
        r.index   = i;
        r.winding = wind;
        r.tol     = 4.0 * std::max( std::abs( dx ), std::abs( dy ) );
        r.kept    = std::move( kept );
        batch.topologies.push_back( std::move( r ) );
    }
}

void AnalysisEngine::computeModes( AnalysisBatch& batch ) const {
    for ( int i : batch.modes_due ) {
        if ( i < 0 || i >= (int)modes_.size() ) continue;
        const ModeState& md = modes_[(std::size_t)i];
        if ( !md.has_reference || md.ref_cols == 0 || md.ref_rows == 0 ) continue;
        auto it = batch.snapshot.matrices.find( md.spec.matrix );
        if ( it == batch.snapshot.matrices.end() ) continue;
        const PHOENIX::Output::MatrixData& m = it->second;
        const int N_c = (int)m.cols, N_r = (int)m.rows;
        if ( N_c <= 0 || N_r <= 0 ) continue;

        enum class ModeComp { Complex, Abs, Abs2, Re, Im };
        const std::string& comp_tok = md.spec.comp;
        const ModeComp mode_comp =
              ( comp_tok == "abs" )                     ? ModeComp::Abs
            : ( comp_tok == "abs2" )                    ? ModeComp::Abs2
            : ( comp_tok == "re" || comp_tok == "real" ) ? ModeComp::Re
            : ( comp_tok == "im" || comp_tok == "imag" ) ? ModeComp::Im
                                                        : ModeComp::Complex;

        std::complex<double> overlap( 0.0, 0.0 );
        double self_norm = 0.0, ref_norm = 0.0;
        for ( int row = 0; row < N_r; ++row ) {
            const std::size_t rr = (std::size_t)( (long long)row * (long long)md.ref_rows / N_r );
            for ( int col = 0; col < N_c; ++col ) {
                const std::size_t rc = (std::size_t)( (long long)col * (long long)md.ref_cols / N_c );
                const std::size_t ridx = (std::min)( rr, md.ref_rows - 1 ) * md.ref_cols
                                       + (std::min)( rc, md.ref_cols - 1 );
                std::complex<double> rv{ 0.0, 0.0 };
                if ( md.ref_complex && ridx < md.ref_c.size() ) rv = std::complex<double>( md.ref_c[ridx] );
                else if ( !md.ref_complex && ridx < md.ref_r.size() ) rv = std::complex<double>( (double)md.ref_r[ridx], 0.0 );

                const std::size_t idx = (std::size_t)row * (std::size_t)N_c + (std::size_t)col;
                if ( idx >= m.elements() ) continue;
                const std::complex<double> mv_raw = m.complex ? std::complex<double>( m.cdata[idx] )
                                                              : std::complex<double>( (double)m.rdata[idx], 0.0 );
                std::complex<double> mv = mv_raw;
                switch ( mode_comp ) {
                    case ModeComp::Abs:  mv = std::complex<double>( std::abs( mv_raw ), 0.0 ); break;
                    case ModeComp::Abs2: mv = std::complex<double>( std::norm( mv_raw ), 0.0 ); break;
                    case ModeComp::Re:   mv = std::complex<double>( mv_raw.real(), 0.0 ); break;
                    case ModeComp::Im:   mv = std::complex<double>( mv_raw.imag(), 0.0 ); break;
                    case ModeComp::Complex: break;
                }
                overlap   += std::conj( mv ) * rv;
                self_norm += std::norm( mv );
                ref_norm  += std::norm( rv );
            }
        }
        const double pop = ( self_norm > 0.0 && ref_norm > 0.0 )
                               ? std::norm( overlap ) / ( self_norm * ref_norm )
                               : 0.0;
        AnalysisBatch::ModeResult r;
        r.index = i;
        r.re    = overlap.real();
        r.im    = overlap.imag();
        r.abs   = std::abs( overlap );
        r.phase = std::arg( overlap );
        r.pop   = pop;
        batch.modes.push_back( r );
    }
}

bool AnalysisEngine::commit( const AnalysisBatch& batch,
                             const std::function<void( const std::string&, double )>& on_scalar ) {
    if ( batch.structure_version != structure_version_ ) return false;

    for ( const auto& r : batch.observables ) {
        if ( r.index < 0 || r.index >= (int)observables_.size() ) continue;
        ObservableState& o = observables_[(std::size_t)r.index];
        o.times.push_back( (double)(float)batch.t );
        o.values.push_back( r.value );
        ++o.version;
        if ( o.spec.key == "scalar" && on_scalar ) on_scalar( o.spec.name, r.value );
    }

    for ( const auto& r : batch.topologies ) {
        if ( r.index < 0 || r.index >= (int)topologies_.size() ) continue;
        TopologyState& s = topologies_[(std::size_t)r.index];
        const double   t = batch.t;

        std::vector<char> taken( r.kept.size(), 0 );
        std::vector<int>  ids( r.kept.size(), 0 );
        for ( auto& tr : s.tracks ) {
            int    best   = -1;
            double best_d = r.tol;
            for ( std::size_t k = 0; k < r.kept.size(); ++k ) {
                if ( taken[k] || r.kept[k].charge != tr.charge ) continue;
                const double d = std::hypot( r.kept[k].x - tr.last_x, r.kept[k].y - tr.last_y );
                if ( d <= best_d ) { best_d = d; best = (int)k; }
            }
            if ( best < 0 ) continue;
            taken[(std::size_t)best] = 1;
            ids[(std::size_t)best]   = tr.id;
            const Vortex& v = r.kept[(std::size_t)best];
            tr.last_x = v.x; tr.last_y = v.y; tr.last_t = t;
            tr.t.push_back( t ); tr.x.push_back( v.x ); tr.y.push_back( v.y );
        }
        for ( std::size_t k = 0; k < r.kept.size(); ++k ) {
            if ( taken[k] ) continue;
            VortexTrack tr;
            tr.id       = s.next_track_id++;
            tr.charge   = r.kept[k].charge;
            tr.last_x   = r.kept[k].x;
            tr.last_y   = r.kept[k].y;
            tr.last_t   = t;
            tr.t.push_back( t ); tr.x.push_back( r.kept[k].x ); tr.y.push_back( r.kept[k].y );
            ids[k] = tr.id;
            s.tracks.push_back( std::move( tr ) );
        }
        constexpr std::size_t kMaxTracks = 512;
        if ( s.tracks.size() > kMaxTracks ) {
            std::sort( s.tracks.begin(), s.tracks.end(),
                       []( const VortexTrack& a, const VortexTrack& b ) { return a.last_t > b.last_t; } );
            s.tracks.resize( kMaxTracks );
        }

        s.times.push_back( t );
        int charge_sum = 0;
        for ( const Vortex& v : r.kept ) charge_sum += v.charge;
        s.total_charge.push_back( (double)charge_sum );
        s.vortex_count.push_back( (double)r.kept.size() );
        s.winding.push_back( r.winding );
        s.vortices.push_back( r.kept );
        s.vortex_track_ids.push_back( std::move( ids ) );
        ++s.version;
    }

    for ( const auto& r : batch.modes ) {
        if ( r.index < 0 || r.index >= (int)modes_.size() ) continue;
        ModeState& md = modes_[(std::size_t)r.index];
        md.times.push_back( (double)(float)batch.t );
        md.o_re.push_back( r.re );
        md.o_im.push_back( r.im );
        md.o_abs.push_back( r.abs );
        md.o_phase.push_back( r.phase );
        md.o_pop.push_back( r.pop );
        ++md.version;
    }
    return true;
}

}
