#include "analysis/analysis_engine.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <utility>

#include "analysis/csv.hpp"
#include "misc/matrix_io.hpp"
#include "misc/print.hpp"
#include "system/definition/active_system.hpp"

namespace PHOENIX::Analysis {

namespace {

/**
 * @brief Expression context over the slices resolved for one observable.
 *
 * The per-cell accessors walk a small slice vector (not a name-keyed map): the
 * evaluator calls matrixValue() for every cell, so a map lookup there would add
 * a log-N string compare to the inner loop.
 */
struct SnapshotSliceCtx final : public ObservableContext {
    const std::vector<std::pair<std::string, MatrixSlice>>* slices  = nullptr;
    const std::map<std::string, double>*                    scalars = nullptr;

    bool isMatrix( const std::string& n ) const override {
        for ( const auto& s : *slices )
            if ( s.first == n ) return true;
        return PHOENIX::System::activeDocument().findMatrix( n ) >= 0;
    }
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
    double scalarValue( const std::string& n ) const override {
        auto it = scalars->find( n );
        return it == scalars->end() ? 0.0 : it->second;
    }
};

/**
 * @brief Validate + install one observable's spec/expression. Returns false and
 * fills @p error on a reserved-name collision or a bad expression, so a caller
 * can skip just that one and keep the rest.
 */
bool prepareObservable( const ObservableSpec& spec, ObservableExpr& expr, std::string& error ) {
    // A scalar-key observable appends a column to scalar.txt; a name that
    // collides with a built-in scalar series would corrupt that column. The
    // reserved set is `t`, `index` and each active state component's
    // `<name>_min` / `<name>_max` extrema columns (derived from the document,
    // not hardcoded).
    bool reserved = ( spec.name == "t" || spec.name == "index" );
    if ( !reserved ) {
        const System::SystemDocument& doc = System::activeDocument();
        for ( int ci : doc.stateMatrices() ) {
            const std::string& n = doc.matrices[(std::size_t)ci].name;
            if ( spec.name == n + "_min" || spec.name == n + "_max" ) { reserved = true; break; }
        }
    }
    if ( reserved ) {
        error += "observable '" + spec.name + "': name collides with a built-in scalar column\n";
        return false;
    }
    std::string perr;
    if ( !ObservableExpr::parse( spec.expression, expr, perr ) ) {
        error += "observable '" + spec.name + "': " + perr + "\n";
        return false;
    }
    return true;
}

} // namespace

CutComp AnalysisEngine::parseComp( const std::string& s, CutComp fallback ) {
    if ( s == "abs2" || s == "abs^2" || s == "|z|^2" ) return CutComp::Abs2;
    if ( s == "re" || s == "real" )  return CutComp::Re;
    if ( s == "im" || s == "imag" )  return CutComp::Im;
    if ( s == "arg" || s == "phase" ) return CutComp::Arg;
    if ( s == "abs" || s == "|z|" || s.empty() ) return CutComp::Abs;
    return fallback;
}

bool AnalysisEngine::configure( std::vector<PointTrackSpec> points,
                                std::vector<CutTrackSpec> cuts,
                                std::vector<MatrixStatsSpec> stats,
                                MatrixSource* src ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    ++structure_version_;
    src_ = src;
    points_.clear();
    cuts_.clear();
    stats_.clear();
    if ( !src ) return false;
    Lx_ = src->physLenX();
    Ly_ = src->physLenY();

    for ( auto& spec : points ) points_.push_back( makePointState( spec ) );
    for ( auto& spec : cuts )   cuts_.push_back( makeCutState( spec ) );
    for ( auto& spec : stats ) {
        StatsState s;
        s.spec        = spec;
        s.series.matrix = spec.matrix;
        stats_.push_back( std::move( s ) );
    }
    return true;
}

AnalysisEngine::PointState AnalysisEngine::makePointState( const PointTrackSpec& spec ) const {
    PointState p;
    p.spec = spec;
    p.series.matrix     = spec.matrix;
    p.series.col        = spec.col;
    p.series.row        = spec.row;
    p.series.max_hist   = std::max( 10, spec.hist_window );
    p.series.is_complex = true; // corrected on first resolve
    p.series.ts_mask    = SER_ABS;
    p.series.fft_mask   = SER_ABS;
    // Primary FFT component mask from the `comp` keyword.
    const std::string c = spec.comp.empty() ? "abs" : spec.comp;
    if      ( c == "abs2" ) p.series.fft_mask = SER_ABS2;
    else if ( c == "re"   ) p.series.fft_mask = SER_RE;
    else if ( c == "im"   ) p.series.fft_mask = SER_IM;
    else if ( c == "arg"  ) p.series.fft_mask = SER_ARG;
    else if ( c == "z"    ) p.series.fft_mask = SER_Z;
    else                    p.series.fft_mask = SER_ABS;
    p.cfg.threshold_rel    = spec.peak_threshold;
    p.cfg.max_peaks        = spec.max_peaks;
    p.cfg.max_tracks       = spec.max_tracks;
    p.cfg.track_tolerance  = spec.track_tolerance;
    p.cfg.max_gap          = spec.max_gap;
    p.cfg.dump_scatter     = true;
    p.cfg.auto_track_new   = true; // follow every detected peak, so peaks.csv is produced
    return p;
}

AnalysisEngine::CutState AnalysisEngine::makeCutState( const CutTrackSpec& spec ) const {
    CutState c;
    c.spec               = spec;
    c.series.matrix      = spec.matrix;
    c.series.slice_axis  = spec.slice_axis;
    c.series.slice_index = spec.slice_index;
    c.series.max_hist    = std::max( 10, spec.hist_window );
    c.comp               = parseComp( spec.comp, CutComp::Abs );
    return c;
}

int AnalysisEngine::addPoint( const PointTrackSpec& spec ) {
    PointState p = makePointState( spec );
    p.runtime_only = true; // GUI track: sampled but never written as a CSV
    points_.push_back( std::move( p ) );
    return (int)points_.size() - 1;
}

int AnalysisEngine::addCut( const CutTrackSpec& spec ) {
    CutState c = makeCutState( spec );
    c.runtime_only = true; // GUI track: sampled but never written as a CSV
    cuts_.push_back( std::move( c ) );
    return (int)cuts_.size() - 1;
}

int AnalysisEngine::addStats( const MatrixStatsSpec& spec ) {
    StatsState s;
    s.spec          = spec;
    s.series.matrix = spec.matrix;
    s.runtime_only  = true; // GUI readout only; never written as a CSV
    stats_.push_back( std::move( s ) );
    return (int)stats_.size() - 1;
}

const PointSeries* AnalysisEngine::pointAt( int index ) const {
    if ( index < 0 || index >= (int)points_.size() ) return nullptr;
    return &points_[(std::size_t)index].series;
}

const CutSeries* AnalysisEngine::cutAt( int index ) const {
    if ( index < 0 || index >= (int)cuts_.size() ) return nullptr;
    return &cuts_[(std::size_t)index].series;
}

const MatrixStatsSeries* AnalysisEngine::statsAt( int index ) const {
    if ( index < 0 || index >= (int)stats_.size() ) return nullptr;
    return &stats_[(std::size_t)index].series;
}

void AnalysisEngine::setPointMaxHist( int index, int max_hist ) {
    if ( index < 0 || index >= (int)points_.size() ) return;
    const int v = std::max( 10, max_hist );
    points_[(std::size_t)index].spec.hist_window = v;
    points_[(std::size_t)index].series.max_hist   = v;
    points_[(std::size_t)index].series.trim();
}

void AnalysisEngine::setCutMaxHist( int index, int max_hist ) {
    if ( index < 0 || index >= (int)cuts_.size() ) return;
    const int v = std::max( 10, max_hist );
    cuts_[(std::size_t)index].spec.hist_window = v;
    cuts_[(std::size_t)index].series.max_hist  = v;
    cuts_[(std::size_t)index].series.trim();
}

void AnalysisEngine::sample( double t ) {
    samplePoints( t );
    sampleCuts( t );
    sampleStats( t );
}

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

    // Group the points still needing this tick's sample by matrix, so each
    // matrix is read once (one gather + one readback) instead of once per point.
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
                continue; // no data this tick: skip the sample and its FFT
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
            // The k-space / f-space FFTs are only consumed by the CSV export, so
            // they are computed once in finish() — recomputing them every sample
            // made a long run quadratic in the sample count.
        }
    }
}

void AnalysisEngine::sampleStats( double t_ ) {
    if ( !src_ ) return;
    const float t = (float)t_;

    for ( auto& s : stats_ ) {
        if ( ++s.counter < std::max( 1, s.spec.every ) ) continue;
        MatrixStatsFrame f;
        // Prefer the device reduction; fall back to the host strided scan when
        // the source cannot reduce on device.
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

void AnalysisEngine::setTrackers( std::vector<ObservableSpec> observables,
                                  std::vector<TopologyTrackSpec> topologies,
                                  std::vector<ModeTrackSpec> modes,
                                  std::string& error ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    ++structure_version_;
    observables_.clear();
    topologies_.clear();
    modes_.clear();

    for ( const auto& spec : observables ) {
        ObservableState st;
        st.spec = spec;
        if ( prepareObservable( st.spec, st.expr, error ) )
            observables_.push_back( std::move( st ) );
    }

    for ( const auto& spec : topologies ) {
        TopologyState st;
        st.spec = spec;
        topologies_.push_back( std::move( st ) );
    }

    for ( const auto& spec : modes ) {
        ModeState st;
        st.spec = spec;
        PHOENIX::Output::MatrixData ref;
        std::string rerr;
        if ( PHOENIX::Output::readMatrixFile( st.spec.reference_file, ref, rerr ) && !ref.empty() ) {
            st.has_reference = true;
            st.ref_complex   = ref.complex;
            st.ref_cols      = ref.cols;
            st.ref_rows      = ref.rows;
            st.ref_c          = std::move( ref.cdata );
            st.ref_r          = std::move( ref.rdata );
        } else {
            error += "trackMode '" + st.spec.tag + "': cannot read reference '" +
                     st.spec.reference_file + "': " + rerr + "\n";
        }
        modes_.push_back( std::move( st ) );
    }
}

int AnalysisEngine::addObservable( const ObservableSpec& spec, std::string& error ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    ++structure_version_;
    ObservableState st;
    st.spec = spec;
    if ( !prepareObservable( st.spec, st.expr, error ) ) return -1;
    observables_.push_back( std::move( st ) );
    return (int)observables_.size() - 1;
}

void AnalysisEngine::setScalarLookup( std::function<double( const std::string& )> lookup ) {
    scalar_lookup_ = std::move( lookup );
}

void AnalysisEngine::collectDueObservables( AnalysisBatch& batch ) {
    for ( int i = 0; i < (int)observables_.size(); ++i ) {
        ObservableState& o = observables_[(std::size_t)i];
        if ( !o.expr.valid() ) continue;
        // The scalar key must emit exactly one value per stats tick so its column
        // stays row-aligned with cacheValues(); `every` applies only to analysis.
        if ( o.spec.key != "scalar" ) {
            if ( ++o.counter < std::max( 1, o.spec.every ) ) continue;
        }
        batch.observables_due.push_back( i );
    }
}

void AnalysisEngine::collectDueTopologies( AnalysisBatch& batch ) {
    for ( int i = 0; i < (int)topologies_.size(); ++i ) {
        TopologyState& s = topologies_[(std::size_t)i];
        if ( ++s.counter < std::max( 1, s.spec.every ) ) continue;
        batch.topologies_due.push_back( i );
    }
}

void AnalysisEngine::collectDueModes( AnalysisBatch& batch ) {
    for ( int i = 0; i < (int)modes_.size(); ++i ) {
        ModeState& md = modes_[(std::size_t)i];
        if ( ++md.counter < std::max( 1, md.spec.every ) ) continue;
        batch.modes_due.push_back( i );
    }
}

void AnalysisEngine::collectDue( AnalysisBatch& batch ) {
    collectDueObservables( batch );
    collectDueTopologies( batch );
    collectDueModes( batch );
}

void AnalysisEngine::resolveSnapshot( MatrixSource& src, AnalysisBatch& batch ) const {
    batch.structure_version = structure_version_;

    std::set<std::string> wanted;
    for ( int i : batch.observables_due ) {
        if ( i < 0 || i >= (int)observables_.size() ) continue;
        for ( const std::string& id : observables_[(std::size_t)i].expr.identifiers() )
            if ( PHOENIX::System::activeDocument().findMatrix( id ) >= 0 ) wanted.insert( id );
    }
    for ( int i : batch.topologies_due )
        if ( i >= 0 && i < (int)topologies_.size() ) wanted.insert( topologies_[(std::size_t)i].spec.matrix );
    for ( int i : batch.modes_due )
        if ( i >= 0 && i < (int)modes_.size() ) wanted.insert( modes_[(std::size_t)i].spec.matrix );

    for ( const std::string& name : wanted ) {
        MatrixSlice m;
        // A declared-but-unallocated matrix (guard off) has no data this run.
        if ( !src.resolve( name, m ) || !m.ok() ) continue;
        PHOENIX::Output::MatrixData md;
        md.complex = m.is_complex;
        md.cols    = (std::size_t)m.n_c;
        md.rows    = (std::size_t)m.n_r;
        if ( m.is_complex ) md.cdata.assign( m.cdata, m.cdata + m.n );
        else                md.rdata.assign( m.rdata, m.rdata + m.n );
        batch.snapshot.matrices.emplace( name, std::move( md ) );
    }

    for ( int i : batch.observables_due ) {
        if ( i < 0 || i >= (int)observables_.size() ) continue;
        for ( const std::string& id : observables_[(std::size_t)i].expr.identifiers() ) {
            if ( PHOENIX::System::activeDocument().findMatrix( id ) >= 0 ) continue;
            if ( batch.snapshot.scalars.count( id ) ) continue;
            if ( scalar_lookup_ ) batch.snapshot.scalars.emplace( id, scalar_lookup_( id ) );
        }
    }
}

void AnalysisEngine::compute( AnalysisBatch& batch ) const {
    // Serialize against structural edits: the spec/expression vectors are read by
    // index here, and an add/remove on the GUI thread could reallocate them.
    std::lock_guard<std::mutex> slk( spec_mutex_ );

    for ( int i : batch.observables_due ) {
        if ( i < 0 || i >= (int)observables_.size() ) continue;
        const ObservableState& o = observables_[(std::size_t)i];
        if ( !o.expr.valid() ) continue;

        std::vector<std::pair<std::string, MatrixSlice>> slices;
        bool ok = true;
        for ( const std::string& name : o.expr.identifiers() ) {
            if ( PHOENIX::System::activeDocument().findMatrix( name ) < 0 ) continue; // scalar/coord
            auto it = batch.snapshot.matrices.find( name );
            // A declared-but-unallocated matrix (guard off) has no data this run:
            // skip the observable rather than silently reading zeros.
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

        // `complex`/`abs` keep the phase (the winding carrier); the other
        // components are useful for inspecting a field's node structure.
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

    for ( int i : batch.modes_due ) {
        if ( i < 0 || i >= (int)modes_.size() ) continue;
        const ModeState& md = modes_[(std::size_t)i];
        if ( !md.has_reference || md.ref_cols == 0 || md.ref_rows == 0 ) continue;
        auto it = batch.snapshot.matrices.find( md.spec.matrix );
        if ( it == batch.snapshot.matrices.end() ) continue;
        const PHOENIX::Output::MatrixData& m = it->second;
        const int N_c = (int)m.cols, N_r = (int)m.rows;
        if ( N_c <= 0 || N_r <= 0 ) continue;

        // --trackMode comp <c>: transform the STATE field before projection. The
        // reference is left untouched; `complex` (or an unknown token) keeps the raw
        // field. Real transforms make the overlap real up to rounding (phase 0 / pi).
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
        // Match the synchronous path's float-quantized time exactly.
        o.times.push_back( (double)(float)batch.t );
        o.values.push_back( r.value );
        ++o.version;
        if ( o.spec.key == "scalar" && on_scalar ) on_scalar( o.spec.name, r.value );
    }

    for ( const auto& r : batch.topologies ) {
        if ( r.index < 0 || r.index >= (int)topologies_.size() ) continue;
        TopologyState& s = topologies_[(std::size_t)r.index];
        const double   t = batch.t;

        // Continuity association: nearest same-charge vortex within the tolerance
        // continues an existing trajectory, the rest start new trajectories.
        std::vector<char> taken( r.kept.size(), 0 );
        std::vector<int>  ids( r.kept.size(), 0 ); ///< track id per kept vortex (CSV `track`)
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
        // Bound the trajectory list so a noisy long run cannot grow it forever.
        constexpr std::size_t kMaxTracks = 512;
        if ( s.tracks.size() > kMaxTracks ) {
            std::sort( s.tracks.begin(), s.tracks.end(),
                       []( const VortexTrack& a, const VortexTrack& b ) { return a.last_t > b.last_t; } );
            s.tracks.resize( kMaxTracks );
        }

        s.times.push_back( t );
        // Sum of the kept vortices' charges; `winding` below is the region-loop winding,
        // so the two columns carry different information (they used to be identical).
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

std::uint64_t AnalysisEngine::pointVersion( int index ) const {
    if ( index < 0 || index >= (int)points_.size() ) return 0;
    return points_[(std::size_t)index].version;
}

std::uint64_t AnalysisEngine::cutVersion( int index ) const {
    if ( index < 0 || index >= (int)cuts_.size() ) return 0;
    return cuts_[(std::size_t)index].version;
}

std::uint64_t AnalysisEngine::statsVersion( int index ) const {
    if ( index < 0 || index >= (int)stats_.size() ) return 0;
    return stats_[(std::size_t)index].version;
}

void AnalysisEngine::sampleObservables( double t_,
                                        const std::function<void( const std::string&, double )>& on_scalar ) {
    if ( !src_ || observables_.empty() ) return;
    AnalysisBatch batch;
    batch.t = t_;
    collectDueObservables( batch );
    resolveSnapshot( *src_, batch );
    compute( batch );
    commit( batch, on_scalar );
}

int AnalysisEngine::addTopology( const TopologyTrackSpec& spec ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    ++structure_version_;
    TopologyState st;
    st.spec         = spec;
    st.runtime_only = true; // GUI track: sampled but never written as a CSV
    topologies_.push_back( std::move( st ) );
    return (int)topologies_.size() - 1;
}

int AnalysisEngine::addMode( const ModeTrackSpec& spec, const PHOENIX::Output::MatrixData* ref_in ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    ++structure_version_;
    ModeState st;
    st.spec         = spec;
    st.runtime_only = true; // GUI track: sampled but never written as a CSV

    // An in-memory reference (envelope build / snapshot / live state / history
    // frame) takes precedence; otherwise fall back to the spec's reference file.
    PHOENIX::Output::MatrixData file_ref;
    const PHOENIX::Output::MatrixData* ref = ref_in;
    if ( !ref ) {
        std::string rerr;
        if ( PHOENIX::Output::readMatrixFile( st.spec.reference_file, file_ref, rerr ) )
            ref = &file_ref;
    }
    if ( ref && !ref->empty() ) {
        st.has_reference = true;
        st.ref_complex   = ref->complex;
        st.ref_cols      = ref->cols;
        st.ref_rows      = ref->rows;
        st.ref_c          = ref->cdata;
        st.ref_r          = ref->rdata;
    }
    modes_.push_back( std::move( st ) );
    return (int)modes_.size() - 1;
}

bool AnalysisEngine::removeTopology( int index ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    if ( index < 0 || index >= (int)topologies_.size() ) return false;
    ++structure_version_;
    topologies_.erase( topologies_.begin() + index );
    return true;
}

bool AnalysisEngine::updateTopology( int index, const TopologyTrackSpec& spec ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    if ( index < 0 || index >= (int)topologies_.size() ) return false;
    ++structure_version_;
    TopologyState st;
    st.spec         = spec;
    st.runtime_only = topologies_[(std::size_t)index].runtime_only;
    topologies_[(std::size_t)index] = std::move( st );
    return true;
}

bool AnalysisEngine::topologySpecAt( int index, TopologyTrackSpec& out ) const {
    if ( index < 0 || index >= (int)topologies_.size() ) return false;
    out = topologies_[(std::size_t)index].spec;
    return true;
}

bool AnalysisEngine::removeMode( int index ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    if ( index < 0 || index >= (int)modes_.size() ) return false;
    ++structure_version_;
    modes_.erase( modes_.begin() + index );
    return true;
}

bool AnalysisEngine::removeObservable( int index ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    if ( index < 0 || index >= (int)observables_.size() ) return false;
    ++structure_version_;
    observables_.erase( observables_.begin() + index );
    return true;
}

bool AnalysisEngine::captureMatrix( const std::string& name, PHOENIX::Output::MatrixData& out ) const {
    if ( !src_ ) return false;
    MatrixSlice m;
    if ( !src_->resolve( name, m ) || !m.ok() ) return false;
    out.complex = m.is_complex;
    out.cols    = (std::size_t)m.n_c;
    out.rows    = (std::size_t)m.n_r;
    if ( m.is_complex ) {
        out.cdata.assign( m.cdata, m.cdata + m.n );
        out.rdata.clear();
    } else {
        out.rdata.assign( m.rdata, m.rdata + m.n );
        out.cdata.clear();
    }
    return true;
}

bool AnalysisEngine::observableAt( int index, ObservableSeriesView& out ) const {
    if ( index < 0 || index >= (int)observables_.size() ) return false;
    const ObservableState& o = observables_[(std::size_t)index];
    out.name    = o.spec.name;
    out.reducer = o.spec.reducer;
    out.key     = o.spec.key;
    out.times   = &o.times;
    out.values  = &o.values;
    return true;
}

bool AnalysisEngine::topologyAt( int index, TopologySeriesView& out ) const {
    if ( index < 0 || index >= (int)topologies_.size() ) return false;
    const TopologyState& s = topologies_[(std::size_t)index];
    out.matrix       = s.spec.matrix;
    out.tag          = s.spec.tag;
    out.has_region   = ( s.spec.radius > 0.0 );
    out.center_x     = s.spec.center_x;
    out.center_y     = s.spec.center_y;
    out.radius       = s.spec.radius;
    out.times        = &s.times;
    out.total_charge = &s.total_charge;
    out.vortex_count = &s.vortex_count;
    out.winding      = &s.winding;
    out.vortices     = &s.vortices;
    out.tracks       = &s.tracks;
    return true;
}

bool AnalysisEngine::modeAt( int index, ModeSeriesView& out ) const {
    if ( index < 0 || index >= (int)modes_.size() ) return false;
    const ModeState& m = modes_[(std::size_t)index];
    out.matrix      = m.spec.matrix;
    out.tag         = m.spec.tag;
    out.has_reference = m.has_reference;
    out.times       = &m.times;
    out.pop         = &m.o_pop;
    out.overlap_re  = &m.o_re;
    out.overlap_im  = &m.o_im;
    out.abs_overlap = &m.o_abs;
    out.phase       = &m.o_phase;
    return true;
}

void AnalysisEngine::sampleTopology( double t_ ) {
    if ( !src_ || topologies_.empty() ) return;
    AnalysisBatch batch;
    batch.t = t_;
    collectDueTopologies( batch );
    resolveSnapshot( *src_, batch );
    compute( batch );
    commit( batch, nullptr );
}

void AnalysisEngine::sampleMode( double t_ ) {
    if ( !src_ || modes_.empty() ) return;
    AnalysisBatch batch;
    batch.t = t_;
    collectDueModes( batch );
    resolveSnapshot( *src_, batch );
    compute( batch );
    commit( batch, nullptr );
}

size_t AnalysisEngine::finish( const std::string& out_dir ) {
    const std::string dir = out_dir + "/analysis";
    std::filesystem::create_directories( dir );
    size_t written = 0;
    for ( const auto& p : points_ ) {
        if ( p.runtime_only ) continue; // GUI track, not a requested export
        written += writePoint( p, dir );
    }
    for ( auto& c : cuts_ ) {
        if ( c.runtime_only ) continue; // GUI track, not a requested export
        // Compute the k-space / f-space transforms once, over the final trailing
        // window, instead of on every sample.
        if ( c.spec.enable_sfft || c.spec.enable_tfft ) {
            int off = 0, nf = 0, nc = 0;
            const std::vector<float> flat = cutDisplay( c.series, c.spec.hist_window, c.comp, &nf, &nc, &off );
            const double phys = ( c.spec.slice_axis == 0 ) ? Ly_ : Lx_;
            if ( c.spec.enable_sfft ) computeKymoSpatialFft( flat, nf, nc, phys, c.sfft );
            if ( c.spec.enable_tfft )
                computeKymoTemporalFft( flat, nf, nc, c.series.times, off, c.tfft );
        }
        written += writeCut( c, dir );
    }
    for ( const auto& s : stats_ ) {
        if ( s.runtime_only ) continue; // GUI readout, not a requested export
        written += writeStats( s, dir );
    }
    written += writeObservables( dir );
    written += writeTopologies( dir );
    written += writeModes( dir );
    return written;
}

size_t AnalysisEngine::writePoint( const PointState& p, const std::string& dir ) const {
    size_t n = 0;
    const auto& s    = p.series;
    const auto& spec = p.spec;

    if ( !s.times.empty() ) {
        auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
        std::vector<std::string> header{ "time_ps", "abs", "re", "im", "arg" };
        std::vector<std::vector<std::string>> rows;
        rows.reserve( s.times.size() );
        for ( size_t i = 0; i < s.times.size(); ++i ) {
            rows.push_back( { fmt( s.times[i], "%g" ), fmt( s.values_abs[i], "%.6g" ),
                              fmt( s.values_re[i], "%.6g" ), fmt( s.values_im[i], "%.6g" ),
                              fmt( s.values_arg[i], "%.6g" ) } );
        }
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_series.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }

    if ( !p.spectrum.empty() ) {
        auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
        std::vector<std::string> header{ "freq_1ps", "mag", "phase" };
        const auto& bins = p.spectrum.bins;
        const int   win  = p.spectrum.win_n;
        std::vector<std::vector<std::string>> rows;
        rows.reserve( p.spectrum.freq.size() );
        for ( size_t k = 0; k < p.spectrum.freq.size(); ++k ) {
            rows.push_back( { fmt( p.spectrum.freq[k], "%.6g" ),
                              fmt( std::abs( bins[k] ) / (double)win, "%.6g" ),
                              fmt( std::arg( bins[k] ), "%.6g" ) } );
        }
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_spectrum.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }

    std::vector<std::string> pk_header{ "track", "t", "freq_1ps", "amplitude", "fwhm_1ps", "q", "rel_power" };
    std::vector<std::vector<std::string>> pk_rows;
    for ( const auto& tr : p.tracker.tracks ) {
        if ( tr.t.empty() ) continue;
        auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
        for ( size_t k = 0; k < tr.t.size(); ++k )
            pk_rows.push_back( { tr.label, fmt( tr.t[k], "%g" ), fmt( tr.freq[k], "%.6g" ),
                                 fmt( tr.amp[k], "%.6g" ), fmt( tr.fwhm[k], "%.6g" ),
                                 fmt( tr.q[k], "%.6g" ), fmt( tr.rel_power[k], "%.6g" ) } );
    }
    if ( !pk_rows.empty() ) {
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_peaks.csv" );
        if ( writeCsvFile( fname, pk_header, pk_rows ) ) ++n;
    }
    return n;
}

size_t AnalysisEngine::writeCut( const CutState& c, const std::string& dir ) const {
    size_t n = 0;
    const auto& s    = c.series;
    const auto& spec = c.spec;
    auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };

    if ( !s.times.empty() ) {
        // Write the selected component (abs/abs2/re/im/arg), matching the display.
        bool do_abs2 = false;
        const auto* frames = cutComponent( s, c.comp, &do_abs2 );
        std::vector<std::string> header{ "time_ps" };
        for ( int k = 0; k < s.slice_len; ++k ) header.push_back( "x_" + std::to_string( k ) );
        std::vector<std::vector<std::string>> rows;
        rows.reserve( s.times.size() );
        const std::vector<float> empty_frame; ///< fallback if a component deque lags times
        for ( size_t r = 0; r < s.times.size(); ++r ) {
            std::vector<std::string> row{ fmt( s.times[r], "%g" ) };
            const auto& fr = ( r < frames->size() ) ? ( *frames )[r] : empty_frame;
            for ( int k = 0; k < s.slice_len; ++k ) {
                float v = ( k < (int)fr.size() ) ? fr[(std::size_t)k] : 0.f;
                if ( do_abs2 ) v *= v;
                row.push_back( fmt( (double)v, "%.6g" ) );
            }
            rows.push_back( std::move( row ) );
        }
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_kymograph.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }

    if ( !c.sfft.empty() ) {
        std::vector<std::string> header{ "frame", "k_1um", "mag", "phase" };
        std::vector<std::vector<std::string>> rows;
        for ( int r = 0; r < c.sfft.n_frames; ++r ) {
            for ( int k = 0; k < c.sfft.half_s; ++k ) {
                const auto& z = c.sfft.cmplx[(size_t)r * (size_t)c.sfft.half_s + k];
                rows.push_back( { std::to_string( r ), fmt( ( k == 0 ) ? 0.0 : c.sfft.k_max * (double)k / (double)( c.sfft.half_s - 1 ), "%.6g" ),
                                  fmt( std::abs( z ), "%.6g" ), fmt( std::arg( z ), "%.6g" ) } );
            }
        }
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_kfft.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }

    if ( !c.tfft.empty() ) {
        std::vector<std::string> header{ "freq_1ps", "x", "mag", "phase" };
        std::vector<std::vector<std::string>> rows;
        for ( int k = 0; k < c.tfft.half_t; ++k ) {
            for ( int cidx = 0; cidx < c.tfft.n_cols; ++cidx ) {
                const auto& z = c.tfft.cmplx[(size_t)k * (size_t)c.tfft.n_cols + (size_t)cidx];
                rows.push_back( { fmt( c.tfft.f_max * (double)k / (double)std::max( 1, c.tfft.half_t - 1 ), "%.6g" ),
                                  std::to_string( cidx ), fmt( std::abs( z ), "%.6g" ), fmt( std::arg( z ), "%.6g" ) } );
            }
        }
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_tfft.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }
    return n;
}

size_t AnalysisEngine::writeStats( const StatsState& s, const std::string& dir ) const {
    if ( s.series.times.empty() ) return 0;
    auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
    std::vector<std::string> header{ "time_ps", "max_abs", "max_abs2", "min_re", "max_re",
                                     "min_im", "max_im", "mean_abs" };
    std::vector<std::vector<std::string>> rows;
    rows.reserve( s.series.times.size() );
    for ( size_t i = 0; i < s.series.times.size(); ++i ) {
        rows.push_back( { fmt( s.series.times[i], "%g" ), fmt( s.series.max_abs[i], "%.6g" ),
                          fmt( s.series.max_abs2[i], "%.6g" ), fmt( s.series.min_re[i], "%.6g" ),
                          fmt( s.series.max_re[i], "%.6g" ), fmt( s.series.min_im[i], "%.6g" ),
                          fmt( s.series.max_im[i], "%.6g" ), fmt( s.series.mean_abs[i], "%.6g" ) } );
    }
    const std::string fname = uniqueExportPath( dir, s.spec.matrix + "_" + s.spec.tag + "_stats.csv" );
    return writeCsvFile( fname, header, rows ) ? 1 : 0;
}

size_t AnalysisEngine::writeObservables( const std::string& dir ) const {
    size_t n = 0;
    for ( const auto& o : observables_ ) {
        if ( o.spec.key != "analysis" || o.times.empty() ) continue;
        auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
        std::vector<std::string> header{ "time_ps", o.spec.name };
        std::vector<std::vector<std::string>> rows;
        rows.reserve( o.times.size() );
        for ( size_t i = 0; i < o.times.size(); ++i )
            rows.push_back( { fmt( o.times[i], "%g" ), fmt( o.values[i], "%.10g" ) } );
        const std::string fname = uniqueExportPath( dir, "observable_" + o.spec.name + ".csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }
    return n;
}

size_t AnalysisEngine::writeTopologies( const std::string& dir ) const {
    size_t n = 0;
    auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
    for ( const auto& s : topologies_ ) {
        if ( s.runtime_only || s.times.empty() ) continue;

        // Charge/count/winding summary, one row per sample.
        {
            std::vector<std::string> header{ "time_ps", "total_charge", "vortex_count", "winding" };
            std::vector<std::vector<std::string>> rows;
            rows.reserve( s.times.size() );
            for ( size_t i = 0; i < s.times.size(); ++i )
                rows.push_back( { fmt( s.times[i], "%g" ),
                                  fmt( s.total_charge[i], "%.10g" ),
                                  fmt( s.vortex_count[i], "%.10g" ),
                                  fmt( s.winding[i], "%.10g" ) } );
            const std::string fname = uniqueExportPath( dir, s.spec.matrix + "_" + s.spec.tag + "_topology.csv" );
            if ( writeCsvFile( fname, header, rows ) ) ++n;
        }

        // Per-vortex rows (track id, position, charge) for trajectory analysis.
        {
            std::vector<std::string> header{ "time_ps", "track", "x", "y", "charge" };
            std::vector<std::vector<std::string>> rows;
            for ( size_t i = 0; i < s.times.size(); ++i ) {
                const std::vector<int>* ids = ( i < s.vortex_track_ids.size() ) ? &s.vortex_track_ids[i] : nullptr;
                for ( size_t k = 0; k < s.vortices[i].size(); ++k ) {
                    const Vortex& v = s.vortices[i][k];
                    rows.push_back( { fmt( s.times[i], "%g" ),
                                      ( ids && k < ids->size() ) ? std::to_string( ( *ids )[k] ) : std::string(),
                                      fmt( v.x, "%.10g" ), fmt( v.y, "%.10g" ),
                                      std::to_string( v.charge ) } );
                }
            }
            if ( !rows.empty() ) {
                const std::string fname = uniqueExportPath( dir, s.spec.matrix + "_" + s.spec.tag + "_vortices.csv" );
                if ( writeCsvFile( fname, header, rows ) ) ++n;
            }
        }
    }
    return n;
}

size_t AnalysisEngine::writeModes( const std::string& dir ) const {
    size_t n = 0;
    for ( const auto& md : modes_ ) {
        if ( md.runtime_only || md.times.empty() ) continue;
        auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
        // One row per sample: <T(psi)|ref>, where T is the --trackMode comp transform
        // (identity for `complex`); population = |overlap|² / (||T(psi)||² ||ref||²).
        std::vector<std::string> header{ "time_ps", "overlap_re", "overlap_im", "abs", "phase", "population" };
        std::vector<std::vector<std::string>> rows;
        rows.reserve( md.times.size() );
        for ( size_t i = 0; i < md.times.size(); ++i )
            rows.push_back( { fmt( md.times[i], "%g" ), fmt( md.o_re[i], "%.10g" ), fmt( md.o_im[i], "%.10g" ),
                              fmt( md.o_abs[i], "%.10g" ), fmt( md.o_phase[i], "%.10g" ), fmt( md.o_pop[i], "%.10g" ) } );
        const std::string fname = uniqueExportPath( dir, md.spec.matrix + "_" + md.spec.tag + "_mode.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }
    return n;
}

} // namespace PHOENIX::Analysis
