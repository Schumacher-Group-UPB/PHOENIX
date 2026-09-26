#include "analysis/analysis_engine.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "analysis/csv.hpp"
#include "misc/matrix_io.hpp"
#include "misc/print.hpp"
#include "system/definition/active_system.hpp"

namespace PHOENIX::Analysis {

namespace {

/** @brief One component of a matrix element, named as the tracker component tokens. */
double componentOf( const MatrixSlice& m, std::size_t idx, const std::string& comp ) {
    if ( idx >= m.n ) return 0.0;
    if ( m.is_complex ) {
        const Type::complex z = m.cdata[idx];
        if ( comp == "re" || comp == "real" ) return (double)Math::real( z );
        if ( comp == "im" || comp == "imag" ) return (double)Math::imag( z );
        if ( comp == "abs" ) return std::abs( z );
        return std::norm( z ); // abs2 (default)
    }
    const double x = (double)m.rdata[idx];
    if ( comp == "re" || comp == "real" ) return x;
    if ( comp == "im" || comp == "imag" ) return 0.0;
    if ( comp == "abs" ) return std::abs( x );
    return x * x; // abs2
}

/** @brief Expression context over pre-resolved matrix slices + a scalar lookup. */
struct ObservableEvalCtx final : public ObservableContext {
    const std::vector<std::pair<std::string, MatrixSlice>>* slices = nullptr;
    const std::function<double( const std::string& )>*      lookup = nullptr;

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
        return ( lookup && *lookup ) ? ( *lookup )( n ) : 0.0;
    }
};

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

void AnalysisEngine::samplePoints( double t_ ) {
    if ( !src_ ) return;
    const float t = (float)t_;

    for ( auto& p : points_ ) {
        if ( !p.series.times.empty() && p.series.times.back() == t ) continue;

        ScalarComponents comp;
        bool is_complex = p.series.is_complex;
        // Prefer the device single-element read; fall back to the host snapshot.
        if ( !src_->samplePoint( p.spec.matrix, p.spec.col, p.spec.row, is_complex, comp ) ) {
            MatrixSlice m;
            if ( !src_->resolve( p.spec.matrix, m ) ) continue;
            if ( !m.ok() ) continue;
            is_complex = m.is_complex;
            if ( p.spec.col < 0 || p.spec.col >= m.n_c || p.spec.row < 0 || p.spec.row >= m.n_r ) continue;
            const size_t idx = (size_t)p.spec.row * (size_t)m.n_c + (size_t)p.spec.col;
            if ( idx >= m.n ) continue;
            if ( m.is_complex ) comp = decomposeComplex( m.cdata[idx] );
            else               comp = decomposeReal( m.rdata[idx] );
        }
        p.series.is_complex = is_complex;
        p.series.push( t, comp );

        if ( p.spec.enable_fft ) {
            PointSpectrum spec;
            if ( computePointSpectrum( p.series, p.spec.hist_window, p.cfg, spec ) )
                p.spectrum = spec;
            if ( !p.spectrum.empty() )
                p.tracker.update( p.series, p.spectrum, p.cfg );
        }
    }
}

void AnalysisEngine::sampleCuts( double t_ ) {
    if ( !src_ ) return;
    const float t = (float)t_;

    for ( auto& c : cuts_ ) {
        if ( !c.series.times.empty() && c.series.times.back() == t ) continue;

        std::vector<float> abs_f, re_f, im_f, arg_f;
        bool is_complex = false;
        // Prefer the device line read (one gather + a compact download); fall
        // back to the host snapshot.
        if ( !src_->sampleCut( c.spec.matrix, c.spec.slice_axis, c.spec.slice_index, 0,
                               is_complex, abs_f, re_f, im_f, arg_f ) ) {
            MatrixSlice m;
            if ( !src_->resolve( c.spec.matrix, m ) ) continue;
            if ( !m.ok() ) continue;
            const int N_c = m.n_c, N_r = m.n_r;
            const int slice_len = ( c.spec.slice_axis == 0 ) ? N_r : N_c;
            if ( slice_len <= 0 ) continue;
            const int si = c.spec.slice_index;
            if ( si < 0 || si >= ( c.spec.slice_axis == 0 ? N_c : N_r ) ) continue;
            abs_f.assign( (size_t)slice_len, 0.0f ); re_f.assign( (size_t)slice_len, 0.0f );
            im_f.assign( (size_t)slice_len, 0.0f );  arg_f.assign( (size_t)slice_len, 0.0f );
            for ( int i = 0; i < slice_len; ++i ) {
                const size_t didx = ( c.spec.slice_axis == 0 )
                    ? (size_t)i * (size_t)N_c + (size_t)si
                    : (size_t)si * (size_t)N_c + (size_t)i;
                if ( didx >= m.n ) continue;
                ScalarComponents comp;
                if ( m.is_complex ) comp = decomposeComplex( m.cdata[didx] );
                else               comp = decomposeReal( m.rdata[didx] );
                abs_f[i] = comp.abs; re_f[i] = comp.re; im_f[i] = comp.im; arg_f[i] = comp.arg;
            }
        }
        const int slice_len = (int)abs_f.size();
        c.series.slice_len = slice_len;
        if ( slice_len <= 0 ) continue;
        c.series.push( t, std::move( abs_f ), std::move( re_f ),
                       std::move( im_f ), std::move( arg_f ) );
        // The k-space / f-space FFTs are only consumed by the CSV export, so they
        // are computed once in finish() — recomputing them every sample made a
        // long run quadratic in the sample count.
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
        if ( f.valid )
            s.series.push( t, f );
    }
}

void AnalysisEngine::setObservables( std::vector<ObservableSpec> observables,
                                     std::vector<RadialTrackSpec> radials,
                                     std::vector<ModeTrackSpec> modes,
                                     std::string& error ) {
    observables_.clear();
    radials_.clear();
    modes_.clear();

    for ( auto& spec : observables ) {
        ObservableState st;
        st.spec = std::move( spec );
        // A scalar-key observable appends a column to scalar.txt; a name that
        // collides with a built-in scalar series would corrupt that column. The
        // reserved set is `t`, `index` and each active state component's
        // `<name>_min` / `<name>_max` extrema columns (derived from the
        // document, not hardcoded).
        bool reserved = ( st.spec.name == "t" || st.spec.name == "index" );
        if ( !reserved ) {
            const System::SystemDocument& doc = System::activeDocument();
            for ( int ci : doc.stateMatrices() ) {
                const std::string& n = doc.matrices[(std::size_t)ci].name;
                if ( st.spec.name == n + "_min" || st.spec.name == n + "_max" ) { reserved = true; break; }
            }
        }
        if ( reserved ) {
            error += "observable '" + st.spec.name + "': name collides with a built-in scalar column\n";
            continue;
        }
        std::string perr;
        if ( !ObservableExpr::parse( st.spec.expression, st.expr, perr ) ) {
            error += "observable '" + st.spec.name + "': " + perr + "\n";
            continue; // skip the malformed one, keep the rest
        }
        observables_.push_back( std::move( st ) );
    }

    for ( auto& spec : radials ) {
        RadialState st;
        st.spec = std::move( spec );
        radials_.push_back( std::move( st ) );
    }

    for ( auto& spec : modes ) {
        ModeState st;
        st.spec = std::move( spec );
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

void AnalysisEngine::setScalarLookup( std::function<double( const std::string& )> lookup ) {
    scalar_lookup_ = std::move( lookup );
}

void AnalysisEngine::sampleObservables( double t_,
                                        const std::function<void( const std::string&, double )>& on_scalar ) {
    if ( !src_ || observables_.empty() ) return;
    const float t = (float)t_;

    // Resolve each distinct matrix ONCE for this tick: several observables
    // commonly share a matrix, and resolve() performs a device->host copy.
    std::map<std::string, MatrixSlice> resolved;

    for ( auto& o : observables_ ) {
        if ( !o.expr.valid() ) continue;
        // The scalar key must emit exactly one value per stats tick so its column
        // stays row-aligned with cacheValues(); `every` applies only to analysis.
        if ( o.spec.key != "scalar" ) {
            if ( ++o.counter < std::max( 1, o.spec.every ) ) continue;
        }

        std::vector<std::pair<std::string, MatrixSlice>> slices;
        bool ok = true;
        for ( const std::string& name : o.expr.identifiers() ) {
            if ( PHOENIX::System::activeDocument().findMatrix( name ) < 0 ) continue; // scalar/coord
            auto it = resolved.find( name );
            if ( it == resolved.end() ) {
                MatrixSlice m;
                // A declared-but-unallocated matrix (guard off) has no data this
                // run: skip the observable rather than silently reading zeros.
                if ( !src_->resolve( name, m ) || !m.ok() ) { ok = false; break; }
                it = resolved.emplace( name, m ).first;
            }
            slices.emplace_back( name, it->second );
        }
        if ( !ok || slices.empty() ) continue;

        const int N_c = slices.front().second.n_c;
        const int N_r = slices.front().second.n_r;
        if ( N_c <= 0 || N_r <= 0 ) continue;
        const double dx = ( Lx_ > 0.0 ? Lx_ : (double)N_c ) / N_c;
        const double dy = ( Ly_ > 0.0 ? Ly_ : (double)N_r ) / N_r;

        ObservableEvalCtx ctx;
        ctx.slices = &slices;
        ctx.lookup = &scalar_lookup_;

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

        // Always accumulate the series (the GUI reads every observable), and for a
        // scalar-key observable ALSO hand the value to the solver's scalar series.
        o.times.push_back( t );
        o.values.push_back( value );
        if ( o.spec.key == "scalar" && on_scalar ) on_scalar( o.spec.name, value );
    }
}

int AnalysisEngine::addRadial( const RadialTrackSpec& spec ) {
    RadialState st;
    st.spec         = spec;
    st.runtime_only = true; // GUI track: sampled but never written as a CSV
    radials_.push_back( std::move( st ) );
    return (int)radials_.size() - 1;
}

int AnalysisEngine::addMode( const ModeTrackSpec& spec ) {
    ModeState st;
    st.spec         = spec;
    st.runtime_only = true; // GUI track: sampled but never written as a CSV
    PHOENIX::Output::MatrixData ref;
    std::string rerr;
    if ( PHOENIX::Output::readMatrixFile( st.spec.reference_file, ref, rerr ) && !ref.empty() ) {
        st.has_reference = true;
        st.ref_complex   = ref.complex;
        st.ref_cols      = ref.cols;
        st.ref_rows      = ref.rows;
        st.ref_c          = std::move( ref.cdata );
        st.ref_r          = std::move( ref.rdata );
    }
    modes_.push_back( std::move( st ) );
    return (int)modes_.size() - 1;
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

bool AnalysisEngine::radialAt( int index, RadialSeriesView& out ) const {
    if ( index < 0 || index >= (int)radials_.size() ) return false;
    const RadialState& r = radials_[(std::size_t)index];
    out.matrix   = r.spec.matrix;
    out.tag      = r.spec.tag;
    out.bins     = r.spec.bins;
    out.times    = &r.times;
    out.profiles = &r.profiles;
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

void AnalysisEngine::sampleRadial( double t_ ) {
    if ( !src_ || radials_.empty() ) return;
    const float t = (float)t_;

    for ( auto& r : radials_ ) {
        if ( ++r.counter < std::max( 1, r.spec.every ) ) continue;
        MatrixSlice m;
        if ( !src_->resolve( r.spec.matrix, m ) || !m.ok() ) continue;
        const int N_c = m.n_c, N_r = m.n_r;
        if ( N_c <= 0 || N_r <= 0 ) continue;

        const double Lx = Lx_ > 0.0 ? Lx_ : (double)N_c;
        const double Ly = Ly_ > 0.0 ? Ly_ : (double)N_r;
        const double dx = Lx / N_c, dy = Ly / N_r;
        const double radius = r.spec.radius > 0.0 ? r.spec.radius : 0.5 * std::min( Lx, Ly );
        const int    bins   = std::max( 1, r.spec.bins );

        std::vector<double> acc( (std::size_t)bins, 0.0 );
        std::vector<long>   cnt( (std::size_t)bins, 0 );
        for ( int row = 0; row < N_r; ++row ) {
            const double y = -Ly / 2.0 + ( row + 0.5 ) * dy;
            for ( int col = 0; col < N_c; ++col ) {
                const double x = -Lx / 2.0 + ( col + 0.5 ) * dx;
                const double rr = std::hypot( x - r.spec.center_x, y - r.spec.center_y );
                if ( rr > radius ) continue;
                int b = (int)( rr / radius * bins );
                if ( b < 0 ) b = 0;
                if ( b >= bins ) b = bins - 1;
                const std::size_t idx = (std::size_t)row * (std::size_t)N_c + (std::size_t)col;
                acc[(std::size_t)b] += componentOf( m, idx, r.spec.comp );
                cnt[(std::size_t)b] += 1;
            }
        }
        std::vector<double> prof( (std::size_t)bins, 0.0 );
        for ( int b = 0; b < bins; ++b )
            prof[(std::size_t)b] = cnt[(std::size_t)b] > 0 ? acc[(std::size_t)b] / (double)cnt[(std::size_t)b] : 0.0;

        r.times.push_back( t );
        r.profiles.push_back( std::move( prof ) );
    }
}

void AnalysisEngine::sampleMode( double t_ ) {
    if ( !src_ || modes_.empty() ) return;
    const float t = (float)t_;

    for ( auto& md : modes_ ) {
        if ( ++md.counter < std::max( 1, md.spec.every ) ) continue;
        if ( !md.has_reference || md.ref_cols == 0 || md.ref_rows == 0 ) continue;

        MatrixSlice m;
        if ( !src_->resolve( md.spec.matrix, m ) || !m.ok() ) continue;
        const int N_c = m.n_c, N_r = m.n_r;
        if ( N_c <= 0 || N_r <= 0 ) continue;

        std::complex<double> overlap( 0.0, 0.0 );
        double self_norm = 0.0, ref_norm = 0.0;
        for ( int row = 0; row < N_r; ++row ) {
            const std::size_t rr = (std::size_t)( (long long)row * (long long)md.ref_rows / N_r );
            for ( int col = 0; col < N_c; ++col ) {
                const std::size_t rc = (std::size_t)( (long long)col * (long long)md.ref_cols / N_c );
                const std::size_t ridx = ( std::min )( rr, md.ref_rows - 1 ) * md.ref_cols
                                       + ( std::min )( rc, md.ref_cols - 1 );
                std::complex<double> rv{ 0.0, 0.0 };
                if ( md.ref_complex && ridx < md.ref_c.size() ) rv = std::complex<double>( md.ref_c[ridx] );
                else if ( !md.ref_complex && ridx < md.ref_r.size() ) rv = std::complex<double>( (double)md.ref_r[ridx], 0.0 );

                const std::size_t idx = (std::size_t)row * (std::size_t)N_c + (std::size_t)col;
                if ( idx >= m.n ) continue;
                const std::complex<double> mv = m.is_complex ? std::complex<double>( m.cdata[idx] )
                                                             : std::complex<double>( (double)m.rdata[idx], 0.0 );
                overlap  += std::conj( mv ) * rv;
                self_norm += std::norm( mv );
                ref_norm  += std::norm( rv );
            }
        }
        const double pop = ( self_norm > 0.0 && ref_norm > 0.0 )
                               ? std::norm( overlap ) / ( self_norm * ref_norm )
                               : 0.0;
        md.times.push_back( t );
        md.o_re.push_back( overlap.real() );
        md.o_im.push_back( overlap.imag() );
        md.o_abs.push_back( std::abs( overlap ) );
        md.o_phase.push_back( std::arg( overlap ) );
        md.o_pop.push_back( pop );
    }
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
    written += writeRadials( dir );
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
        std::vector<std::string> header{ "time_ps" };
        for ( int k = 0; k < s.slice_len; ++k ) header.push_back( "x_" + std::to_string( k ) );
        std::vector<std::vector<std::string>> rows;
        rows.reserve( s.times.size() );
        for ( size_t r = 0; r < s.times.size(); ++r ) {
            std::vector<std::string> row{ fmt( s.times[r], "%g" ) };
            const auto& fr = s.frames_abs[r];
            for ( int k = 0; k < s.slice_len; ++k )
                row.push_back( fmt( ( k < (int)fr.size() ) ? (double)fr[k] : 0.0, "%.6g" ) );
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

size_t AnalysisEngine::writeRadials( const std::string& dir ) const {
    size_t n = 0;
    for ( const auto& r : radials_ ) {
        if ( r.runtime_only || r.times.empty() ) continue;
        auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
        const int bins = r.profiles.empty() ? 0 : (int)r.profiles.front().size();
        std::vector<std::string> header{ "time_ps" };
        for ( int k = 0; k < bins; ++k ) header.push_back( "r_" + std::to_string( k ) );
        std::vector<std::vector<std::string>> rows;
        rows.reserve( r.times.size() );
        for ( size_t i = 0; i < r.times.size(); ++i ) {
            std::vector<std::string> row{ fmt( r.times[i], "%g" ) };
            const auto& prof = r.profiles[i];
            for ( int k = 0; k < bins; ++k )
                row.push_back( fmt( k < (int)prof.size() ? prof[(size_t)k] : 0.0, "%.10g" ) );
            rows.push_back( std::move( row ) );
        }
        const std::string fname = uniqueExportPath( dir, r.spec.matrix + "_" + r.spec.tag + "_radial.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }
    return n;
}

size_t AnalysisEngine::writeModes( const std::string& dir ) const {
    size_t n = 0;
    for ( const auto& md : modes_ ) {
        if ( md.runtime_only || md.times.empty() ) continue;
        auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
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
