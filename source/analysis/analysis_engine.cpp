/**
 * @file analysis_engine.cpp
 * @brief Configuration, runtime edits and the export driver of the analysis tracks.
 * Sampling lives in `analysis_sampling.cpp`, the batch compute pass in `analysis_compute.cpp` and the
 * CSV writers in `analysis_writers.cpp`.
 */

#include "analysis/analysis_engine.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <set>
#include <utility>

#include "analysis/vocabulary.hpp"
#include "misc/matrix_io.hpp"
#include "misc/print.hpp"
#include "system/definition/active_system.hpp"

namespace PHOENIX::Analysis {

namespace {

/**
 * @brief Validates and installs one observable's spec and parsed expression.
 * A scalar-key observable appends a column to scalar.txt, so a name colliding with
 * a built-in column would corrupt it: `t`, `index` and each state component's
 * `<name>_min` / `<name>_max` extrema are reserved.
 * @param[in] spec [const ObservableSpec&] Observable whose name and expression are checked.
 * @param[in,out] expr [ObservableExpr&] Receives the parsed expression.
 * @param[in,out] error [std::string&] Receives the failure message, appended to.
 * @return [bool] false with @p error appended on a reserved-name collision or a bad
 * expression, so a caller can skip just that one.
 */
bool prepareObservable( const ObservableSpec& spec, ObservableExpr& expr, std::string& error ) {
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

}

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
    periodic_x_ = src->periodicX();
    periodic_y_ = src->periodicY();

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
    p.series.is_complex = true;
    p.series.ts_mask    = SER_ABS;
    p.series.fft_mask   = componentMask( spec.comp );
    p.cfg.threshold_rel    = spec.peak_threshold;
    p.cfg.max_peaks        = spec.max_peaks;
    p.cfg.max_tracks       = spec.max_tracks;
    p.cfg.track_tolerance  = spec.track_tolerance;
    p.cfg.max_gap          = spec.max_gap;
    p.cfg.dump_scatter     = true;
    p.cfg.auto_track_new   = spec.auto_track;
    p.cfg.apply_smoothing  = spec.apply_smoothing;
    p.cfg.window_fn_type   = spec.window_fn;
    p.cfg.window_fn_sigma  = spec.window_sigma;
    p.cfg.window_fn_power  = spec.window_power;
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
    points_.push_back( std::move( p ) );
    return (int)points_.size() - 1;
}

int AnalysisEngine::addCut( const CutTrackSpec& spec ) {
    CutState c = makeCutState( spec );
    cuts_.push_back( std::move( c ) );
    return (int)cuts_.size() - 1;
}

int AnalysisEngine::addStats( const MatrixStatsSpec& spec ) {
    StatsState s;
    s.spec          = spec;
    s.series.matrix = spec.matrix;
    s.runtime_only  = true;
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
    PointState& p = points_[(std::size_t)index];
    const int v = std::max( 10, max_hist );
    p.spec.hist_window = v;
    p.series.max_hist  = v;
    p.series.trim();
    p.tracker.trimTo( v );
    ++p.version;
}

bool AnalysisEngine::pointAnalysis( int index, PointAnalysisView& out ) const {
    if ( index < 0 || index >= (int)points_.size() ) return false;
    const PointState& p = points_[(std::size_t)index];
    out.series      = &p.series;
    out.spectrum    = &p.spectrum;
    out.tracker     = &p.tracker;
    out.cfg         = &p.cfg;
    out.fft_enabled = p.spec.enable_fft;
    return true;
}

void AnalysisEngine::updatePointSpectrum( PointState& p ) {
    const int window = p.cfg.fft_window > 0 ? p.cfg.fft_window : p.spec.hist_window;
    PointSpectrum spec;
    if ( computePointSpectrum( p.series, window, p.cfg, spec ) )
        p.spectrum = std::move( spec );
    if ( p.spectrum.empty() ) return;
    p.tracker.update( p.series, p.spectrum, p.cfg );
    if ( p.spec.band && !p.series.times.empty() ) {
        const BandStats b = bandStats( p.spectrum, (float)p.spec.band_lo, (float)p.spec.band_hi );
        const CursorReadout c = cursorReadout( p.spectrum, (float)( 0.5 * ( p.spec.band_lo + p.spec.band_hi ) ) );
        p.band.t.push_back( p.series.times.back() );
        p.band.band_pow.push_back( b.band_pow );
        p.band.total_pow.push_back( b.total_pow );
        p.band.frac.push_back( b.frac );
        p.band.centroid.push_back( b.centroid );
        p.band.mag.push_back( c.valid ? c.mag : 0.0 );
        p.band.phase.push_back( c.valid ? c.phase : 0.0 );
    }
}

void AnalysisEngine::specFromConfig( PointTrackSpec& spec, const SpectralConfig& cfg ) {
    spec.peak_threshold  = cfg.threshold_rel;
    spec.max_peaks       = cfg.max_peaks;
    spec.max_tracks      = cfg.max_tracks;
    spec.track_tolerance = cfg.track_tolerance;
    spec.max_gap         = cfg.max_gap;
    spec.auto_track      = cfg.auto_track_new;
    spec.apply_smoothing = cfg.apply_smoothing;
    spec.window_fn       = cfg.window_fn_type;
    spec.window_sigma    = cfg.window_fn_sigma;
    spec.window_power    = cfg.window_fn_power;
}

void AnalysisEngine::setPointSpectral( int index, bool enable_fft, unsigned fft_mask,
                                       const SpectralConfig& cfg ) {
    if ( index < 0 || index >= (int)points_.size() ) return;
    PointState& p = points_[(std::size_t)index];
    if ( p.spec.enable_fft == enable_fft && p.series.fft_mask == fft_mask && p.cfg == cfg ) return;
    p.spec.enable_fft = enable_fft;
    p.series.fft_mask = fft_mask;
    p.cfg             = cfg;
    specFromConfig( p.spec, cfg );
    p.band            = BandSeries{};
    p.spectrum        = PointSpectrum{};
    if ( enable_fft ) updatePointSpectrum( p );
    ++p.version;
}

bool AnalysisEngine::addPointPeak( int index, const SpectralPeak& peak ) {
    if ( index < 0 || index >= (int)points_.size() ) return false;
    PointState& p = points_[(std::size_t)index];
    if ( p.series.times.empty() || !addPeakTrack( p.tracker, peak ) ) return false;
    p.tracker.tracks.back().t.back() = p.series.times.back();
    ++p.version;
    return true;
}

bool AnalysisEngine::removePointPeak( int index, float freq ) {
    if ( index < 0 || index >= (int)points_.size() ) return false;
    PointState& p = points_[(std::size_t)index];
    if ( !p.tracker.removeNear( freq, trackTolerance( p.cfg, p.spectrum ) ) ) return false;
    ++p.version;
    return true;
}

void AnalysisEngine::resetPointPeaks( int index ) {
    if ( index < 0 || index >= (int)points_.size() ) return;
    points_[(std::size_t)index].tracker.clear();
    ++points_[(std::size_t)index].version;
}

void AnalysisEngine::clearPointHistory( int index ) {
    if ( index < 0 || index >= (int)points_.size() ) return;
    PointState& p = points_[(std::size_t)index];
    p.series.clear();
    p.band     = BandSeries{};
    p.spectrum = PointSpectrum{};
    p.tracker.clear();
    ++p.version;
}

std::string AnalysisEngine::writePointFile( int index, PointFile kind, const std::string& dir ) const {
    if ( index < 0 || index >= (int)points_.size() ) return {};
    return writePointKind( points_[(std::size_t)index], kind, dir );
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
        if ( resolveModeReference( st.spec, ref, rerr ) ) {
            st.has_reference = true;
            st.ref_complex   = ref.complex;
            st.ref_cols      = ref.cols;
            st.ref_rows      = ref.rows;
            st.ref_c          = std::move( ref.cdata );
            st.ref_r          = std::move( ref.rdata );
        } else {
            error += "trackMode '" + st.spec.tag + "': cannot resolve reference '" +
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
        if ( o.spec.key != "scalar" || isFieldReducer( o.spec.reducer ) ) {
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
    topologies_.push_back( std::move( st ) );
    return (int)topologies_.size() - 1;
}

bool AnalysisEngine::resolveModeReference( const ModeTrackSpec& spec, PHOENIX::Output::MatrixData& out,
                                           std::string& err ) const {
    out = {};
    if ( spec.reference_source == "initial" ) {
        if ( !captureMatrix( spec.matrix, out ) ) err = "matrix '" + spec.matrix + "' is unavailable";
    } else if ( spec.reference_source == "envelope" ) {
        if ( !envelope_reference_ || !envelope_reference_( spec.reference_file, out ) )
            err = "envelope slot '" + spec.reference_file + "' is unknown or empty";
    } else if ( !PHOENIX::Output::readMatrixFile( spec.reference_file, out, err ) ) {
        return false;
    }
    return err.empty() && !out.empty();
}

void AnalysisEngine::setEnvelopeReferenceResolver( std::function<bool( const std::string&, PHOENIX::Output::MatrixData& )> resolver ) {
    envelope_reference_ = std::move( resolver );
}

void AnalysisEngine::exportSpecs( std::vector<PointTrackSpec>& points, std::vector<CutTrackSpec>& cuts,
                                  std::vector<MatrixStatsSpec>& stats, std::vector<TopologyTrackSpec>& topologies,
                                  std::vector<ModeTrackSpec>& modes ) const {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    points.clear();
    cuts.clear();
    stats.clear();
    topologies.clear();
    modes.clear();
    for ( const auto& p : points_ )     if ( !p.runtime_only ) points.push_back( p.spec );
    for ( const auto& c : cuts_ )       if ( !c.runtime_only ) cuts.push_back( c.spec );
    for ( const auto& s : stats_ )      if ( !s.runtime_only ) stats.push_back( s.spec );
    for ( const auto& t : topologies_ ) if ( !t.runtime_only ) topologies.push_back( t.spec );
    for ( const auto& m : modes_ )      if ( !m.runtime_only ) modes.push_back( m.spec );
}

int AnalysisEngine::addMode( const ModeTrackSpec& spec, const PHOENIX::Output::MatrixData* ref_in ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    ++structure_version_;
    ModeState st;
    st.spec         = spec;
    st.runtime_only = ( ref_in != nullptr );

    PHOENIX::Output::MatrixData file_ref;
    const PHOENIX::Output::MatrixData* ref = ref_in;
    if ( !ref ) {
        std::string rerr;
        if ( resolveModeReference( st.spec, file_ref, rerr ) )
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

bool AnalysisEngine::removePoint( int index ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    if ( index < 0 || index >= (int)points_.size() ) return false;
    ++structure_version_;
    points_.erase( points_.begin() + index );
    return true;
}

bool AnalysisEngine::removeCut( int index ) {
    std::lock_guard<std::mutex> slk( spec_mutex_ );
    if ( index < 0 || index >= (int)cuts_.size() ) return false;
    ++structure_version_;
    cuts_.erase( cuts_.begin() + index );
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

bool AnalysisEngine::observableField( int index, ObservableField& out ) const {
    std::lock_guard<std::mutex> lk( field_mutex_ );
    if ( index < 0 || index >= (int)observables_.size() ) return false;
    const ObservableState& o = observables_[(std::size_t)index];
    if ( o.field.empty() ) return false;
    if ( out.version != o.version ) {
        out.data    = o.field;
        out.n_c     = o.field_cols;
        out.n_r     = o.field_rows;
        out.time    = o.field_time;
        out.version = o.version;
    }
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

void AnalysisEngine::computeCutTransforms( CutState& c ) const {
    if ( !c.spec.enable_sfft && !c.spec.enable_tfft ) return;
    int off = 0, nf = 0, nc = 0;
    const std::vector<float> flat = cutDisplay( c.series, c.spec.hist_window, c.comp, &nf, &nc, &off );
    const double phys = ( c.spec.slice_axis == 0 ) ? Ly_ : Lx_;
    if ( c.spec.enable_sfft ) computeKymoSpatialFft( flat, nf, nc, phys, c.sfft );
    if ( c.spec.enable_tfft )
        computeKymoTemporalFft( flat, nf, nc, c.series.times, off, c.tfft );
}

void AnalysisEngine::setCutComponent( int index, CutComp comp ) {
    if ( index < 0 || index >= (int)cuts_.size() ) return;
    cuts_[(std::size_t)index].comp = comp;
}

void AnalysisEngine::setCutTrack( int index, bool on ) {
    if ( index < 0 || index >= (int)cuts_.size() ) return;
    cuts_[(std::size_t)index].spec.track_argmax = on;
}

size_t AnalysisEngine::writeCutFiles( int index, const std::string& dir ) {
    if ( index < 0 || index >= (int)cuts_.size() ) return 0;
    CutState& c = cuts_[(std::size_t)index];
    computeCutTransforms( c );
    return writeCut( c, dir );
}

size_t AnalysisEngine::finish( const std::string& out_dir ) {
    const std::string dir = out_dir + "/analysis";
    std::filesystem::create_directories( dir );
    size_t written = 0;
    for ( const auto& p : points_ ) {
        if ( p.runtime_only ) continue;
        written += writePoint( p, dir );
    }
    for ( auto& c : cuts_ ) {
        if ( c.runtime_only ) continue;
        computeCutTransforms( c );
        written += writeCut( c, dir );
    }
    for ( const auto& s : stats_ ) {
        if ( s.runtime_only ) continue;
        written += writeStats( s, dir );
    }
    written += writeObservables( dir );
    written += writeTopologies( dir );
    written += writeModes( dir );
    return written;
}

}
