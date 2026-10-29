#pragma once

/**
 * @file analysis_engine.hpp
 * @brief Headless analysis engine for PHOENIX::Analysis.
 *
 * Drives the same analysis core the GUI uses (series, spectral, kymograph,
 * matrix stats) from a run without any GUI. Constructed from the CLI-parsed
 * specs on SystemParameters, sampled once per output cadence by the simulation
 * session (under the display mutex, after the solver syncs its host mirrors),
 * and written to CSV on finish().
 *
 * The engine never touches the solver directly — it reads matrix data through a
 * MatrixSource supplied by the session, so it stays decoupled and testable.
 */

#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "analysis/kymograph.hpp"
#include "analysis/matrix_stats.hpp"
#include "analysis/observable_expr.hpp"
#include "analysis/series.hpp"
#include "analysis/spectral_analysis.hpp"
#include "analysis/topology.hpp"
#include "core/types.hpp"
#include "misc/matrix_io.hpp"

namespace PHOENIX::Analysis {

/** @brief CLI-parsed point-track specification (stored on SystemParameters). */
struct PointTrackSpec {
    std::string matrix;        ///< matrix name (see MatrixSource)
    int  col = 0, row = 0;     ///< pixel in the original matrix
    std::string tag;           ///< label for output files
    int  hist_window    = 1024;   ///< samples shown / FFT'd
    bool enable_fft     = true;   ///< record the point's spectrum
    float fft_interval_s = 0.5f;  ///< wall-clock recompute cadence (kept for parity)
    std::string comp    = "abs";  ///< primary display/FFT component
    Type::real peak_threshold = 0.05; ///< peak detection threshold (fraction of max)
    int   max_peaks     = 8;      ///< max detected peaks per point
    int   max_tracks    = 8;      ///< per-point track cap
    Type::real track_tolerance = 0.0; ///< 0 = auto
    int   max_gap       = 6;      ///< frames a track survives unmatched before dropping
    std::string out_suffix = "point"; ///< suffix for the output file names
};

/** @brief CLI-parsed line-cut specification. */
struct CutTrackSpec {
    std::string matrix;          ///< matrix name (see MatrixSource)
    int slice_axis  = 0;   ///< 0 = fixed col (vary row), 1 = fixed row (vary col)
    int slice_index = 0;         ///< column or row index in the original matrix
    std::string tag;             ///< label for output files
    int  hist_window   = 256;    ///< samples shown / FFT'd
    std::string comp   = "abs"; ///< CutComp :: Abs/Abs2/Re/Im/Arg
    bool enable_sfft   = true;   ///< compute the spatial FFT
    bool enable_tfft   = true;   ///< compute the temporal FFT
    float sfft_interval_s = 0.5f, tfft_interval_s = 0.5f; ///< parity only
    bool track_argmax  = true;   ///< record the per-frame argmax position
    std::string out_suffix = "cut"; ///< suffix for the output file names
};

/** @brief CLI-parsed per-matrix statistics specification. */
struct MatrixStatsSpec {
    std::string matrix;       ///< matrix name (see MatrixSource)
    std::string tag;          ///< label for output files
    int every     = 2;        ///< sample every N output-cadence hits
    std::string out_suffix = "stats"; ///< suffix for the output file names
};

/** @brief CLI/system-parsed observable specification (M6.2). */
struct ObservableSpec {
    std::string name;              ///< Observable name (scalar column / CSV stem).
    std::string reducer = "sum";   ///< sum | mean | max | min | absmax.
    std::string expression;        ///< Pointwise expression text.
    std::string key = "scalar";    ///< scalar (scalar.txt column) | analysis (CSV).
    int every = 1;                 ///< Sample every N cadence hits (analysis key only).
    std::string out_suffix = "observable"; ///< CSV filename component.
};

/** @brief One frequency/position-continuity vortex trajectory. */
struct VortexTrack {
    int    id = 0;                 ///< stable 1-based id within the track's topology series.
    int    charge = 0;             ///< charge of the tracked singularity.
    double last_x = 0.0, last_y = 0.0; ///< continuity anchor (physical position).
    double last_t = 0.0;           ///< time of the last matched sample.
    std::vector<double> t, x, y;   ///< per-sample trajectory (physical coords).
};

/** @brief CLI-parsed topological-charge specification (`--trackTopology`). */
struct TopologyTrackSpec {
    std::string matrix;            ///< Complex matrix name.
    std::string tag;               ///< Output label.
    double center_x = 0.0, center_y = 0.0; ///< Region centre (physical; default grid centre = 0).
    double radius = 0.0;           ///< Region radius (0 = whole grid; also selects the winding loop).
    int    min_radius = 1;         ///< Exclude singularities within N cells of the boundary.
    double threshold = 0.1;        ///< Reject candidates whose min corner amplitude is >= this.
    double min_dip = 0.0;          ///< >0: core must dip below this fraction of the surrounding amplitude.
    bool   core_local_min = true;  ///< accept a vortex only when its core is a local amplitude minimum.
    int    min_size = 0;           ///< reject clusters spanning fewer than N cells (0/1 = keep all).
    std::string comp = "complex";  ///< complex | abs | abs2 | re | im | arg (processing before winding).
    int every = 1;                 ///< Sample every N cadence hits.
    std::string out_suffix = "topology";
};

/** @brief CLI-parsed mode-projection specification (M6.5 `--trackMode`). */
struct ModeTrackSpec {
    std::string matrix;            ///< State matrix name.
    std::string reference_file;    ///< PHOENIX matrix file holding the reference mode.
    std::string tag;               ///< Output label.
    /**
     * @brief Field transform applied to the state before projection.
     *
     * `abs` (the documented default) / `abs2` / `re` / `im` (and the `real`/`imag`
     * aliases) first map the state to a real value, which is then projected onto the
     * (unchanged) complex reference; any other token keeps the raw complex field (the
     * behaviour before the selector was honoured). The state norm in the population
     * uses the transformed value, so the population stays in [0, 1]. The reference is
     * never transformed, and the reported overlap is <T(psi)|ref> with T the selected
     * transform; for the real transforms it is real up to rounding, so `phase` is 0 or pi.
     */
    std::string comp = "abs";
    int every = 1;                 ///< Sample every N cadence hits.
    std::string out_suffix = "mode";
};

/** @brief GUI/consumer read-only view of one observable's accumulated series. */
struct ObservableSeriesView {
    std::string name, reducer, key;
    const std::vector<double>* times  = nullptr;
    const std::vector<double>* values = nullptr;
};
/** @brief GUI/consumer read-only view of one topology track's accumulated series. */
struct TopologySeriesView {
    std::string matrix, tag;
    bool   has_region = false;             ///< true when a finite region/winding loop was set.
    double center_x = 0.0, center_y = 0.0; ///< region centre (physical).
    double radius = 0.0;                   ///< region radius (0 = whole grid).
    const std::vector<double>* times        = nullptr; ///< sample times (ps).
    const std::vector<double>* total_charge = nullptr; ///< sum of the kept vortices' charges.
    const std::vector<double>* vortex_count = nullptr; ///< vortex count in the region.
    const std::vector<double>* winding      = nullptr; ///< winding number of the region loop (0 when none).
    const std::vector<std::vector<Vortex>>* vortices = nullptr; ///< detected vortices per sample.
    const std::vector<VortexTrack>*         tracks   = nullptr; ///< continuity-tracked trajectories.
};
/** @brief GUI/consumer read-only view of one mode track's accumulated series. */
struct ModeSeriesView {
    std::string matrix, tag;
    bool has_reference = false;
    const std::vector<double>* times = nullptr, *pop = nullptr;
    const std::vector<double>* overlap_re = nullptr, *overlap_im = nullptr;
    const std::vector<double>* abs_overlap = nullptr, *phase = nullptr;
};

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
    /** @brief Whether the slice holds a usable snapshot. */
    bool   ok() const { return ( cdata || rdata ) && n > 0 && n_c > 0 && n_r > 0; }
};

/** @brief The four component vectors of one device-side line read. */
struct CutSamples {
    std::vector<float> abs, re, im, arg; ///< parallel component series (slice length)
};

/** @brief A fully-owned host snapshot the off-thread analysis worker computes against. */
struct AnalysisSnapshot {
    double                                             t = 0.0;  ///< simulation time of the snapshot
    std::map<std::string, PHOENIX::Output::MatrixData> matrices; ///< resolved matrix copies, by name
    std::map<std::string, double>                      scalars;  ///< resolved scalar values, by name
};

/**
 * @brief One unit of off-thread analysis work.
 *
 * The solver thread fills the due lists and the owned snapshot under the display
 * lock; the worker computes without holding any lock; the worker then appends the
 * results under the display lock. Because compute() runs unlocked it never holds
 * the display mutex while scanning a grid, so the solver's next batch is not
 * blocked. The structure version is captured at snapshot time and re-checked at
 * commit, so a GUI structural edit supersedes an in-flight batch.
 */
struct AnalysisBatch {
    double        t = 0.0;               ///< simulation time
    std::uint64_t structure_version = 0; ///< engine structure when the batch was built
    AnalysisSnapshot snapshot;           ///< owned host data
    std::vector<int> observables_due;    ///< observable indices due this tick
    std::vector<int> topologies_due;     ///< topology indices due this tick
    std::vector<int> modes_due;          ///< mode indices due this tick

    /** @brief One computed observable value. */
    struct ObservableResult { int index = -1; double value = 0.0; };
    /** @brief One computed topology sample: kept vortices + loop winding + association tolerance. */
    struct TopologyResult { int index = -1; double winding = 0.0, tol = 0.0; std::vector<Vortex> kept; };
    /** @brief One computed mode overlap row. */
    struct ModeResult { int index = -1; double re = 0.0, im = 0.0, abs = 0.0, phase = 0.0, pop = 0.0; };

    std::vector<ObservableResult> observables; ///< compute() output
    std::vector<TopologyResult>   topologies;  ///< compute() output
    std::vector<ModeResult>       modes;       ///< compute() output

    /** @brief Whether the batch has any due entity. */
    bool empty() const {
        return observables_due.empty() && topologies_due.empty() && modes_due.empty();
    }

    /** @brief Approximate owned-snapshot bytes, for the worker's memory budget. */
    std::size_t snapshotBytes() const {
        std::size_t bytes = 0;
        for ( const auto& entry : snapshot.matrices )
            bytes += entry.second.cdata.size() * sizeof( Type::complex )
                   + entry.second.rdata.size() * sizeof( Type::real );
        return bytes;
    }
};

/** @brief Transport abstraction: resolves a matrix name to a host snapshot. */
class MatrixSource {
   public:
    /** @brief Virtual destructor. */
    virtual ~MatrixSource() = default;
    /**
     * @brief Resolve a matrix name to a host snapshot. Implementation may require the
     * display lock to be held by the caller (the session holds it while sampling).
     */
    virtual bool resolve( const std::string& name, MatrixSlice& out ) const = 0;
    /**
     * @brief Optional device-side statistics for a matrix (min/max of |z|^2, Re
     * and Im, plus mean |z|). A source that cannot reduce on device returns false
     * and the caller falls back to the host strided scan of resolve().
     */
    virtual bool stats( const std::string& name, MatrixStatsFrame& out ) const {
        (void)name; (void)out; return false;
    }
    /**
     * @brief Whether stats() can reduce @p name on device without a full snapshot.
     * A source returns false when it would have to fall back to resolve().
     */
    virtual bool supportsStats( const std::string& name ) const {
        (void)name; return false;
    }
    /**
     * @brief Optional device-side single-element read for a point track. A source
     * that cannot read on device returns false and the caller falls back to the
     * host snapshot (resolve()).
     */
    virtual bool samplePoint( const std::string& name, int col, int row,
                              bool& is_complex, ScalarComponents& out ) const {
        (void)name; (void)col; (void)row; (void)is_complex; (void)out; return false;
    }
    /**
     * @brief Optional device-side line read for a cut track. Fills the parallel
     * component vectors (length = the slice length). Returns false to fall back.
     */
    virtual bool sampleCut( const std::string& name, int axis, int index, int len,
                            bool& is_complex, std::vector<float>& abs_f, std::vector<float>& re_f,
                            std::vector<float>& im_f, std::vector<float>& arg_f ) const {
        (void)name; (void)axis; (void)index; (void)len; (void)is_complex;
        (void)abs_f; (void)re_f; (void)im_f; (void)arg_f; return false;
    }
    /**
     * @brief Batched device point read: every `(col,row)` of one matrix in a
     *        single gather + readback. Defaults to looping samplePoint(), so a
     *        source without a batch path behaves exactly as before; a source
     *        that returns false makes the caller fall back per point.
     * @param out  one decomposed sample per coordinate, in input order.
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
     * @brief Batched device line read: every `(axis,index)` slice of one matrix
     *        in a single gather + readback. Defaults to looping sampleCut().
     * @param out  one CutSamples per slice, in input order.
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
    /** @brief Physical extent along the columns, in the matrix's length unit. */
    virtual double physLenX() const = 0;
    /** @brief Physical extent along the rows, in the matrix's length unit. */
    virtual double physLenY() const = 0;
};

/** @brief Headless analysis driver; see the file comment. */
class AnalysisEngine {
   public:
    /** @brief Construct an empty engine with no specs registered. */
    AnalysisEngine() = default;

    /** @brief Build the sampled series from the CLI specs. `src` must outlive the engine. */
    bool configure( std::vector<PointTrackSpec>   points,
                    std::vector<CutTrackSpec>     cuts,
                    std::vector<MatrixStatsSpec>  stats,
                    MatrixSource* src );

    /**
     * @brief Sample every registered point/cut/stats at the current time `t`. The caller
     * holds the display lock and has already synced host mirrors.
     *
     * The per-kind variants let the session drive each measurement channel on
     * its own cadence; `sample()` runs all three.
     */
    void sample( double t );
    /** @brief Sample only the point tracks. */
    void samplePoints( double t );
    /** @brief Sample only the line cuts. */
    void sampleCuts( double t );
    /** @brief Sample only the per-matrix stats (respecting each spec's `every`). */
    void sampleStats( double t );

    /**
     * @brief Register the observable specs (system-declared + runtime) and the
     *        topology / mode tracker specs.
     *
     * Parses each observable expression eagerly; a parse failure is reported
     * through @p error and skips that observable (the rest still run). Mode
     * specs load their reference file here; a failed read is reported too.
     */
    void setTrackers( std::vector<ObservableSpec>     observables,
                      std::vector<TopologyTrackSpec>  topologies,
                      std::vector<ModeTrackSpec>      modes,
                      std::string&                    error );

    /**
     * @brief Register one observable at runtime (GUI). Parses the expression and
     *        appends it. @return the observable index, or -1 on a parse failure
     *        (with the reason in @p error).
     */
    int addObservable( const ObservableSpec& spec, std::string& error );

    /**
     * @brief Scalar/parameter lookup used by observable expressions. Set by the
     * session from the live SystemParameters (re-read each sample, so timeline
     * edits are honoured).
     */
    void setScalarLookup( std::function<double( const std::string& )> lookup );

    /**
     * @brief Sample the observables (M6.2). `on_scalar` receives every
     * scalar-key observable's value; the session pushes them into the scalar
     * series so they land in scalar.txt. Analysis-key observables are
     * accumulated internally and written by finish().
     */
    void sampleObservables( double t, const std::function<void( const std::string&, double )>& on_scalar );

    /** @brief Sample the topology (vortex) tracks. */
    void sampleTopology( double t );
    /** @brief Sample the mode projections. */
    void sampleMode( double t );

    /**
     * @brief Off-thread analysis pipeline (E1 subplan 05).
     *
     * The observable/topology/mode CPU passes are O(N²) host scans. Instead of
     * running them on the solver thread, the session builds a batch on the solver
     * thread (collectDue + resolveSnapshot, both under the display lock), hands it
     * to the output worker which runs compute() unlocked, then commits the results
     * back under the display lock. The synchronous sampleObservables/Topology/Mode
     * wrappers below stay API-compatible and now run the same pipeline inline.
     */

    /** @brief Whether any observable/topology/mode is registered (the worker path). */
    bool hasOffThreadWork() const {
        return !observables_.empty() || !topologies_.empty() || !modes_.empty();
    }

    /**
     * @brief Advance the cadence counters and record the entities due this tick.
     * Solver thread, under the display lock.
     */
    void collectDue( AnalysisBatch& batch );

    /**
     * @brief Resolve the matrices and scalars the due entities need into owned host
     * copies. Solver thread, under the display lock: this is where the device
     * reads happen, so the worker never touches the device.
     */
    void resolveSnapshot( MatrixSource& src, AnalysisBatch& batch ) const;

    /** @brief Heavy host passes over the snapshot. No engine mutation; off-thread safe. */
    void compute( AnalysisBatch& batch ) const;

    /**
     * @brief Append the computed results under the display lock. Returns false (and
     * drops everything) when a structural edit invalidated the batch.
     */
    bool commit( const AnalysisBatch& batch,
                 const std::function<void( const std::string&, double )>& on_scalar );

    /** @brief Monotonic count of structural edits; used to supersede in-flight batches. */
    std::uint64_t structureVersion() const {
        return structure_version_;
    }

    /** @brief Append version of point track @p index (0 when out of range), for GUI copy gating. */
    std::uint64_t pointVersion( int index ) const;
    /** @brief Append version of line cut @p index (0 when out of range). */
    std::uint64_t cutVersion( int index ) const;
    /** @brief Append version of stats channel @p index (0 when out of range). */
    std::uint64_t statsVersion( int index ) const;

    /**
     * @brief Register a topology track at runtime (GUI). Sampled but never
     * written to CSV (`runtime_only`). Caller holds the display lock.
     * @return the entity index.
     */
    int addTopology( const TopologyTrackSpec& spec );

    /** @brief Remove topology track @p index (GUI). Caller holds the display lock. */
    bool removeTopology( int index );

    /**
     * @brief Replace topology track @p index's spec (GUI edit) and reset its
     *        accumulated series, since the region/processing changed.
     */
    bool updateTopology( int index, const TopologyTrackSpec& spec );

    /** @brief Copy topology track @p index's current spec (GUI edit form). */
    bool topologySpecAt( int index, TopologyTrackSpec& out ) const;

    /** @brief Remove mode track @p index (GUI). Caller holds the display lock. */
    bool removeMode( int index );

    /** @brief Remove observable @p index (GUI). Caller holds the display lock. */
    bool removeObservable( int index );
    /**
     * @brief Register a mode track at runtime (GUI).
     *
     * When @p ref is non-null the reference is taken in memory (envelope build /
     * snapshot / live state / history frame); otherwise `spec.reference_file` is
     * read. Sampled but never written to CSV (`runtime_only`).
     * @return the entity index.
     */
    int addMode( const ModeTrackSpec& spec, const PHOENIX::Output::MatrixData* ref = nullptr );

    /**
     * @brief Copy a resolved matrix snapshot into a standalone MatrixData (GUI
     *        reference source: live state). Caller holds the display lock.
     */
    bool captureMatrix( const std::string& name, PHOENIX::Output::MatrixData& out ) const;

    /** @brief Number of registered observables (including malformed-skipped? no — only valid). */
    int observableCount() const { return (int)observables_.size(); }
    /** @brief Read-only view of observable @p index (bounds-checked). */
    bool observableAt( int index, ObservableSeriesView& out ) const;
    /** @brief Number of registered topology tracks. */
    int topologyCount() const { return (int)topologies_.size(); }
    /** @brief Read-only view of topology track @p index (bounds-checked). */
    bool topologyAt( int index, TopologySeriesView& out ) const;
    /** @brief Number of registered mode tracks. */
    int modeCount() const { return (int)modes_.size(); }
    /** @brief Read-only view of mode track @p index (bounds-checked). */
    bool modeAt( int index, ModeSeriesView& out ) const;

    /**
     * @brief Write every accumulated series / spectrum / kymograph / stats /
     * observable / topology / mode table to CSV under `out_dir/analysis/`. Returns
     * the number of files written.
     */
    size_t finish( const std::string& out_dir );

    /** @brief Whether no point/cut/stats/observable/topology/mode spec is registered. */
    bool empty() const {
        return points_.empty() && cuts_.empty() && stats_.empty() && observables_.empty()
            && topologies_.empty() && modes_.empty();
    }

    /**
     * @brief Register a point track at runtime (GUI). Always appends a fresh
     * entity with an empty series. Thread-safety: the caller must hold the
     * display lock (the session samples under it).
     * @return the entity index.
     */
    int addPoint( const PointTrackSpec& spec );
    /** @brief Register a cut track at runtime (GUI). @return the entity index. */
    int addCut( const CutTrackSpec& spec );
    /** @brief Register a stats channel at runtime (GUI). @return the entity index. */
    int addStats( const MatrixStatsSpec& spec );
    /** @brief The point series at @p index (bounds-checked), or nullptr. */
    const PointSeries* pointAt( int index ) const;
    /** @brief The cut series at @p index (bounds-checked), or nullptr. */
    const CutSeries* cutAt( int index ) const;
    /** @brief The stats series at @p index (bounds-checked), or nullptr. */
    const MatrixStatsSeries* statsAt( int index ) const;
    /**
     * @brief Live-update a point entity's FIFO cap (the GUI "samples" control).
     * Caller holds the display lock; the series is trimmed to the new cap.
     */
    void setPointMaxHist( int index, int max_hist );
    /** @brief Live-update a cut entity's FIFO cap. Caller holds the display lock. */
    void setCutMaxHist( int index, int max_hist );
    /** @brief Whether @p name can be reduced on device (no full snapshot). */
    bool canStats( const std::string& name ) const { return src_ && src_->supportsStats( name ); }
    /** @brief Number of registered point tracks. */
    int pointCount() const { return (int)points_.size(); }
    /** @brief Number of registered cut tracks. */
    int cutCount() const { return (int)cuts_.size(); }
    /** @brief Number of registered stats channels. */
    int statsCount() const { return (int)stats_.size(); }

   private:
    /** @brief Per-point tracked state: its spec, recorded series, spectrum and tracker. */
    struct PointState {
        PointTrackSpec spec;   ///< the CLI spec this state was built from
        PointSeries    series; ///< recorded |z|/Re/Im/arg time series
        PointSpectrum  spectrum; ///< cached spectrum of the trailing window
        PeakTracker    tracker;  ///< frequency-continuation peak tracks
        SpectralConfig cfg;      ///< tunable spectral-analysis configuration
        bool runtime_only = false; ///< GUI-registered: sampled but never exported to CSV
        std::uint64_t version = 0; ///< bumped on every append (GUI copy gating)
    };
    /** @brief Per-cut tracked state: its spec, recorded frames and FFT caches. */
    struct CutState {
        CutTrackSpec     spec;   ///< the CLI spec this state was built from
        CutSeries        series; ///< recorded space-time frame series
        CutComp          comp = CutComp::Abs; ///< displayed/transformed component
        KymoSpatialFft   sfft;   ///< spatial FFT cache
        KymoTemporalFft  tfft;   ///< temporal FFT cache
        bool runtime_only = false; ///< GUI-registered: sampled but never exported to CSV
        std::uint64_t version = 0; ///< bumped on every append (GUI copy gating)
    };
    /** @brief Per-matrix stats state: its spec, recorded series and cadence counter. */
    struct StatsState {
        MatrixStatsSpec spec;    ///< the CLI spec this state was built from
        MatrixStatsSeries series; ///< FIFO ring of sampled stats frames
        int counter = 0;         ///< output-cadence hits since the last sample
        bool runtime_only = false; ///< GUI-registered: sampled but never exported to CSV
        std::uint64_t version = 0; ///< bumped on every append (GUI copy gating)
    };

    /** @brief Per-observable state: spec, parsed expression and accumulated series. */
    struct ObservableState {
        ObservableSpec       spec;    ///< the spec this state was built from
        ObservableExpr       expr;    ///< parsed expression (invalid => skipped)
        int                  counter = 0; ///< cadence counter (analysis key)
        std::vector<double>  times;   ///< analysis-key time series
        std::vector<double>  values;  ///< analysis-key value series
        std::uint64_t        version = 0; ///< bumped on every append
    };
    /** @brief Per-topology state: spec and accumulated charge/vortex series. */
    struct TopologyState {
        TopologyTrackSpec              spec;    ///< the spec this state was built from
        int                            counter = 0;
        std::vector<double>            times;         ///< sample times
        std::vector<double>            total_charge;  ///< sum of the charges of the kept vortices
        std::vector<double>            vortex_count;  ///< vortices in the region
        std::vector<double>            winding;       ///< winding of the region loop (0 if none)
        std::vector<std::vector<Vortex>> vortices;    ///< detected vortices per sample
        /**
         * @brief Continuity track id of each vortex, parallel to `vortices`.
         *
         * `vortex_track_ids[i][k]` is the `VortexTrack::id` that `vortices[i][k]` was
         * assigned to in commit(), so the per-vortex CSV can carry a real track column.
         */
        std::vector<std::vector<int>>  vortex_track_ids;
        std::vector<VortexTrack>       tracks;        ///< continuity-tracked trajectories
        int                            next_track_id = 1; ///< next trajectory id
        bool                           runtime_only = false; ///< GUI-added: never exported
        std::uint64_t                  version = 0;   ///< bumped on every append
    };
    /** @brief Per-mode state: spec and accumulated overlap rows. */
    struct ModeState {
        ModeTrackSpec        spec;    ///< the spec this state was built from
        int                  counter = 0;
        std::vector<double>  times, o_re, o_im, o_abs, o_phase, o_pop;
        bool                 has_reference = false; ///< reference loaded successfully
        std::vector<Type::complex> ref_c; ///< reference payload (complex)
        std::vector<Type::real>    ref_r; ///< reference payload (real)
        std::size_t          ref_cols = 0, ref_rows = 0; ///< reference shape (N_c x N_r)
        bool                 ref_complex = false;
        bool                 runtime_only = false; ///< GUI-added: never exported
        std::uint64_t        version = 0;   ///< bumped on every append
    };

    MatrixSource* src_ = nullptr; ///< transport used to resolve matrix snapshots
    double Lx_ = 0.0, Ly_ = 0.0;  ///< physical grid extent along columns / rows

    std::vector<PointState> points_; ///< registered point tracks
    std::vector<CutState>   cuts_;   ///< registered line cuts
    std::vector<StatsState> stats_;  ///< registered per-matrix stats
    std::vector<ObservableState> observables_; ///< registered observables
    std::vector<TopologyState>   topologies_;  ///< registered topology tracks
    std::vector<ModeState>       modes_;       ///< registered mode tracks

    std::function<double( const std::string& )> scalar_lookup_; ///< expression scalar source

    /**
     * @brief Bumped by every structural edit (configure/setTrackers/add/remove/update).
     * An in-flight worker batch whose captured version differs is dropped at commit,
     * because its entity indices may no longer mean the same thing.
     */
    std::uint64_t structure_version_ = 0;
    /**
     * @brief Serializes compute() against structural edits. compute() runs unlocked
     * on the worker and reads the spec/expression storage by index; a GUI edit that
     * reallocated a vector concurrently would be a data race. Structural edits hold
     * it (in addition to the display lock), so they wait for the in-flight scan.
     */
    mutable std::mutex spec_mutex_;

    /** @brief Per-kind cadence advance helpers, combined by collectDue(). */
    void collectDueObservables( AnalysisBatch& batch );
    void collectDueTopologies( AnalysisBatch& batch );
    void collectDueModes( AnalysisBatch& batch );

    /** @brief Build a point state from a spec (shared by configure() and addPoint()). */
    PointState makePointState( const PointTrackSpec& spec ) const;
    /** @brief Build a cut state from a spec (shared by configure() and addCut()). */
    CutState makeCutState( const CutTrackSpec& spec ) const;

    /** @brief Host-snapshot fallback for one point when the device batch fails. */
    bool hostSamplePoint( const std::string& matrix, int col, int row,
                          bool& is_complex, ScalarComponents& out ) const;
    /** @brief Host-snapshot fallback for one cut when the device batch fails. */
    bool hostSampleCut( const CutTrackSpec& spec, bool& is_complex,
                        std::vector<float>& abs_f, std::vector<float>& re_f,
                        std::vector<float>& im_f, std::vector<float>& arg_f ) const;

    /** @brief Map a component token to CutComp, falling back when unrecognised. */
    static CutComp parseComp( const std::string& s, CutComp fallback );
    /** @brief Write one point's series/spectrum to CSV; returns files written. */
    size_t writePoint( const PointState& p, const std::string& dir ) const;
    /** @brief Write one cut's series/kymograph to CSV; returns files written. */
    size_t writeCut( const CutState& c, const std::string& dir ) const;
    /** @brief Write one matrix's stats series to CSV; returns files written. */
    size_t writeStats( const StatsState& s, const std::string& dir ) const;
    /** @brief Write the analysis-key observable series to CSV; returns files written. */
    size_t writeObservables( const std::string& dir ) const;
    /** @brief Write the topology (charge + vortex) series to CSV; returns files written. */
    size_t writeTopologies( const std::string& dir ) const;
    /** @brief Write the mode-projection series to CSV; returns files written. */
    size_t writeModes( const std::string& dir ) const;
};

} // namespace PHOENIX::Analysis
