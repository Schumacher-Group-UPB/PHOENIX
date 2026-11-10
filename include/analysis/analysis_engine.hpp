#pragma once

/**
 * @file analysis_engine.hpp
 * @brief Headless driver for the series, spectral, kymograph and stats core.
 *
 * Samples through a caller-supplied MatrixSource and exports every accumulated
 * series to CSV on finish().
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

/**
 * @brief CLI-parsed point-track specification (stored on SystemParameters).
 */
struct PointTrackSpec {
    std::string matrix;        ///< matrix name (see MatrixSource)
    int  col = 0, row = 0;     ///< pixel in the original matrix
    std::string tag;           ///< label for output files
    int  hist_window    = 1024;   ///< samples shown / FFT'd
    bool enable_fft     = true;   ///< record the point's spectrum
    float fft_interval_s = 0.5f;  ///< wall-clock recompute cadence
    std::string comp    = "abs";  ///< primary display/FFT component
    Type::real peak_threshold = 0.05; ///< peak detection threshold (fraction of max)
    int   max_peaks     = 8;      ///< max detected peaks per point
    int   max_tracks    = 8;      ///< per-point track cap
    Type::real track_tolerance = 0.0; ///< 0 = auto
    int   max_gap       = 6;      ///< frames a track survives unmatched before dropping
    std::string out_suffix = "point"; ///< suffix for the output file names
};

/**
 * @brief CLI-parsed line-cut specification.
 */
struct CutTrackSpec {
    std::string matrix;          ///< matrix name (see MatrixSource)
    int slice_axis  = 0;   ///< 0 = fixed col (vary row), 1 = fixed row (vary col)
    int slice_index = 0;         ///< column or row index in the original matrix
    std::string tag;             ///< label for output files
    int  hist_window   = 256;    ///< samples shown / FFT'd
    std::string comp   = "abs"; ///< CutComp :: Abs/Abs2/Re/Im/Arg
    bool enable_sfft   = true;   ///< compute the spatial FFT
    bool enable_tfft   = true;   ///< compute the temporal FFT
    float sfft_interval_s = 0.5f, tfft_interval_s = 0.5f; ///< wall-clock recompute cadence
    bool track_argmax  = true;   ///< record the per-frame argmax position
    std::string out_suffix = "cut"; ///< suffix for the output file names
};

/**
 * @brief CLI-parsed per-matrix statistics specification.
 */
struct MatrixStatsSpec {
    std::string matrix;       ///< matrix name (see MatrixSource)
    std::string tag;          ///< label for output files
    int every     = 2;        ///< sample every N output-cadence hits
    std::string out_suffix = "stats"; ///< suffix for the output file names
};

/**
 * @brief A declared observable: reducer, expression and output destination.
 */
struct ObservableSpec {
    std::string name;              ///< Observable name (scalar column / CSV stem).
    std::string reducer = "sum";   ///< sum | mean | max | min | absmax.
    std::string expression;        ///< Pointwise expression text.
    std::string key = "scalar";    ///< scalar (scalar.txt column) | analysis (CSV).
    int every = 1;                 ///< Sample every N cadence hits (analysis key only).
    std::string out_suffix = "observable"; ///< CSV filename component.
};

/**
 * @brief One frequency/position-continuity vortex trajectory.
 */
struct VortexTrack {
    int    id = 0;                 ///< stable 1-based id within the track's topology series.
    int    charge = 0;             ///< charge of the tracked singularity.
    double last_x = 0.0, last_y = 0.0; ///< continuity anchor (physical position).
    double last_t = 0.0;           ///< time of the last matched sample.
    std::vector<double> t, x, y;   ///< per-sample trajectory (physical coords).
};

/**
 * @brief CLI-parsed topological-charge specification (`--trackTopology`).
 */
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
    std::string out_suffix = "topology"; ///< TODO
};

/**
 * @brief A declared mode projection and its reference source.
 */
struct ModeTrackSpec {
    std::string matrix;            ///< State matrix name.
    std::string reference_file;    ///< PHOENIX matrix file holding the reference mode.
    std::string tag;               ///< Output label.
    std::string comp = "abs"; ///< Transform applied to the state before projection: abs | abs2 | re | im. @note The reference is never transformed and the population norm uses the transformed state, so it stays in [0, 1]; with a real transform `phase` is 0 or pi.
    int every = 1;                 ///< Sample every N cadence hits.
    std::string out_suffix = "mode"; ///< TODO
};

/**
 * @brief GUI/consumer read-only view of one observable's accumulated series.
 */
struct ObservableSeriesView {
    std::string name, reducer, key; ///< TODO
    const std::vector<double>* times  = nullptr; ///< TODO
    const std::vector<double>* values = nullptr; ///< TODO
};
/**
 * @brief GUI/consumer read-only view of one topology track's accumulated series.
 */
struct TopologySeriesView {
    std::string matrix, tag; ///< TODO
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
/**
 * @brief GUI/consumer read-only view of one mode track's accumulated series.
 */
struct ModeSeriesView {
    std::string matrix, tag; ///< TODO
    bool has_reference = false; ///< TODO
    const std::vector<double>* times = nullptr, *pop = nullptr; ///< TODO
    const std::vector<double>* overlap_re = nullptr, *overlap_im = nullptr; ///< TODO
    const std::vector<double>* abs_overlap = nullptr, *phase = nullptr; ///< TODO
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
    /**
     * @brief Whether the slice holds a usable snapshot.
     * @return [bool] TODO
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
 * @brief A fully-owned host snapshot the off-thread analysis worker computes against.
 */
struct AnalysisSnapshot {
    double                                             t = 0.0;  ///< simulation time of the snapshot
    std::map<std::string, PHOENIX::Output::MatrixData> matrices; ///< resolved matrix copies, by name
    std::map<std::string, double>                      scalars;  ///< resolved scalar values, by name
};

/**
 * @brief One unit of off-thread analysis work.
 * The solver thread fills the due lists and snapshot under the display lock, the worker
 * computes without any lock, then commits under the display lock. A structure version
 * captured at snapshot time is re-checked at commit, so a GUI edit supersedes the batch.
 */
struct AnalysisBatch {
    double        t = 0.0;               ///< simulation time
    std::uint64_t structure_version = 0; ///< engine structure when the batch was built
    AnalysisSnapshot snapshot;           ///< owned host data
    std::vector<int> observables_due;    ///< observable indices due this tick
    std::vector<int> topologies_due;     ///< topology indices due this tick
    std::vector<int> modes_due;          ///< mode indices due this tick

    /**
     * @brief One computed observable value.
     */
    struct ObservableResult { int index = -1; double value = 0.0; };
    /**
     * @brief One computed topology sample: kept vortices + loop winding + association tolerance.
     */
    struct TopologyResult { int index = -1; double winding = 0.0, tol = 0.0; std::vector<Vortex> kept; };
    /**
     * @brief One computed mode overlap row.
     */
    struct ModeResult { int index = -1; double re = 0.0, im = 0.0, abs = 0.0, phase = 0.0, pop = 0.0; };

    std::vector<ObservableResult> observables; ///< compute() output
    std::vector<TopologyResult>   topologies;  ///< compute() output
    std::vector<ModeResult>       modes;       ///< compute() output

    /**
     * @brief Whether the batch has any due entity.
     * @return [bool] TODO
     */
    bool empty() const {
        return observables_due.empty() && topologies_due.empty() && modes_due.empty();
    }

    /**
     * @brief Approximate owned-snapshot bytes, for the worker's memory budget.
     * @return [std::size_t] TODO
     */
    std::size_t snapshotBytes() const {
        std::size_t bytes = 0;
        for ( const auto& entry : snapshot.matrices )
            bytes += entry.second.cdata.size() * sizeof( Type::complex )
                   + entry.second.rdata.size() * sizeof( Type::real );
        return bytes;
    }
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
     * @param[in] name [const std::string&] TODO
     * @param[in,out] out [MatrixSlice&] TODO
     * @return [bool] TODO
     * @note Implementations may require the caller to hold the display lock.
     */
    virtual bool resolve( const std::string& name, MatrixSlice& out ) const = 0;
    /**
     * @brief Optional device-side statistics for @p name.
     * @param[in] name [const std::string&] TODO
     * @param[in,out] out [MatrixStatsFrame&] TODO
     * @return [bool] false when the source cannot reduce on device; the caller then scans the
     * host snapshot instead.
     */
    virtual bool stats( const std::string& name, MatrixStatsFrame& out ) const {
        (void)name; (void)out; return false;
    }
    /**
     * @brief Whether stats() can reduce @p name on device.
     * @param[in] name [const std::string&] TODO
     * @return [bool] TODO
     */
    virtual bool supportsStats( const std::string& name ) const {
        (void)name; return false;
    }
    /**
     * @brief Optional device-side single-element read for a point track.
     * @param[in] name [const std::string&] TODO
     * @param[in] col [int] TODO
     * @param[in] row [int] TODO
     * @param[in,out] is_complex [bool&] TODO
     * @param[in,out] out [ScalarComponents&] TODO
     * @return [bool] false when the caller must fall back to the host snapshot.
     */
    virtual bool samplePoint( const std::string& name, int col, int row,
                              bool& is_complex, ScalarComponents& out ) const {
        (void)name; (void)col; (void)row; (void)is_complex; (void)out; return false;
    }
    /**
     * @brief Optional device-side line read for a cut track.
     * @param[in] name [const std::string&] TODO
     * @param[in] axis [int] TODO
     * @param[in] index [int] TODO
     * @param[in] len [int] TODO
     * @param[in,out] is_complex [bool&] TODO
     * @param[in,out] abs_f [std::vector<float>&] TODO
     * @param[in,out] re_f [std::vector<float>&] TODO
     * @param[in,out] im_f [std::vector<float>&] TODO
     * @param[in,out] arg_f [std::vector<float>&] TODO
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
     * @param[in] name [const std::string&] TODO
     * @param[in] coords [const std::vector<std::pair<int, int>>&] TODO
     * @param[in,out] is_complex [bool&] TODO
     * @param[in,out] out [std::vector<ScalarComponents>&] One decomposed sample per coordinate, in input order.
     * @return [bool] TODO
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
     * @param[in] name [const std::string&] TODO
     * @param[in] slices [const std::vector<std::pair<int, int>>&] TODO
     * @param[in,out] is_complex [bool&] TODO
     * @param[in,out] out [std::vector<CutSamples>&] One CutSamples per slice, in input order.
     * @return [bool] TODO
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
     * @return [double] TODO
     */
    virtual double physLenX() const = 0;
    /**
     * @brief Physical extent along the rows, in the matrix's length unit.
     * @return [double] TODO
     */
    virtual double physLenY() const = 0;
};

/**
 * @brief Headless analysis driver: configures, samples and exports the analysis series.
 */
class AnalysisEngine {
   public:
    /**
     * @brief Construct an empty engine with no specs registered.
     */
    AnalysisEngine() = default;

    /**
     * @brief Builds the sampled series from the CLI specs; @p src must outlive the engine.
     * @param[in] points [std::vector<PointTrackSpec>] TODO
     * @param[in] cuts [std::vector<CutTrackSpec>] TODO
     * @param[in] stats [std::vector<MatrixStatsSpec>] TODO
     * @param[in,out] src [MatrixSource*] TODO
     * @return [bool] false when no matrix source is supplied.
     */
    bool configure( std::vector<PointTrackSpec>   points,
                    std::vector<CutTrackSpec>     cuts,
                    std::vector<MatrixStatsSpec>  stats,
                    MatrixSource* src );

    /**
     * @brief Samples every registered point, cut and stats channel at @p t.
     * @param[in] t [double] TODO
     * @note The caller holds the display lock and has synced the host mirrors. The
     * per-kind variants below drive one channel on its own cadence.
     */
    void sample( double t );
    /**
     * @brief Samples every point that lacks a sample for this time.
     * Points are grouped by matrix so each matrix is gathered and read back once
     * rather than once per point; a failed device batch falls back to a host read.
     * @param[in] t [double] TODO
     */
    void samplePoints( double t );
    /**
     * @brief Samples every cut that lacks a frame for this time.
     * @param[in] t [double] TODO
     * @note The k-space and f-space transforms are left to finish(), because only the
     * CSV export consumes them.
     */
    void sampleCuts( double t );
    /**
     * @brief Samples each stats channel once its cadence counter comes due.
     * Prefers the device reduction and falls back to the strided host scan when the
     * source cannot reduce in place.
     * @param[in] t [double] TODO
     */
    void sampleStats( double t );

    /**
     * @brief Registers observables, topology tracks and mode tracks from CLI specs.
     * @param[in] observables [std::vector<ObservableSpec>] TODO
     * @param[in] topologies [std::vector<TopologyTrackSpec>] TODO
     * @param[in] modes [std::vector<ModeTrackSpec>] TODO
     * @param[in,out] error [std::string&] Set when an observable fails to parse or a mode reference fails to load;
     * that entity is skipped and the rest still run.
     * @note A rejected observable or an unreadable mode reference appends to @p error
     * and does not prevent the remaining specs from being registered.
     */
    void setTrackers( std::vector<ObservableSpec>     observables,
                      std::vector<TopologyTrackSpec>  topologies,
                      std::vector<ModeTrackSpec>      modes,
                      std::string&                    error );

    /**
     * @brief Parses and appends one observable at runtime (GUI).
     * @param[in] spec [const ObservableSpec&] TODO
     * @param[in,out] error [std::string&] TODO
     * @return [int] The observable index, or -1 with the reason in @p error.
     */
    int addObservable( const ObservableSpec& spec, std::string& error );

    /**
     * @brief Scalar lookup for observable expressions, re-read on every sample so
     * timeline edits are honoured.
     * @param[in] lookup [std::function<double( const std::string& )>] TODO
     */
    void setScalarLookup( std::function<double( const std::string& )> lookup );

    /**
     * @brief Runs one synchronous observable pass over the current state.
     * @param[in] t [double] TODO
     * @param[in] on_scalar [const std::function<void( const std::string&, double )>&] Receives each scalar-key value; analysis-key observables are
     * accumulated internally and written by finish().
     */
    void sampleObservables( double t, const std::function<void( const std::string&, double )>& on_scalar );

    /**
     * @brief Sample the topology (vortex) tracks.
     * @param[in] t [double] TODO
     */
    void sampleTopology( double t );
    /**
     * @brief Runs one synchronous mode-projection pass.
     * @param[in] t [double] TODO
     */
    void sampleMode( double t );

    /**
     * @brief Whether any observable/topology/mode is registered (the worker path).
     * @return [bool] TODO
     */
    bool hasOffThreadWork() const {
        return !observables_.empty() || !topologies_.empty() || !modes_.empty();
    }

    /**
     * @brief Advances the cadence counters and records the entities due this tick.
     * @param[in,out] batch [AnalysisBatch&] TODO
     * @note Solver thread, under the display lock.
     */
    void collectDue( AnalysisBatch& batch );

    /**
     * @brief Resolves the matrices and scalars the due entities need into owned copies.
     * @param[in,out] src [MatrixSource&] TODO
     * @param[in,out] batch [AnalysisBatch&] TODO
     * @note Solver thread, under the display lock: the device reads happen here, so the
     * worker never touches the device.
     * @note A declared-but-unallocated matrix simply contributes nothing this tick.
     */
    void resolveSnapshot( MatrixSource& src, AnalysisBatch& batch ) const;

    /**
     * @brief Heavy host passes over the snapshot; no engine mutation, off-thread safe.
     * Holds the spec lock for the whole pass: the spec vectors are read by index and a
     * structural edit on the GUI thread would otherwise reallocate them mid-pass.
     * @param[in,out] batch [AnalysisBatch&] TODO
     */
    void compute( AnalysisBatch& batch ) const;

    /**
     * @brief Appends the computed results under the display lock.
     * @param[in] batch [const AnalysisBatch&] TODO
     * @param[in] on_scalar [const std::function<void( const std::string&, double )>&] TODO
     * @return [bool] false, dropping everything, when a structural edit invalidated the batch.
     * @note Observable and mode times are stored float-quantised so the asynchronous
     * path matches the synchronous one exactly.
     */
    bool commit( const AnalysisBatch& batch,
                 const std::function<void( const std::string&, double )>& on_scalar );

    /**
     * @brief Monotonic count of structural edits; used to supersede in-flight batches.
     * @return [std::uint64_t] TODO
     */
    std::uint64_t structureVersion() const {
        return structure_version_;
    }

    /**
     * @brief Append version of point track @p index (0 when out of range), for GUI copy gating.
     * @param[in] index [int] TODO
     * @return [std::uint64_t] TODO
     */
    std::uint64_t pointVersion( int index ) const;
    /**
     * @brief Append version of line cut @p index (0 when out of range).
     * @param[in] index [int] TODO
     * @return [std::uint64_t] TODO
     */
    std::uint64_t cutVersion( int index ) const;
    /**
     * @brief Append version of stats channel @p index (0 when out of range).
     * @param[in] index [int] TODO
     * @return [std::uint64_t] TODO
     */
    std::uint64_t statsVersion( int index ) const;

    /**
     * @brief Registers a topology track at runtime (GUI); sampled but never exported.
     * @param[in] spec [const TopologyTrackSpec&] TODO
     * @return [int] the entity index.
     * @note The caller holds the display lock.
     */
    int addTopology( const TopologyTrackSpec& spec );

    /**
     * @brief Removes topology track @p index (GUI). The caller holds the display lock.
     * @param[in] index [int] TODO
     * @return [bool] TODO
     */
    bool removeTopology( int index );

    /**
     * @brief Replaces topology track @p index's spec and resets its accumulated series.
     * @param[in] index [int] TODO
     * @param[in] spec [const TopologyTrackSpec&] TODO
     * @return [bool] TODO
     */
    bool updateTopology( int index, const TopologyTrackSpec& spec );

    /**
     * @brief Copies topology track @p index's current spec into @p out (GUI edit form).
     * @param[in] index [int] TODO
     * @param[in,out] out [TopologyTrackSpec&] TODO
     * @return [bool] TODO
     */
    bool topologySpecAt( int index, TopologyTrackSpec& out ) const;

    /**
     * @brief Removes mode track @p index (GUI). The caller holds the display lock.
     * @param[in] index [int] TODO
     * @return [bool] TODO
     */
    bool removeMode( int index );

    /**
     * @brief Removes observable @p index (GUI). The caller holds the display lock.
     * @param[in] index [int] TODO
     * @return [bool] TODO
     */
    bool removeObservable( int index );
    /**
     * @brief Registers a mode track at runtime (GUI); sampled but never exported.
     * @param[in] spec [const ModeTrackSpec&] TODO
     * @param[in] ref [const PHOENIX::Output::MatrixData*] In-memory reference; when null, `spec.reference_file` is read instead.
     * @return [int] Index of the new track.
     */
    int addMode( const ModeTrackSpec& spec, const PHOENIX::Output::MatrixData* ref = nullptr );

    /**
     * @brief Copies a resolved matrix snapshot into standalone MatrixData (GUI reference source).
     * @param[in] name [const std::string&] TODO
     * @param[in,out] out [PHOENIX::Output::MatrixData&] TODO
     * @return [bool] false when the matrix is unavailable.
     * @note The caller holds the display lock.
     */
    bool captureMatrix( const std::string& name, PHOENIX::Output::MatrixData& out ) const;

    /**
     * @brief Number of registered observables.
     * @return [int] TODO
     */
    int observableCount() const { return (int)observables_.size(); }
    /**
     * @brief Fills a read-only view of one observable's series.
     * @param[in] index [int] TODO
     * @param[in,out] out [ObservableSeriesView&] TODO
     * @return [bool] TODO
     */
    bool observableAt( int index, ObservableSeriesView& out ) const;
    /**
     * @brief Number of registered topology tracks.
     * @return [int] TODO
     */
    int topologyCount() const { return (int)topologies_.size(); }
    /**
     * @brief Fills a read-only view of one topology track's series.
     * @param[in] index [int] TODO
     * @param[in,out] out [TopologySeriesView&] TODO
     * @return [bool] TODO
     */
    bool topologyAt( int index, TopologySeriesView& out ) const;
    /**
     * @brief Number of registered mode tracks.
     * @return [int] TODO
     */
    int modeCount() const { return (int)modes_.size(); }
    /**
     * @brief Fills a read-only view of one mode track's series.
     * @param[in] index [int] TODO
     * @param[in,out] out [ModeSeriesView&] TODO
     * @return [bool] TODO
     */
    bool modeAt( int index, ModeSeriesView& out ) const;

    /**
     * @brief Writes every accumulated series and table to CSV under `out_dir/analysis/`.
     * Exported cuts get their k-space and f-space transforms here, once over the final
     * trailing window; computing them per sample made a long run quadratic.
     * @param[in] out_dir [const std::string&] TODO
     * @return [size_t] the number of files written.
     */
    size_t finish( const std::string& out_dir );

    /**
     * @brief Whether no spec of any kind is registered.
     * @return [bool] TODO
     */
    bool empty() const {
        return points_.empty() && cuts_.empty() && stats_.empty() && observables_.empty()
            && topologies_.empty() && modes_.empty();
    }

    /**
     * @brief Registers a point track at runtime (GUI) with an empty series.
     * @param[in] spec [const PointTrackSpec&] TODO
     * @return [int] the entity index.
     * @note The caller holds the display lock.
     */
    int addPoint( const PointTrackSpec& spec );
    /**
     * @brief Registers a cut track at runtime (GUI).
     * @param[in] spec [const CutTrackSpec&] TODO
     * @return [int] Index of the new track.
     */
    int addCut( const CutTrackSpec& spec );
    /**
     * @brief Registers a stats channel at runtime (GUI).
     * @param[in] spec [const MatrixStatsSpec&] TODO
     * @return [int] Index of the new channel.
     */
    int addStats( const MatrixStatsSpec& spec );
    /**
     * @brief Returns the point series at @p index, or nullptr when out of range.
     * @param[in] index [int] TODO
     * @return [const PointSeries*] TODO
     */
    const PointSeries* pointAt( int index ) const;
    /**
     * @brief Returns the cut series at @p index, or nullptr when out of range.
     * @param[in] index [int] TODO
     * @return [const CutSeries*] TODO
     */
    const CutSeries* cutAt( int index ) const;
    /**
     * @brief Returns the stats series at @p index, or nullptr when out of range.
     * @param[in] index [int] TODO
     * @return [const MatrixStatsSeries*] TODO
     */
    const MatrixStatsSeries* statsAt( int index ) const;
    /**
     * @brief Live-updates a point entity's FIFO cap and trims its series to it.
     * @param[in] index [int] TODO
     * @param[in] max_hist [int] TODO
     * @note The caller holds the display lock.
     */
    void setPointMaxHist( int index, int max_hist );
    /**
     * @brief Live-updates a cut entity's FIFO cap.
     * @param[in] index [int] TODO
     * @param[in] max_hist [int] TODO
     * @note The caller holds the display lock.
     */
    void setCutMaxHist( int index, int max_hist );
    /**
     * @brief Whether @p name can be reduced on device (no full snapshot).
     * @param[in] name [const std::string&] TODO
     * @return [bool] TODO
     */
    bool canStats( const std::string& name ) const { return src_ && src_->supportsStats( name ); }
    /**
     * @brief Number of registered point tracks.
     * @return [int] TODO
     */
    int pointCount() const { return (int)points_.size(); }
    /**
     * @brief Number of registered cut tracks.
     * @return [int] TODO
     */
    int cutCount() const { return (int)cuts_.size(); }
    /**
     * @brief Number of registered stats channels.
     * @return [int] TODO
     */
    int statsCount() const { return (int)stats_.size(); }

   private:
    /**
     * @brief Per-point tracked state: its spec, recorded series, spectrum and tracker.
     */
    struct PointState {
        PointTrackSpec spec;   ///< the CLI spec this state was built from
        PointSeries    series; ///< recorded |z|/Re/Im/arg time series
        PointSpectrum  spectrum; ///< cached spectrum of the trailing window
        PeakTracker    tracker;  ///< frequency-continuation peak tracks
        SpectralConfig cfg;      ///< tunable spectral-analysis configuration
        bool runtime_only = false; ///< GUI-registered: sampled but never exported to CSV
        std::uint64_t version = 0; ///< bumped on every append (GUI copy gating)
    };
    /**
     * @brief Per-cut tracked state: its spec, recorded frames and FFT caches.
     */
    struct CutState {
        CutTrackSpec     spec;   ///< the CLI spec this state was built from
        CutSeries        series; ///< recorded space-time frame series
        CutComp          comp = CutComp::Abs; ///< displayed/transformed component
        KymoSpatialFft   sfft;   ///< spatial FFT cache
        KymoTemporalFft  tfft;   ///< temporal FFT cache
        bool runtime_only = false; ///< GUI-registered: sampled but never exported to CSV
        std::uint64_t version = 0; ///< bumped on every append (GUI copy gating)
    };
    /**
     * @brief Per-matrix stats state: its spec, recorded series and cadence counter.
     */
    struct StatsState {
        MatrixStatsSpec spec;    ///< the CLI spec this state was built from
        MatrixStatsSeries series; ///< FIFO ring of sampled stats frames
        int counter = 0;         ///< output-cadence hits since the last sample
        bool runtime_only = false; ///< GUI-registered: sampled but never exported to CSV
        std::uint64_t version = 0; ///< bumped on every append (GUI copy gating)
    };

    /**
     * @brief Per-observable state: spec, parsed expression and accumulated series.
     */
    struct ObservableState {
        ObservableSpec       spec;    ///< the spec this state was built from
        ObservableExpr       expr;    ///< parsed expression (invalid => skipped)
        int                  counter = 0; ///< cadence counter (analysis key)
        std::vector<double>  times;   ///< analysis-key time series
        std::vector<double>  values;  ///< analysis-key value series
        std::uint64_t        version = 0; ///< bumped on every append
    };
    /**
     * @brief Per-topology state: spec and accumulated charge/vortex series.
     */
    struct TopologyState {
        TopologyTrackSpec              spec;    ///< the spec this state was built from
        int                            counter = 0; ///< TODO
        std::vector<double>            times;         ///< sample times
        std::vector<double>            total_charge;  ///< sum of the charges of the kept vortices
        std::vector<double>            vortex_count;  ///< vortices in the region
        std::vector<double>            winding;       ///< winding of the region loop (0 if none)
        std::vector<std::vector<Vortex>> vortices;    ///< detected vortices per sample
        std::vector<std::vector<int>>  vortex_track_ids; ///< `VortexTrack::id` of each vortex, parallel to `vortices`, for the CSV track column.
        std::vector<VortexTrack>       tracks;        ///< continuity-tracked trajectories
        int                            next_track_id = 1; ///< next trajectory id
        bool                           runtime_only = false; ///< GUI-added: never exported
        std::uint64_t                  version = 0;   ///< bumped on every append
    };
    /**
     * @brief Per-mode state: spec and accumulated overlap rows.
     */
    struct ModeState {
        ModeTrackSpec        spec;    ///< the spec this state was built from
        int                  counter = 0; ///< TODO
        std::vector<double>  times, o_re, o_im, o_abs, o_phase, o_pop; ///< TODO
        bool                 has_reference = false; ///< reference loaded successfully
        std::vector<Type::complex> ref_c; ///< reference payload (complex)
        std::vector<Type::real>    ref_r; ///< reference payload (real)
        std::size_t          ref_cols = 0, ref_rows = 0; ///< reference shape (N_c x N_r)
        bool                 ref_complex = false; ///< TODO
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

    std::uint64_t structure_version_ = 0; ///< Bumped by every structural edit, so a batch built against an older structure is dropped at commit.
    mutable std::mutex spec_mutex_; ///< Serializes compute() against structural edits, which would otherwise reallocate the spec storage the unlocked worker reads.

    /**
     * @brief Per-kind cadence advance helpers, combined by collectDue().
     * @param[in,out] batch [AnalysisBatch&] TODO
     * @note A scalar-key observable emits once per stats tick regardless of @c every, so
     * its column stays row-aligned with the cached scalars.
     */
    void collectDueObservables( AnalysisBatch& batch );
    /**
     * @brief Queues every topology track whose cadence is due.
     * @param[in,out] batch [AnalysisBatch&] TODO
     * @note A scalar-key observable emits once per stats tick regardless of @c every, so
     * its column stays row-aligned with the cached scalars.
     */
    void collectDueTopologies( AnalysisBatch& batch );
    /**
     * @brief Queues every topology track whose cadence is due.
     * @param[in,out] batch [AnalysisBatch&] TODO
     * @note A scalar-key observable emits once per stats tick regardless of @c every, so
     * its column stays row-aligned with the cached scalars.
     */
    void collectDueModes( AnalysisBatch& batch );

    /**
     * @brief Initialises a point state, including its FFT component mask and peak config.
     * @param[in] spec [const PointTrackSpec&] TODO
     * @return [PointState] TODO
     * @note The complexity flag is provisional until the first resolve corrects it.
     */
    PointState makePointState( const PointTrackSpec& spec ) const;
    /**
     * @brief Builds a cut state from its spec.
     * @param[in] spec [const CutTrackSpec&] TODO
     * @return [CutState] TODO
     */
    CutState makeCutState( const CutTrackSpec& spec ) const;

    /**
     * @brief Reads and decomposes one point directly from a resolved host slice.
     * @param[in] matrix [const std::string&] TODO
     * @param[in] col [int] TODO
     * @param[in] row [int] TODO
     * @param[in,out] is_complex [bool&] TODO
     * @param[in,out] out [ScalarComponents&] TODO
     * @return [bool] false when the matrix or the coordinate is unavailable.
     */
    bool hostSamplePoint( const std::string& matrix, int col, int row,
                          bool& is_complex, ScalarComponents& out ) const;
    /**
     * @brief Slices one row or column of a resolved matrix into the four component rings.
     * @param[in] spec [const CutTrackSpec&] TODO
     * @param[in,out] is_complex [bool&] TODO
     * @param[in,out] abs_f [std::vector<float>&] TODO
     * @param[in,out] re_f [std::vector<float>&] TODO
     * @param[in,out] im_f [std::vector<float>&] TODO
     * @param[in,out] arg_f [std::vector<float>&] TODO
     * @return [bool] false when the matrix or the slice index is unavailable.
     * @note @c axis 0 varies the row with the column fixed, and vice versa.
     */
    bool hostSampleCut( const CutTrackSpec& spec, bool& is_complex,
                        std::vector<float>& abs_f, std::vector<float>& re_f,
                        std::vector<float>& im_f, std::vector<float>& arg_f ) const;

    /**
     * @brief Map a component token to CutComp, falling back when unrecognised.
     * @param[in] s [const std::string&] TODO
     * @param[in] fallback [CutComp] TODO
     * @return [CutComp] @p fallback for an unrecognised token; an empty token selects @c Abs.
     */
    static CutComp parseComp( const std::string& s, CutComp fallback );
    /**
     * @brief Write one point's series/spectrum to CSV; returns files written.
     * @param[in] p [const PointState&] TODO
     * @param[in] dir [const std::string&] TODO
     * @return [size_t] Number of files written.
     */
    size_t writePoint( const PointState& p, const std::string& dir ) const;
    /**
     * @brief Write one cut's series/kymograph to CSV; returns files written.
     * @param[in] c [const CutState&] TODO
     * @param[in] dir [const std::string&] TODO
     * @return [size_t] Number of files written.
     */
    size_t writeCut( const CutState& c, const std::string& dir ) const;
    /**
     * @brief Write one matrix's stats series to CSV; returns files written.
     * @param[in] s [const StatsState&] TODO
     * @param[in] dir [const std::string&] TODO
     * @return [size_t] 1 when a file was written, 0 when there is nothing to write.
     */
    size_t writeStats( const StatsState& s, const std::string& dir ) const;
    /**
     * @brief Write the analysis-key observable series to CSV; returns files written.
     * @param[in] dir [const std::string&] TODO
     * @return [size_t] Number of files written.
     */
    size_t writeObservables( const std::string& dir ) const;
    /**
     * @brief Write the topology (charge + vortex) series to CSV; returns files written.
     * @param[in] dir [const std::string&] TODO
     * @return [size_t] Number of files written.
     */
    size_t writeTopologies( const std::string& dir ) const;
    /**
     * @brief Write the mode-projection series to CSV; returns files written.
     * @param[in] dir [const std::string&] TODO
     * @return [size_t] Number of files written.
     */
    size_t writeModes( const std::string& dir ) const;
};

}
