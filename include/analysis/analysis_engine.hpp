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

#include "analysis/analysis_specs.hpp"
#include "analysis/kymograph.hpp"
#include "analysis/matrix_source.hpp"
#include "analysis/matrix_stats.hpp"
#include "analysis/observable_expr.hpp"
#include "analysis/series.hpp"
#include "analysis/spectral_analysis.hpp"
#include "analysis/topology.hpp"
#include "core/types.hpp"
#include "misc/matrix_io.hpp"

namespace PHOENIX::Analysis {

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
     * @brief One computed observable value, or the field of a `field` observable.
     */
    struct ObservableResult { int index = -1; double value = 0.0; std::vector<double> field; int n_c = 0, n_r = 0; };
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
     * @return [bool] True when no observable, topology or mode is due.
     */
    bool empty() const {
        return observables_due.empty() && topologies_due.empty() && modes_due.empty();
    }

    /**
     * @brief Approximate owned-snapshot bytes, for the worker's memory budget.
     * @return [std::size_t] Total bytes of the complex and real payloads of every matrix in the snapshot.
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
 * @brief Read-only view of one point's analysis state, valid while the display lock is held.
 */
struct PointAnalysisView {
    const PointSeries*    series   = nullptr; ///< recorded time series
    const PointSpectrum*  spectrum = nullptr; ///< spectrum of the trailing window
    const PeakTracker*    tracker  = nullptr; ///< peak tracks and scatter dump
    const SpectralConfig* cfg      = nullptr; ///< spectral settings in effect
    bool                  fft_enabled = false; ///< whether the spectrum is recomputed on every sample
};

/**
 * @brief The CSV files a tracked point can be exported as.
 */
enum class PointFile {
    Series,       ///< `_series.csv`: time, |z|, Re, Im, arg
    Spectrum,     ///< `_spectrum.csv`: frequency, magnitude, phase
    Peaks,        ///< `_peaks.csv`: every mapped track, one row per sample
    Scatter,      ///< `_scatter.csv`: every detected peak, unassociated
    Tracks,       ///< `_tracks.csv`: per-track chirp, growth, onset and linewidth
    DriftSpectra, ///< `_peakfft.csv`: spectrum of each track's frequency drift
    Band,         ///< `_band.csv`: band power, fraction and centroid per sample (needs the `band` keyword)
    Spacing,      ///< `_spacing.csv`: frequency spacing of every track pair (needs the `spacing` keyword)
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
     * @param[in] points [std::vector<PointTrackSpec>] Point-track specifications.
     * @param[in] cuts [std::vector<CutTrackSpec>] Line-cut specifications.
     * @param[in] stats [std::vector<MatrixStatsSpec>] Per-matrix statistics specifications.
     * @param[in,out] src [MatrixSource*] Matrix source the snapshot is resolved from.
     * @return [bool] false when no matrix source is supplied.
     */
    bool configure( std::vector<PointTrackSpec>   points,
                    std::vector<CutTrackSpec>     cuts,
                    std::vector<MatrixStatsSpec>  stats,
                    MatrixSource* src );

    /**
     * @brief Samples every registered point, cut and stats channel at @p t.
     * @param[in] t [double] Simulation time in ps.
     * @note The caller holds the display lock and has synced the host mirrors. The
     * per-kind variants below drive one channel on its own cadence.
     */
    void sample( double t );
    /**
     * @brief Samples every point that lacks a sample for this time.
     * Points are grouped by matrix so each matrix is gathered and read back once
     * rather than once per point; a failed device batch falls back to a host read.
     * @param[in] t [double] Simulation time in ps.
     */
    void samplePoints( double t );
    /**
     * @brief Samples every cut that lacks a frame for this time.
     * @param[in] t [double] Simulation time in ps.
     * @note The k-space and f-space transforms are left to finish(), because only the
     * CSV export consumes them.
     */
    void sampleCuts( double t );
    /**
     * @brief Samples each stats channel once its cadence counter comes due.
     * Prefers the device reduction and falls back to the strided host scan when the
     * source cannot reduce in place.
     * @param[in] t [double] Simulation time in ps.
     */
    void sampleStats( double t );

    /**
     * @brief Registers observables, topology tracks and mode tracks from CLI specs.
     * @param[in] observables [std::vector<ObservableSpec>] Observable specifications.
     * @param[in] topologies [std::vector<TopologyTrackSpec>] Topology-track specifications.
     * @param[in] modes [std::vector<ModeTrackSpec>] Mode-track specifications.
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
     * @param[in] spec [const ObservableSpec&] Observable to parse and append.
     * @param[in,out] error [std::string&] Receives the parse failure message.
     * @return [int] The observable index, or -1 with the reason in @p error.
     */
    int addObservable( const ObservableSpec& spec, std::string& error );

    /**
     * @brief Scalar lookup for observable expressions, re-read on every sample so
     * timeline edits are honoured.
     * @param[in] lookup [std::function<double( const std::string& )>] Callback returning the current value of a named scalar.
     */
    void setScalarLookup( std::function<double( const std::string& )> lookup );

    /**
     * @brief Runs one synchronous observable pass over the current state.
     * @param[in] t [double] Simulation time in ps.
     * @param[in] on_scalar [const std::function<void( const std::string&, double )>&] Receives each scalar-key value; analysis-key observables are
     * accumulated internally and written by finish().
     */
    void sampleObservables( double t, const std::function<void( const std::string&, double )>& on_scalar );

    /**
     * @brief Sample the topology (vortex) tracks.
     * @param[in] t [double] Simulation time in ps.
     */
    void sampleTopology( double t );
    /**
     * @brief Runs one synchronous mode-projection pass.
     * @param[in] t [double] Simulation time in ps.
     */
    void sampleMode( double t );

    /**
     * @brief Whether any observable/topology/mode is registered (the worker path).
     * @return [bool] True when at least one observable, topology or mode track is registered.
     */
    bool hasOffThreadWork() const {
        return !observables_.empty() || !topologies_.empty() || !modes_.empty();
    }

    /**
     * @brief Advances the cadence counters and records the entities due this tick.
     * @param[in,out] batch [AnalysisBatch&] Batch holding the due lists, the snapshot and the results.
     * @note Solver thread, under the display lock.
     */
    void collectDue( AnalysisBatch& batch );

    /**
     * @brief Resolves the matrices and scalars the due entities need into owned copies.
     * @param[in,out] src [MatrixSource&] Matrix source the snapshot is resolved from.
     * @param[in,out] batch [AnalysisBatch&] Batch holding the due lists, the snapshot and the results.
     * @note Solver thread, under the display lock: the device reads happen here, so the
     * worker never touches the device.
     * @note A declared-but-unallocated matrix simply contributes nothing this tick.
     */
    void resolveSnapshot( MatrixSource& src, AnalysisBatch& batch ) const;

    /**
     * @brief Heavy host passes over the snapshot; no engine mutation, off-thread safe.
     * Holds the spec lock for the whole pass: the spec vectors are read by index and a
     * structural edit on the GUI thread would otherwise reallocate them mid-pass.
     * @param[in,out] batch [AnalysisBatch&] Batch holding the due lists, the snapshot and the results.
     */
    void compute( AnalysisBatch& batch ) const;

    /**
     * @brief Appends the computed results under the display lock.
     * @param[in] batch [const AnalysisBatch&] Batch computed by compute().
     * @param[in] on_scalar [const std::function<void( const std::string&, double )>&] Receives each scalar-key value as (name, value).
     * @return [bool] false, dropping everything, when a structural edit invalidated the batch.
     * @note Observable and mode times are stored float-quantised so the asynchronous
     * path matches the synchronous one exactly.
     */
    bool commit( const AnalysisBatch& batch,
                 const std::function<void( const std::string&, double )>& on_scalar );

    /**
     * @brief Monotonic count of structural edits; used to supersede in-flight batches.
     * @return [std::uint64_t] The current structure version.
     */
    std::uint64_t structureVersion() const {
        return structure_version_;
    }

    /**
     * @brief Append version of point track @p index (0 when out of range), for GUI copy gating.
     * @param[in] index [int] Zero-based index of the entity.
     * @return [std::uint64_t] The append counter of the point track, or 0 when @p index is out of range.
     */
    std::uint64_t pointVersion( int index ) const;
    /**
     * @brief Append version of line cut @p index (0 when out of range).
     * @param[in] index [int] Zero-based index of the entity.
     * @return [std::uint64_t] The append counter of the line cut, or 0 when @p index is out of range.
     */
    std::uint64_t cutVersion( int index ) const;
    /**
     * @brief Append version of stats channel @p index (0 when out of range).
     * @param[in] index [int] Zero-based index of the entity.
     * @return [std::uint64_t] The append counter of the stats channel, or 0 when @p index is out of range.
     */
    std::uint64_t statsVersion( int index ) const;

    /**
     * @brief Copies the specs that belong to the run (every entity that is not a transient preview).
     * The result is what `toRunstring()` emits, so a GUI-defined tracker replays headless.
     * Spectral and history settings edited in the GUI are reflected in the point specs.
     * @param[out] points [std::vector<PointTrackSpec>&] Receives the point specs.
     * @param[out] cuts [std::vector<CutTrackSpec>&] Receives the cut specs.
     * @param[out] stats [std::vector<MatrixStatsSpec>&] Receives the stats specs.
     * @param[out] topologies [std::vector<TopologyTrackSpec>&] Receives the topology specs.
     * @param[out] modes [std::vector<ModeTrackSpec>&] Receives the mode specs whose reference is replayable (file, initial, envelope).
     */
    void exportSpecs( std::vector<PointTrackSpec>& points, std::vector<CutTrackSpec>& cuts,
                      std::vector<MatrixStatsSpec>& stats, std::vector<TopologyTrackSpec>& topologies,
                      std::vector<ModeTrackSpec>& modes ) const;

    /**
     * @brief Installs the evaluator behind the `envelope` mode-reference source.
     * @param[in] resolver [std::function<bool( const std::string&, PHOENIX::Output::MatrixData& )>] Evaluates the named envelope slot on the run grid into the matrix; returns false for an unknown or empty slot.
     */
    void setEnvelopeReferenceResolver( std::function<bool( const std::string&, PHOENIX::Output::MatrixData& )> resolver );

    /**
     * @brief Registers a topology track at runtime (GUI); exported with the run like a CLI track.
     * @param[in] spec [const TopologyTrackSpec&] Topology track to register.
     * @return [int] the entity index.
     * @note The caller holds the display lock.
     */
    int addTopology( const TopologyTrackSpec& spec );

    /**
     * @brief Removes topology track @p index (GUI). The caller holds the display lock.
     * @param[in] index [int] Zero-based index of the entity.
     * @return [bool] True when the track existed and was removed.
     */
    bool removeTopology( int index );

    /**
     * @brief Replaces topology track @p index's spec and resets its accumulated series.
     * @param[in] index [int] Zero-based index of the entity.
     * @param[in] spec [const TopologyTrackSpec&] Replacement specification.
     * @return [bool] True when the track existed and was replaced.
     */
    bool updateTopology( int index, const TopologyTrackSpec& spec );

    /**
     * @brief Copies topology track @p index's current spec into @p out (GUI edit form).
     * @param[in] index [int] Zero-based index of the entity.
     * @param[in,out] out [TopologyTrackSpec&] Receives the specification of the track.
     * @return [bool] True when @p index is valid and @p out was filled.
     */
    bool topologySpecAt( int index, TopologyTrackSpec& out ) const;

    /**
     * @brief Removes point track @p index (GUI), so it is no longer sampled or exported. Later indices shift down by one.
     * @param[in] index [int] Zero-based index of the point.
     * @return [bool] True when the point existed and was removed.
     * @note The caller holds the display lock and adjusts the indices it keeps.
     */
    bool removePoint( int index );
    /**
     * @brief Removes cut track @p index (GUI); see removePoint().
     * @param[in] index [int] Zero-based index of the cut.
     * @return [bool] True when the cut existed and was removed.
     */
    bool removeCut( int index );

    /**
     * @brief Removes mode track @p index (GUI). The caller holds the display lock.
     * @param[in] index [int] Zero-based index of the entity.
     * @return [bool] True when the track existed and was removed.
     */
    bool removeMode( int index );

    /**
     * @brief Removes observable @p index (GUI). The caller holds the display lock.
     * @param[in] index [int] Zero-based index of the entity.
     * @return [bool] True when the observable existed and was removed.
     */
    bool removeObservable( int index );
    /**
     * @brief Registers a mode track at runtime (GUI).
     * @param[in] spec [const ModeTrackSpec&] Mode track to register.
     * @param[in] ref [const PHOENIX::Output::MatrixData*] In-memory reference; when null, the reference named by `spec` is resolved instead. A track with an in-memory reference cannot be written as a clause and stays a transient preview.
     * @return [int] Index of the new track.
     */
    int addMode( const ModeTrackSpec& spec, const PHOENIX::Output::MatrixData* ref = nullptr );

    /**
     * @brief Copies a resolved matrix snapshot into standalone MatrixData (GUI reference source).
     * @param[in] name [const std::string&] Matrix name as known to the source.
     * @param[in,out] out [PHOENIX::Output::MatrixData&] Receives the shape and payload of the snapshot.
     * @return [bool] false when the matrix is unavailable.
     * @note The caller holds the display lock.
     */
    bool captureMatrix( const std::string& name, PHOENIX::Output::MatrixData& out ) const;

    /**
     * @brief Number of registered observables.
     * @return [int] Number of observables.
     */
    int observableCount() const { return (int)observables_.size(); }
    /**
     * @brief Fills a read-only view of one observable's series.
     * @param[in] index [int] Zero-based index of the entity.
     * @param[in,out] out [ObservableSeriesView&] Receives the name, reducer, key and series pointers.
     * @return [bool] True when @p index is valid and @p out was filled.
     */
    bool observableAt( int index, ObservableSeriesView& out ) const;
    /**
     * @brief Copies the latest field of a `field` observable; safe from any thread.
     * The copy is skipped when @p out already holds the current sample, so a display can poll
     * every frame and re-upload only when `out.version` changed.
     * @param[in] index [int] Zero-based observable index.
     * @param[in,out] out [ObservableField&] Receives the field; its buffer is reused.
     * @return [bool] True when @p index is a `field` observable that has produced at least one field and @p out is current.
     */
    bool observableField( int index, ObservableField& out ) const;
    /**
     * @brief Sets the directory every `field` observable sample is written to; empty disables the files.
     * @param[in] dir [const std::string&] Output directory, created on the first write.
     */
    void setFieldOutputDir( const std::string& dir ) { field_dir_ = dir; }
    /**
     * @brief Number of registered topology tracks.
     * @return [int] Number of topology tracks.
     */
    int topologyCount() const { return (int)topologies_.size(); }
    /**
     * @brief Fills a read-only view of one topology track's series.
     * @param[in] index [int] Zero-based index of the entity.
     * @param[in,out] out [TopologySeriesView&] Receives the region description and series pointers.
     * @return [bool] True when @p index is valid and @p out was filled.
     */
    bool topologyAt( int index, TopologySeriesView& out ) const;
    /**
     * @brief Number of registered mode tracks.
     * @return [int] Number of mode tracks.
     */
    int modeCount() const { return (int)modes_.size(); }
    /**
     * @brief Fills a read-only view of one mode track's series.
     * @param[in] index [int] Zero-based index of the entity.
     * @param[in,out] out [ModeSeriesView&] Receives the overlap series pointers.
     * @return [bool] True when @p index is valid and @p out was filled.
     */
    bool modeAt( int index, ModeSeriesView& out ) const;

    /**
     * @brief Writes every accumulated series and table to CSV under `out_dir/analysis/`.
     * Exported cuts get their k-space and f-space transforms here, once over the final
     * trailing window; computing them per sample made a long run quadratic.
     * @param[in] out_dir [const std::string&] Output directory; the files go under `out_dir/analysis/`.
     * @return [size_t] the number of files written.
     */
    size_t finish( const std::string& out_dir );

    /**
     * @brief Whether no spec of any kind is registered.
     * @return [bool] True when no point, cut, stats, observable, topology or mode is registered.
     */
    bool empty() const {
        return points_.empty() && cuts_.empty() && stats_.empty() && observables_.empty()
            && topologies_.empty() && modes_.empty();
    }

    /**
     * @brief Registers a point track at runtime (GUI) with an empty series, exported with the run like a CLI track.
     * @param[in] spec [const PointTrackSpec&] Point track to register.
     * @return [int] the entity index.
     * @note The caller holds the display lock.
     */
    int addPoint( const PointTrackSpec& spec );
    /**
     * @brief Fills @p out with the analysis state of point @p index.
     * @param[in] index [int] Zero-based index of the point.
     * @param[out] out [PointAnalysisView&] Receives pointers into the engine; untouched when @p index is out of range.
     * @return [bool] false when @p index is out of range.
     * @note The caller holds the display lock for as long as it uses the pointers.
     */
    bool pointAnalysis( int index, PointAnalysisView& out ) const;
    /**
     * @brief Applies spectral settings to a point and recomputes its spectrum at once.
     * Nothing changes, and nothing is recomputed, when the arguments equal the current state.
     * @param[in] index [int] Zero-based index of the point.
     * @param[in] enable_fft [bool] Whether the spectrum and peak tracker advance on every sample.
     * @param[in] fft_mask [unsigned] SeriesComp bits selecting the spectrum components.
     * @param[in] cfg [const SpectralConfig&] Window, peak-detection and tracking settings.
     * @note The caller holds the display lock.
     */
    void setPointSpectral( int index, bool enable_fft, unsigned fft_mask, const SpectralConfig& cfg );
    /**
     * @brief Starts a mapped track at @p peak, stamped with the point's latest sample time.
     * @param[in] index [int] Zero-based index of the point.
     * @param[in] peak [const SpectralPeak&] Peak that seeds the track.
     * @return [bool] false when the point has no samples yet or its track cap is reached.
     * @note The caller holds the display lock.
     */
    bool addPointPeak( int index, const SpectralPeak& peak );
    /**
     * @brief Stops following the peak near @p freq.
     * @param[in] index [int] Zero-based index of the point.
     * @param[in] freq [float] Peak frequency (1/ps); matched within the point's tracking tolerance.
     * @return [bool] true when a track was removed.
     * @note The caller holds the display lock.
     */
    bool removePointPeak( int index, float freq );
    /**
     * @brief Drops every mapped track and the scatter dump of a point.
     * @param[in] index [int] Zero-based index of the point.
     * @note The caller holds the display lock.
     */
    void resetPointPeaks( int index );
    /**
     * @brief Empties a point's series, spectrum and tracker but keeps the point.
     * @param[in] index [int] Zero-based index of the point.
     * @note The caller holds the display lock.
     */
    void clearPointHistory( int index );
    /**
     * @brief Writes one CSV file of a point.
     * @param[in] index [int] Zero-based index of the point.
     * @param[in] kind [PointFile] File to write.
     * @param[in] dir [const std::string&] Existing target directory.
     * @return [std::string] Path written, or empty when the point has nothing to write for @p kind or the file cannot be opened.
     * @note The caller holds the display lock.
     */
    std::string writePointFile( int index, PointFile kind, const std::string& dir ) const;
    /**
     * @brief Registers a cut track at runtime (GUI), exported with the run like a CLI track.
     * @param[in] spec [const CutTrackSpec&] Cut track to register.
     * @return [int] Index of the new track.
     */
    int addCut( const CutTrackSpec& spec );
    /**
     * @brief Writes a topology track's charge (`_topology.csv`) and vortex (`_vortices.csv`) CSVs, as finish() does for a CLI track.
     * @param[in] index [int] Zero-based index of the topology track.
     * @param[in] dir [const std::string&] Existing target directory.
     * @return [size_t] Number of files written.
     * @note The caller holds the display lock.
     */
    size_t writeTopologyFiles( int index, const std::string& dir ) const;
    /**
     * @brief Selects the component a cut's kymograph and its transforms use.
     * @param[in] index [int] Zero-based index of the cut.
     * @param[in] comp [CutComp] Component written to the kymograph file and transformed by the exports.
     * @note The caller holds the display lock.
     */
    void setCutComponent( int index, CutComp comp );
    /**
     * @brief Selects whether a cut's export also writes the per-frame argmax track (`_argmax.csv`).
     * @param[in] index [int] Zero-based index of the cut.
     * @param[in] on [bool] True to write the track.
     * @note The caller holds the display lock.
     */
    void setCutTrack( int index, bool on );
    /**
     * @brief Writes a cut's kymograph, k-FFT and f-FFT CSVs, computing the transforms for the retained window first.
     * Same files, columns and formatting as finish() writes for a CLI cut.
     * @param[in] index [int] Zero-based index of the cut.
     * @param[in] dir [const std::string&] Existing target directory.
     * @return [size_t] Number of files written.
     * @note The caller holds the display lock.
     */
    size_t writeCutFiles( int index, const std::string& dir );
    /**
     * @brief Registers a stats channel at runtime (GUI) as a transient preview that is never exported.
     * @param[in] spec [const MatrixStatsSpec&] Stats channel to register.
     * @return [int] Index of the new channel.
     */
    int addStats( const MatrixStatsSpec& spec );
    /**
     * @brief Returns the point series at @p index, or nullptr when out of range.
     * @param[in] index [int] Zero-based index of the entity.
     * @return [const PointSeries*] The series, or nullptr when @p index is out of range.
     */
    const PointSeries* pointAt( int index ) const;
    /**
     * @brief Returns the cut series at @p index, or nullptr when out of range.
     * @param[in] index [int] Zero-based index of the entity.
     * @return [const CutSeries*] The series, or nullptr when @p index is out of range.
     */
    const CutSeries* cutAt( int index ) const;
    /**
     * @brief Returns the stats series at @p index, or nullptr when out of range.
     * @param[in] index [int] Zero-based index of the entity.
     * @return [const MatrixStatsSeries*] The series, or nullptr when @p index is out of range.
     */
    const MatrixStatsSeries* statsAt( int index ) const;
    /**
     * @brief Live-updates a point entity's FIFO cap and trims its series to it.
     * @param[in] index [int] Zero-based index of the entity.
     * @param[in] max_hist [int] New cap on the number of retained samples.
     * @note The caller holds the display lock.
     */
    void setPointMaxHist( int index, int max_hist );
    /**
     * @brief Live-updates a cut entity's FIFO cap.
     * @param[in] index [int] Zero-based index of the entity.
     * @param[in] max_hist [int] New cap on the number of retained samples.
     * @note The caller holds the display lock.
     */
    void setCutMaxHist( int index, int max_hist );
    /**
     * @brief Whether @p name can be reduced on device (no full snapshot).
     * @param[in] name [const std::string&] Matrix name as known to the source.
     * @return [bool] True when a source is set and it can reduce @p name on device.
     */
    bool canStats( const std::string& name ) const { return src_ && src_->supportsStats( name ); }
    /**
     * @brief Number of registered point tracks.
     * @return [int] Number of point tracks.
     */
    int pointCount() const { return (int)points_.size(); }
    /**
     * @brief Number of registered cut tracks.
     * @return [int] Number of cut tracks.
     */
    int cutCount() const { return (int)cuts_.size(); }
    /**
     * @brief Number of registered stats channels.
     * @return [int] Number of stats channels.
     */
    int statsCount() const { return (int)stats_.size(); }

   private:
    /**
     * @brief Band statistics of one point, one row per spectrum update.
     */
    struct BandSeries {
        std::vector<double> t, band_pow, total_pow, frac, centroid, mag, phase; ///< Sample time, band power, total power, their ratio, power-weighted centroid, and |F| and phase at the band centre.
    };
    /**
     * @brief Per-point tracked state: its spec, recorded series, spectrum and tracker.
     */
    struct PointState {
        PointTrackSpec spec;   ///< the CLI spec this state was built from
        PointSeries    series; ///< recorded |z|/Re/Im/arg time series
        PointSpectrum  spectrum; ///< cached spectrum of the trailing window
        PeakTracker    tracker;  ///< frequency-continuation peak tracks
        SpectralConfig cfg;      ///< tunable spectral-analysis configuration
        BandSeries     band;     ///< band statistics per sample (`band` keyword)
        bool runtime_only = false; ///< Transient GUI preview: sampled but never exported to CSV or runstring.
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
        bool runtime_only = false; ///< Transient GUI preview: sampled but never exported
        std::uint64_t version = 0; ///< bumped on every append (GUI copy gating)
    };
    /**
     * @brief Per-matrix stats state: its spec, recorded series and cadence counter.
     */
    struct StatsState {
        MatrixStatsSpec spec;    ///< the CLI spec this state was built from
        MatrixStatsSeries series; ///< FIFO ring of sampled stats frames
        int counter = 0;         ///< output-cadence hits since the last sample
        bool runtime_only = false; ///< Transient GUI preview: sampled but never exported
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
        std::vector<double>  field;   ///< latest field of a `field` observable; guarded by `field_mutex_`
        int                  field_cols = 0; ///< columns of `field`
        int                  field_rows = 0; ///< rows of `field`
        double               field_time = 0.0; ///< simulation time of `field`
        std::uint64_t        version = 0; ///< bumped on every append
    };
    /**
     * @brief Per-topology state: spec and accumulated charge/vortex series.
     */
    struct TopologyState {
        TopologyTrackSpec              spec;    ///< the spec this state was built from
        int                            counter = 0; ///< Cadence hits since the last sample.
        std::vector<double>            times;         ///< sample times
        std::vector<double>            total_charge;  ///< sum of the charges of the kept vortices
        std::vector<double>            vortex_count;  ///< vortices in the region
        std::vector<double>            winding;       ///< winding of the region loop (0 if none)
        std::vector<std::vector<Vortex>> vortices;    ///< detected vortices per sample
        std::vector<std::vector<int>>  vortex_track_ids; ///< `VortexTrack::id` of each vortex, parallel to `vortices`, for the CSV track column.
        std::vector<VortexTrack>       tracks;        ///< continuity-tracked trajectories
        int                            next_track_id = 1; ///< next trajectory id
        bool                           runtime_only = false; ///< Transient GUI preview: never exported
        std::uint64_t                  version = 0;   ///< bumped on every append
    };
    /**
     * @brief Per-mode state: spec and accumulated overlap rows.
     */
    struct ModeState {
        ModeTrackSpec        spec;    ///< the spec this state was built from
        int                  counter = 0; ///< Cadence hits since the last sample.
        std::vector<double>  times, o_re, o_im, o_abs, o_phase, o_pop; ///< Sample times and the overlap real part, imaginary part, magnitude, phase and population.
        bool                 has_reference = false; ///< reference loaded successfully
        std::vector<Type::complex> ref_c; ///< reference payload (complex)
        std::vector<Type::real>    ref_r; ///< reference payload (real)
        std::size_t          ref_cols = 0, ref_rows = 0; ///< reference shape (N_c x N_r)
        bool                 ref_complex = false; ///< Reference payload is complex (ref_c) rather than real (ref_r).
        bool                 runtime_only = false; ///< Transient GUI preview: never exported
        std::uint64_t        version = 0;   ///< bumped on every append
    };

    MatrixSource* src_ = nullptr; ///< transport used to resolve matrix snapshots
    double Lx_ = 0.0, Ly_ = 0.0;  ///< physical grid extent along columns / rows
    bool periodic_x_ = false, periodic_y_ = false; ///< whether observable derivatives wrap along columns / rows
    std::string field_dir_; ///< directory of the per-sample `field` observable files; empty disables them
    mutable std::mutex field_mutex_; ///< guards the `field*` members of every ObservableState

    std::vector<PointState> points_; ///< registered point tracks
    std::vector<CutState>   cuts_;   ///< registered line cuts
    std::vector<StatsState> stats_;  ///< registered per-matrix stats
    std::vector<ObservableState> observables_; ///< registered observables
    std::vector<TopologyState>   topologies_;  ///< registered topology tracks
    std::vector<ModeState>       modes_;       ///< registered mode tracks

    std::function<double( const std::string& )> scalar_lookup_; ///< expression scalar source
    std::function<bool( const std::string&, PHOENIX::Output::MatrixData& )> envelope_reference_; ///< Evaluates an envelope slot for the `envelope` mode-reference source.

    /**
     * @brief Resolves the reference mode named by @p spec into @p out.
     * @param[in] spec [const ModeTrackSpec&] Mode spec; `reference_source` selects the file, the initial state or an envelope slot.
     * @param[out] out [PHOENIX::Output::MatrixData&] Receives the reference.
     * @param[out] err [std::string&] Receives the failure reason.
     * @return [bool] true when a non-empty reference was produced.
     */
    bool resolveModeReference( const ModeTrackSpec& spec, PHOENIX::Output::MatrixData& out, std::string& err ) const;

    std::uint64_t structure_version_ = 0; ///< Bumped by every structural edit, so a batch built against an older structure is dropped at commit.
    mutable std::mutex spec_mutex_; ///< Serializes compute() against structural edits, which would otherwise reallocate the spec storage the unlocked worker reads.

    /**
     * @brief Advances the observable cadence counters and records the due observables.
     * @param[in,out] batch [AnalysisBatch&] Batch whose `observables_due` list is appended to.
     * @note A scalar-key observable emits once per stats tick regardless of @c every, so
     * its column stays row-aligned with the cached scalars.
     */
    void collectDueObservables( AnalysisBatch& batch );
    /**
     * @brief Advances the topology cadence counters and records the due topology tracks.
     * @param[in,out] batch [AnalysisBatch&] Batch whose `topologies_due` list is appended to.
     */
    void collectDueTopologies( AnalysisBatch& batch );
    /**
     * @brief Advances the mode cadence counters and records the due mode tracks.
     * @param[in,out] batch [AnalysisBatch&] Batch whose `modes_due` list is appended to.
     */
    void collectDueModes( AnalysisBatch& batch );

    /**
     * @brief Initialises a point state, including its FFT component mask and peak config.
     * @param[in] spec [const PointTrackSpec&] Point specification to build the state from.
     * @return [PointState] The initialised state.
     * @note The complexity flag is provisional until the first resolve corrects it.
     */
    PointState makePointState( const PointTrackSpec& spec ) const;
    /**
     * @brief Computes the spatial and temporal transforms of a cut's retained window into its caches.
     * @param[in,out] c [CutState&] Cut whose `sfft` and `tfft` caches are filled, for the transforms its spec enables.
     */
    void computeCutTransforms( CutState& c ) const;
    /**
     * @brief Builds a cut state from its spec.
     * @param[in] spec [const CutTrackSpec&] Cut specification to build the state from.
     * @return [CutState] The initialised state.
     */
    CutState makeCutState( const CutTrackSpec& spec ) const;

    /**
     * @brief Reads and decomposes one point directly from a resolved host slice.
     * @param[in] matrix [const std::string&] Matrix name as known to the source.
     * @param[in] col [int] Column index in the original matrix.
     * @param[in] row [int] Row index in the original matrix.
     * @param[in,out] is_complex [bool&] Receives whether the matrix is complex.
     * @param[in,out] out [ScalarComponents&] Receives the decomposed sample.
     * @return [bool] false when the matrix or the coordinate is unavailable.
     */
    bool hostSamplePoint( const std::string& matrix, int col, int row,
                          bool& is_complex, ScalarComponents& out ) const;
    /**
     * @brief Slices one row or column of a resolved matrix into the four component rings.
     * @param[in] spec [const CutTrackSpec&] Cut specification giving the matrix, axis and slice index.
     * @param[in,out] is_complex [bool&] Receives whether the matrix is complex.
     * @param[in,out] abs_f [std::vector<float>&] Receives the magnitude samples along the slice.
     * @param[in,out] re_f [std::vector<float>&] Receives the real-part samples along the slice.
     * @param[in,out] im_f [std::vector<float>&] Receives the imaginary-part samples along the slice.
     * @param[in,out] arg_f [std::vector<float>&] Receives the phase samples along the slice.
     * @return [bool] false when the matrix or the slice index is unavailable.
     * @note @c axis 0 varies the row with the column fixed, and vice versa.
     */
    bool hostSampleCut( const CutTrackSpec& spec, bool& is_complex,
                        std::vector<float>& abs_f, std::vector<float>& re_f,
                        std::vector<float>& im_f, std::vector<float>& arg_f ) const;

    /**
     * @brief Evaluates every due observable over its resolved slices and reduces it to one value.
     * @param[in,out] batch [AnalysisBatch&] Batch whose `observables` result list is appended to.
     * @pre The caller holds `spec_mutex_`.
     */
    void computeObservables( AnalysisBatch& batch ) const;
    /**
     * @brief Writes one `field` observable sample to `<field_dir_>/observable_<name>_field_<t>ps.txt`.
     * Does nothing without a field directory; a failed write is reported as a warning.
     * @param[in] name [const std::string&] Observable name.
     * @param[in] t [double] Simulation time of the sample (ps), quantised to float like the series times.
     * @param[in] r [const AnalysisBatch::ObservableResult&] Computed field and its shape.
     */
    void writeObservableField( const std::string& name, double t, const AnalysisBatch::ObservableResult& r ) const;
    /**
     * @brief Finds the vortices of every due topology track and their loop winding.
     * @param[in,out] batch [AnalysisBatch&] Batch whose `topologies` result list is appended to.
     * @pre The caller holds `spec_mutex_`.
     */
    void computeTopologies( AnalysisBatch& batch ) const;
    /**
     * @brief Projects every due mode track onto its reference mode.
     * @param[in,out] batch [AnalysisBatch&] Batch whose `modes` result list is appended to.
     * @pre The caller holds `spec_mutex_`.
     */
    void computeModes( AnalysisBatch& batch ) const;

    /**
     * @brief Map a component token to CutComp, falling back when unrecognised.
     * @param[in] s [const std::string&] Component token, for example `abs` or `re`.
     * @param[in] fallback [CutComp] Component returned for an unrecognised token.
     * @return [CutComp] @p fallback for an unrecognised token; an empty token selects @c Abs.
     */
    static CutComp parseComp( const std::string& s, CutComp fallback );
    /**
     * @brief Writes every CSV file of one point.
     * @param[in] p [const PointState&] Point state to write.
     * @param[in] dir [const std::string&] Directory the CSV files are written into.
     * @return [size_t] Number of files written.
     */
    size_t writePoint( const PointState& p, const std::string& dir ) const;
    /**
     * @brief Writes one CSV file of a point.
     * @param[in] p [const PointState&] Point state to write.
     * @param[in] kind [PointFile] File to write.
     * @param[in] dir [const std::string&] Directory the file is written into.
     * @return [std::string] Path written, or empty when there is nothing to write or the file cannot be opened.
     */
    std::string writePointKind( const PointState& p, PointFile kind, const std::string& dir ) const;
    /**
     * @brief Recomputes a point's spectrum from its series and advances its tracker.
     * @param[in,out] p [PointState&] Point to update; its spectrum is kept when the series is too short.
     */
    static void updatePointSpectrum( PointState& p );
    /**
     * @brief Write one cut's series/kymograph to CSV; returns files written.
     * @param[in] c [const CutState&] Cut state to write.
     * @param[in] dir [const std::string&] Directory the CSV files are written into.
     * @return [size_t] Number of files written.
     */
    size_t writeCut( const CutState& c, const std::string& dir ) const;
    /**
     * @brief Copies the spectral settings of @p cfg into the point spec so a runstring reproduces them.
     * @param[in,out] spec [PointTrackSpec&] Spec updated.
     * @param[in] cfg [const SpectralConfig&] Settings in effect.
     */
    static void specFromConfig( PointTrackSpec& spec, const SpectralConfig& cfg );
    /**
     * @brief Write one matrix's stats series to CSV; returns files written.
     * @param[in] s [const StatsState&] Stats state to write.
     * @param[in] dir [const std::string&] Directory the CSV files are written into.
     * @return [size_t] 1 when a file was written, 0 when there is nothing to write.
     */
    size_t writeStats( const StatsState& s, const std::string& dir ) const;
    /**
     * @brief Write the analysis-key observable series to CSV; returns files written.
     * @param[in] dir [const std::string&] Directory the CSV files are written into.
     * @return [size_t] Number of files written.
     */
    size_t writeObservables( const std::string& dir ) const;
    /**
     * @brief Writes one topology track's charge and vortex CSVs.
     * @param[in] s [const TopologyState&] Topology state to write.
     * @param[in] dir [const std::string&] Directory the CSV files are written into.
     * @return [size_t] Number of files written.
     */
    size_t writeTopology( const TopologyState& s, const std::string& dir ) const;
    /**
     * @brief Write the topology (charge + vortex) series to CSV; returns files written.
     * @param[in] dir [const std::string&] Directory the CSV files are written into.
     * @return [size_t] Number of files written.
     */
    size_t writeTopologies( const std::string& dir ) const;
    /**
     * @brief Write the mode-projection series to CSV; returns files written.
     * @param[in] dir [const std::string&] Directory the CSV files are written into.
     * @return [size_t] Number of files written.
     */
    size_t writeModes( const std::string& dir ) const;
};

}
