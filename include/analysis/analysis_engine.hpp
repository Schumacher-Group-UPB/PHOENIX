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
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "analysis/kymograph.hpp"
#include "analysis/matrix_stats.hpp"
#include "analysis/series.hpp"
#include "analysis/spectral_analysis.hpp"
#include "core/types.hpp"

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
     */
    void sample( double t );

    /**
     * @brief Write every accumulated series / spectrum / kymograph to CSV under
     * `out_dir/analysis/`. Returns the number of files written.
     */
    size_t finish( const std::string& out_dir );

    /** @brief Whether no point, cut or stats spec is registered. */
    bool empty() const { return points_.empty() && cuts_.empty() && stats_.empty(); }

   private:
    /** @brief Per-point tracked state: its spec, recorded series, spectrum and tracker. */
    struct PointState {
        PointTrackSpec spec;   ///< the CLI spec this state was built from
        PointSeries    series; ///< recorded |z|/Re/Im/arg time series
        PointSpectrum  spectrum; ///< cached spectrum of the trailing window
        PeakTracker    tracker;  ///< frequency-continuation peak tracks
        SpectralConfig cfg;      ///< tunable spectral-analysis configuration
    };
    /** @brief Per-cut tracked state: its spec, recorded frames and FFT caches. */
    struct CutState {
        CutTrackSpec     spec;   ///< the CLI spec this state was built from
        CutSeries        series; ///< recorded space-time frame series
        CutComp          comp = CutComp::Abs; ///< displayed/transformed component
        KymoSpatialFft   sfft;   ///< spatial FFT cache
        KymoTemporalFft  tfft;   ///< temporal FFT cache
    };
    /** @brief Per-matrix stats state: its spec, recorded series and cadence counter. */
    struct StatsState {
        MatrixStatsSpec spec;    ///< the CLI spec this state was built from
        MatrixStatsSeries series; ///< FIFO ring of sampled stats frames
        int counter = 0;         ///< output-cadence hits since the last sample
    };

    MatrixSource* src_ = nullptr; ///< transport used to resolve matrix snapshots
    double Lx_ = 0.0, Ly_ = 0.0;  ///< physical grid extent along columns / rows

    std::vector<PointState> points_; ///< registered point tracks
    std::vector<CutState>   cuts_;   ///< registered line cuts
    std::vector<StatsState> stats_;  ///< registered per-matrix stats

    /** @brief Map a component token to CutComp, falling back when unrecognised. */
    static CutComp parseComp( const std::string& s, CutComp fallback );
    /** @brief Write one point's series/spectrum to CSV; returns files written. */
    size_t writePoint( const PointState& p, const std::string& dir ) const;
    /** @brief Write one cut's series/kymograph to CSV; returns files written. */
    size_t writeCut( const CutState& c, const std::string& dir ) const;
    /** @brief Write one matrix's stats series to CSV; returns files written. */
    size_t writeStats( const StatsState& s, const std::string& dir ) const;
};

} // namespace PHOENIX::Analysis
