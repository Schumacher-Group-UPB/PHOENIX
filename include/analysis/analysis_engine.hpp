#pragma once

// Headless analysis engine for PHOENIX::Analysis.
//
// Drives the same analysis core the GUI uses (series, spectral, kymograph,
// matrix stats) from a run without any GUI. Constructed from the CLI-parsed
// specs on SystemParameters, sampled once per output cadence by the simulation
// session (under the display mutex, after the solver syncs its host mirrors),
// and written to CSV on finish().
//
// The engine never touches the solver directly — it reads matrix data through a
// MatrixSource supplied by the session, so it stays decoupled and testable.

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

// --- CLI-parsed specs (stored on SystemParameters) --------------------------

struct PointTrackSpec {
    std::string matrix;        // matrix name (see MatrixSource)
    int  col = 0, row = 0;     // pixel in the original matrix
    std::string tag;           // label for output files
    int  hist_window    = 1024;   // samples shown / FFT'd
    bool enable_fft     = true;
    float fft_interval_s = 0.5f;  // wall-clock recompute cadence (kept for parity)
    std::string comp    = "abs";  // primary display/FFT component
    Type::real peak_threshold = 0.05;
    int   max_peaks     = 8;
    int   max_tracks    = 8;
    Type::real track_tolerance = 0.0; // 0 = auto
    int   max_gap       = 6;
    std::string out_suffix = "point";
};

struct CutTrackSpec {
    std::string matrix;
    int slice_axis  = 0;   // 0 = fixed col (vary row), 1 = fixed row (vary col)
    int slice_index = 0;
    std::string tag;
    int  hist_window   = 256;
    std::string comp   = "abs"; // CutComp :: Abs/Abs2/Re/Im/Arg
    bool enable_sfft   = true;
    bool enable_tfft   = true;
    float sfft_interval_s = 0.5f, tfft_interval_s = 0.5f; // parity only
    bool track_argmax  = true;
    std::string out_suffix = "cut";
};

struct MatrixStatsSpec {
    std::string matrix;
    std::string tag;
    int every     = 2;        // sample every N output-cadence hits
    std::string out_suffix = "stats";
};

// --- Matrix transport abstraction -------------------------------------------

// A resolved snapshot of one matrix at a given time. Exactly one of cdata/rdata
// is non-null.
struct MatrixSlice {
    const Type::complex* cdata = nullptr;
    const Type::real*    rdata = nullptr;
    size_t n = 0;               // total elements (n_c * n_r)
    int    n_c = 0, n_r = 0;    // grid dims
    bool   is_complex = false;
    bool   ok() const { return ( cdata || rdata ) && n > 0 && n_c > 0 && n_r > 0; }
};

class MatrixSource {
   public:
    virtual ~MatrixSource() = default;
    // Resolve a matrix name to a host snapshot. Implementation may require the
    // display lock to be held by the caller (the session holds it while sampling).
    virtual bool resolve( const std::string& name, MatrixSlice& out ) const = 0;
    virtual double physLenX() const = 0;
    virtual double physLenY() const = 0;
};

// --- Engine -----------------------------------------------------------------

class AnalysisEngine {
   public:
    AnalysisEngine() = default;

    // Build the sampled series from the CLI specs. `src` must outlive the engine.
    bool configure( std::vector<PointTrackSpec>   points,
                    std::vector<CutTrackSpec>     cuts,
                    std::vector<MatrixStatsSpec>  stats,
                    MatrixSource* src );

    // Sample every registered point/cut/stats at the current time `t`. The caller
    // holds the display lock and has already synced host mirrors.
    void sample( double t );

    // Write every accumulated series / spectrum / kymograph to CSV under
    // `out_dir/analysis/`. Returns the number of files written.
    size_t finish( const std::string& out_dir );

    bool empty() const { return points_.empty() && cuts_.empty() && stats_.empty(); }

   private:
    struct PointState {
        PointTrackSpec spec;
        PointSeries    series;
        PointSpectrum  spectrum;
        PeakTracker    tracker;
        SpectralConfig cfg;
    };
    struct CutState {
        CutTrackSpec     spec;
        CutSeries        series;
        CutComp          comp = CutComp::Abs;
        KymoSpatialFft   sfft;
        KymoTemporalFft  tfft;
    };
    struct StatsState {
        MatrixStatsSpec spec;
        MatrixStatsSeries series;
        int counter = 0;
    };

    MatrixSource* src_ = nullptr;
    double Lx_ = 0.0, Ly_ = 0.0;

    std::vector<PointState> points_;
    std::vector<CutState>   cuts_;
    std::vector<StatsState> stats_;

    static CutComp parseComp( const std::string& s, CutComp fallback );
    size_t writePoint( const PointState& p, const std::string& dir ) const;
    size_t writeCut( const CutState& c, const std::string& dir ) const;
    size_t writeStats( const StatsState& s, const std::string& dir ) const;
};

} // namespace PHOENIX::Analysis
