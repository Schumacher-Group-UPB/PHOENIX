#pragma once

/**
 * @file analysis_specs.hpp
 * @brief Value types describing analysis tracks and the read-only views of their series.
 * The `*Spec` structs are filled from the command line or the GUI and consumed by
 * `AnalysisEngine`; the `*View` structs expose accumulated series to GUI readers.
 */

#include <cstdint>
#include <string>
#include <vector>

#include "analysis/spectrum.hpp"
#include "analysis/topology.hpp"
#include "core/types.hpp"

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
    bool  apply_smoothing = false;      ///< apply the window function before the FFT (`win` keyword)
    int   window_fn       = WindowFnFlat; ///< WindowFnType of the smoothing window
    float window_sigma    = 0.4f;       ///< super-Gaussian width parameter (`sigma`)
    int   window_power    = 1;          ///< super-Gaussian exponent (`power`)
    bool  auto_track      = true;       ///< auto-activate newly detected peaks (`autotrack`)
    bool  band            = false;      ///< record the band statistics of [band_lo, band_hi] (`band`)
    double band_lo = 0.0, band_hi = 0.0; ///< band edges in 1/ps
    bool  spacing         = false;      ///< write the pairwise track spacing (`spacing`)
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
    bool track_argmax  = false;  ///< write the per-frame argmax position (`track` keyword)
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
    std::string reducer = "sum";   ///< sum | mean | max | min | absmax | field (`none` is an alias). A field observable keeps the whole grid per sample and ignores `key`.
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
    std::string out_suffix = "topology"; ///< Suffix for the output file names.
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
    std::string reference_source = "file"; ///< Where the reference comes from: file | initial | envelope. @note `reference_file` holds the file path, or the envelope slot name for `envelope`.
    std::string out_suffix = "mode"; ///< Suffix for the output file names.
};

/**
 * @brief GUI/consumer read-only view of one observable's accumulated series.
 */
struct ObservableSeriesView {
    std::string name, reducer, key; ///< Observable name, reducer and output key.
    const std::vector<double>* times  = nullptr; ///< Sample times (ps).
    const std::vector<double>* values = nullptr; ///< Reduced value per sample.
};
/**
 * @brief Copy of the latest field of a `field` observable.
 */
struct ObservableField {
    std::vector<double> data;      ///< Row-major values (`row * n_c + col`).
    int                 n_c = 0;   ///< Columns.
    int                 n_r = 0;   ///< Rows.
    double              time = 0.0; ///< Simulation time of the sample (ps).
    std::uint64_t       version = 0; ///< Sample counter; 0 until the first field was computed.
};
/**
 * @brief GUI/consumer read-only view of one topology track's accumulated series.
 */
struct TopologySeriesView {
    std::string matrix, tag; ///< Complex matrix name and output label.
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
    std::string matrix, tag; ///< State matrix name and output label.
    bool has_reference = false; ///< True when the reference mode was loaded.
    const std::vector<double>* times = nullptr, *pop = nullptr; ///< Sample times (ps) and normalised population of the transformed state.
    const std::vector<double>* overlap_re = nullptr, *overlap_im = nullptr; ///< Real and imaginary part of the projection overlap.
    const std::vector<double>* abs_overlap = nullptr, *phase = nullptr; ///< Overlap magnitude and phase.
};

}
