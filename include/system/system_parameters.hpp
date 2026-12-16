#pragma once

/**
 * @file system_parameters.hpp
 * @brief The run's parsed configuration and the typed kernel-parameter struct.
 */

#include <fstream>
#include <iostream>
#include <map>
#include <vector>
#include <algorithm>
#include <memory>
#include <sstream>
#include <optional>
#include <bit>
#include <string>
#include <unordered_map>
#include "core/types.hpp"
#include "dsl/kernel_format.hpp"
#include "system/boundary.hpp"
#include "system/cadence.hpp"
#include "system/output_plan.hpp"
#include "system/screenshot_directive.hpp"
#include "system/output_schedule.hpp"
#include "system/param_value.hpp"
#include "system/units.hpp"
#include "system/filehandler.hpp"
#include "system/envelope.hpp"
#include "system/zone_spec.hpp"
#include "system/definition/envelope_registry.hpp"
#include "system/change_timeline.hpp"
#include "system/config/run_configs.hpp"
#include "misc/timeit.hpp"
#include "analysis/analysis_engine.hpp"

namespace PHOENIX {

/**
 * @brief How a scheme's generated stage sequence is executed.
 * @note `Sequential` is the global-intermediate path: every RK stage is written to its own
 * device grid. `Fused` keeps the dependent stages local to a subgrid and writes only the
 * final state. `Auto` lets the autotuner measure both; without `--autotune` it resolves to
 * `Sequential`.
 */
enum class ExecutionMode { Sequential, Fused, Auto };

/**
 * @brief Lowercase CLI/JSON spelling of an execution mode ("sequential" | "fused" | "auto").
 * @param[in] m [ExecutionMode] Execution mode to name.
 * @return [const char*] Lowercase mode name.
 */
inline const char* executionModeName( ExecutionMode m ) {
    switch ( m ) {
        case ExecutionMode::Fused: return "fused";
        case ExecutionMode::Auto:  return "auto";
        case ExecutionMode::Sequential: break;
    }
    return "sequential";
}

/**
 * @brief How many fixed steps are folded into one recorded plan or GPU submission.
 * @note The per-submission driver latency dominates a small step, so folding several under
 * one replay is a large speedup. `Auto` takes the largest batch that divides the steps
 * until the next output, FFT or timeline boundary, so the plan stays stable across an
 * interval; `Fixed` pins the count, still capped short of that boundary.
 */
enum class BatchMode { Off, Auto, Fixed };

/**
 * @brief Lowercase CLI spelling of a batch mode ("off" | "auto" | "fixed").
 * @param[in] m [BatchMode] Batch mode to name.
 * @return [const char*] Lowercase mode name.
 */
inline const char* batchModeName( BatchMode m ) {
    switch ( m ) {
        case BatchMode::Off:   return "off";
        case BatchMode::Auto:  return "auto";
        case BatchMode::Fixed: return "fixed";
    }
    return "auto";
}

/**
 * @brief Parse a `--solver` mode token / project-JSON value into @p out.
 * Returns false for an unrecognized token, leaving @p out untouched.
 * @param[in] s [const std::string&] Mode token such as "sequential", "fused" or "auto".
 * @param[in,out] out [ExecutionMode&] Receives the mode on success; untouched otherwise.
 * @return [bool] true when the token is a known mode.
 */
inline bool parseExecutionMode( const std::string& s, ExecutionMode& out ) {
    if ( s == "sequential" || s == "seq" ) { out = ExecutionMode::Sequential; return true; }
    if ( s == "fused" )                    { out = ExecutionMode::Fused; return true; }
    if ( s == "auto" )                     { out = ExecutionMode::Auto; return true; }
    return false;
}

/**
 * @brief Arguments for `SystemParameters::printHelp`.
 * @note `verbose` selects long descriptions and examples, `markdown` the Markdown table, and
 * `filters` the optional `--help <topic>` keywords (empty means every section).
 */
struct HelpOptions {
    bool verbose = false; ///< True for long descriptions and examples.
    bool markdown = false; ///< True to render the Markdown table.
    bool json = false; ///< True to render JSON.
    std::vector<std::string> filters; ///< Keywords selecting sections or entries; empty selects every section.
};

/**
 * @brief The run's configuration: CLI input, resolved kernel parameters and system state.
 */
class SystemParameters {
   public:
    /**
     * @brief Solver-owned, system-agnostic state: grid and subgrid geometry, time, boundaries.
     * @note The kernel-visible subset is served through the built-in scalar table. Every
     * physics value is a declared system parameter held in `system_values`, never a field here.
     */
    struct KernelParameters {
        /**
         * @brief User-provided default constructor.
         * @warning Must not be `= default` or omitted. As an aggregate, MSVC Release may then
         * bulk-initialise SystemParameters with memset and corrupt the std::vector members of
         * the neighbouring Envelope objects. The default member initializers below still
         * apply, so a `--help` render before init() reads zeros.
         */
        KernelParameters() {}

        Type::uint32 N_c = 0, N_r = 0, N2 = 0; ///< Grid dimensions and their product.
        Type::uint32 halo_size = 0;    ///< Halo-ring width for subgrid exchange.
        Type::uint32 subgrid_N_c = 0, subgrid_N_r = 0, subgrid_N2 = 0, subgrid_N2_with_halo = 0, subgrid_row_offset = 0; ///< Subgrid tile geometry.
        Type::uint32 subgrids_columns = 0, subgrids_rows = 0; ///< Independent per axis: any c x r layout that divides N_c x N_r is allowed.
        Type::real t = 0, dt = 0; ///< Current simulation time and timestep.

        Type::real L_x = 0, L_y = 0, dx = 0, dy = 0, dV = 0, one_over_dx2 = 0, one_over_dy2 = 0, m2_over_dx2_p_dy2 = 0; ///< System geometry and derived spacing terms.

        BoundarySpec boundary_x, boundary_y; ///< Per-axis boundary condition. `periodic_boundary_*` is kept in sync as the cheap flag the kernels and batching code read.
        bool periodic_boundary_x = false, periodic_boundary_y = false; ///< Derived: boundary_*.kind == Periodic.

    } kernel_parameters;
    KernelParameters& p = kernel_parameters; ///< Truncated alias for the kernel parameters so we can use p. instead of kernel_parameters.

    Type::uint32 iteration;  ///< Current iteration index.
    bool disableRender;      ///< True when live rendering is disabled.

    Type::real t_max, dt_max, dt_min, tolerance, random_system_amplitude; ///< RK solver limits.
    Type::real magic_timestep; ///< The default timestep when `--time ... step` is not given: the system's reserved `dt_default` parameter when it declares one, else `0.5 * dx * dy`.

    Cadence fft_cadence; ///< FFT-filter cadence (`--fft [every <X[unit]>]`); off by default. @note A configured `& fft mask <matrix>` filter is inert unless `--fft` is given.

    Type::uint32 block_size, omp_max_threads; ///< Kernel block size and host thread count.

    int cuda_device = 0; ///< Device index for the selected backend (--gpu N).

    std::string backend; ///< Compute backend selected at runtime via --backend. @note Validated by the ParameterRegistry setter. The default is the registry's first compiled-in backend, so a Vulkan-only build without --backend still lands on "vulkan".

    bool backend_explicit = false; ///< True when the user passed `--backend` explicitly, so the auto-selected default may fall back to another compiled-in backend without overriding an explicit choice.

    DSL::PrecisionCeiling precision = DSL::PrecisionCeiling::FP32; ///< Device precision ceiling: the maximum element precision this run's kernels and device matrices may use. @note The host side is always fp64 and converts at the matrix boundary. Each binding resolves to the highest declared type at or below the ceiling, so a declaration is a floor: an "always fp64" buffer stays fp64 under any ceiling. Requires a restart.

    bool randomly_initialize_system; ///< Randomly initialize the system.
    static constexpr Type::real kDefaultInitRandomAmplitude = Type::real( 0.01 ); ///< Amplitude of `--initRandom` when none is given, and the amplitude a switched-on initial randomization starts from.

    std::string iterator;         ///< Selected time-stepping iterator.
    ExecutionMode execution_mode = ExecutionMode::Fused; ///< Execution strategy for the selected scheme. @note Defaults to `Fused`: for a fixed-step scheme the whole plan runs as one tiled kernel per subgrid, roughly four field passes per step instead of twenty-three. It degrades silently to the sequential path where it cannot apply (SSFM, adaptive stepping, no tile fitting shared memory).
    bool execution_mode_explicit = false; ///< true when the mode came from the CLI/project (gates the fallback note)
    bool dt_max_explicit = false; ///< True when `--solver ... max <dt>` was given; otherwise the solver derives dt_max from the scheme's stability limit.
    bool use_adaptive_timestep = false; ///< True when adaptive timestepping is requested (the `adaptive` keyword).

    std::string hamilton_stencil = "5cell"; ///< Built-in 2D Laplacian selected for the generic kernel names. @note `--solver <scheme> hamilton <5cell|9cell|9cell4th>`; `5cell` keeps the historical stencil. A body naming a concrete stencil pins it regardless. The emitter bakes the choice into the kernel and its JIT cache key, so it changes nothing at runtime.
    bool hamilton_stencil_explicit = false; ///< true when set on the CLI (for toRunstring + logging)
    Type::uint32 stencil_radius = 1; ///< Neighbour radius of the selected built-in stencil (set by the solver).

    BatchMode batch_mode = BatchMode::Auto; ///< Step batching for the recorded plan: `Auto` folds the largest count that divides the interval, `Fixed` uses batch_steps, `Off` disables batching.
    Type::uint32 batch_steps = 16;  ///< steps per plan when batch_mode == Fixed
    bool batch_explicit = false;    ///< true when set on the CLI (for toRunstring + logging)

    Type::uint32 random_seed; ///< Seed for the random number generator.

    std::string rng_engine = "philox"; ///< RNG engine for the stochastic noise (philox | curand).

    bool bake_parameters = false; ///< Bake kernel parameters as immediates at codegen (`-bake`). @note Bakes every scalar except t/dt/t_max, so a parameter change recompiles and re-records the graph. Off by default, where they are vector-loaded and edits need no recompile.

    bool start_immediately = false; ///< Launch directive (`-start`): construct the solver straight from the parsed command line. @note Describes how the run was started, not what is simulated, so toRunstring() never emits it.

    Type::real ui_scale = 1.0; ///< Launch directive (`--ui-scale`): GUI scale factor applied to fonts and layout sizes. @note Describes how the GUI looks, not what is simulated, so toRunstring() never emits it.
    bool ui_scale_explicit = false; ///< True when `--ui-scale` was given, so it overrides the scale persisted in imgui.ini and the one stored in a loaded project.

    std::string gui_theme = "dark"; ///< Launch directive (`--theme`): GUI colour theme, "dark" or "light". @note Presentation only; toRunstring() never emits it.

    ScreenshotDirective screenshot; ///< Launch directive (`--screenshot`): scripted GUI capture. @note Describes how the GUI is driven, not what is simulated, so toRunstring() never emits it.

    std::string noise_type = "gauss"; ///< Stochastic noise distribution: "gauss" (default), "random" (uniform) or "perlin" (spatially correlated Gaussian).

    Type::real noise_correlation_length = 1.0; ///< Correlation length of the perlin noise in physical units.

    std::string init_noise_type = "gauss"; ///< Distribution for `--initRandom`, applied to the initial state only. @note "gauss" (default), "uniform" (the historical draw) or "perlin". Independent of `noise_type`, which controls the per-step stochastic term.
    Type::real init_noise_correlation_length = 1.0; ///< Correlation length for `--initRandom ... perlin` (base length unit).

    Type::uint32 history_matrix_start_x = 0, history_matrix_start_y = 0, history_matrix_end_x = 0, history_matrix_end_y = 0; ///< Region of the history matrix written to disk, as a half-open column range [start_x, end_x) and row range [start_y, end_y); the GUI sets it to the full grid by default.
    Type::uint32 history_matrix_output_increment = 1;   ///< GUI single subsample (sets both axes).
    Type::uint32 history_matrix_output_increment_x = 1; ///< History x subsample (--process output matrices downsample).
    Type::uint32 history_matrix_output_increment_y = 1; ///< History y subsample.
    bool do_output_history_matrix = false;            ///< True when history matrices are written.
    Type::real output_history_start_time = 0.0;       ///< Only output history matrices after this time.
    Type::real output_history_end_time = 0.0; ///< Stop outputting history matrices after this time; 0 means until the end. Registry-owned (`--historyEndTime`) and therefore initialised here rather than in init(): the registry pass runs before init()'s history block, which would otherwise clobber a command-line value.
    OutputSchedule output_schedule;           ///< Global + per-channel output/measurement cadences.
    OutputPlan     output_plan;               ///< Structured `--process output initial/final/interval/matrices/at` phases.

    bool output_cadence_explicit = false; ///< True when the user set an explicit global `--process output ... every` cadence. @note Together with `do_output_history_matrix` it selects the binary default file format.

    bool do_overwrite_dt; ///< True when the timestep may be overwritten.

    std::vector<std::pair<Type::real, Type::real>> dt_schedule; ///< Pseudo-adaptive dt schedule: sorted (trigger_time, new_dt) pairs. At each trigger_time, p.dt is changed to new_dt.
    Type::real base_dt = 0.0; ///< dt after resolveTimestep(); used as restore target by envelope ads.

    Type::real imag_time_amplitude = 0.0; ///< Amplitude of the imaginary-time propagation.
    bool use_imaginary_time = false; ///< Whether imaginary-time propagation is active at all. @note The amplitude is only applied when this is set, so editing the amplitude to 0 does not silently disable the feature.


    bool started_without_args = false; ///< True when the program was launched with no CLI arguments.

    bool test_backend_migration = false; ///< Test hook: exercise the backend-migration round-trip before the simulation starts.

    bool validate_only = false; ///< `--validate`: parse, run the launch checks, print the canonical runstring and exit without simulating.
    bool test_parse_only = false; ///< Test hook: exit with status 0 right after the command line parsed and validated, without running anything. @note Set by --test-parse-only; the CLI help-example test relies on it.

    bool test_runstring_roundtrip = false; ///< Test hook: check that toRunstring() is a fixed point. @note Set by --test-runstring-roundtrip and never emitted by toRunstring(), so the re-parsed system does not re-run the test.

    /**
     * @brief Run-mode configuration structs, aliased from PHOENIX namespace scope so the
     * established `SystemParameters::JitConfig` spelling keeps working.
     */
    using BenchmarkConfig = PHOENIX::BenchmarkConfig;
    /**
     * @brief Settings of the `--cli` console policy.
     */
    using CliConfig       = PHOENIX::CliConfig;
    /**
     * @brief Settings of the `--jit` kernel compilation options.
     */
    using JitConfig       = PHOENIX::JitConfig;
    /**
     * @brief Settings of the `--autotune` launch-shape tuner.
     */
    using AutotuneConfig  = PHOENIX::AutotuneConfig;
    /**
     * @brief Settings of the `--harness` batch execution mode.
     */
    using HarnessConfig   = PHOENIX::HarnessConfig;
    /**
     * @brief Settings of the `--runs` sweep mode.
     */
    using RunsConfig      = PHOENIX::RunsConfig;
    /**
     * @brief Settings of the `--compare` post-hoc matrix comparison.
     */
    using CompareConfig   = PHOENIX::CompareConfig;

    BenchmarkConfig benchmark; ///< RUNTIME benchmark configuration — see BenchmarkConfig in system/config/benchmark_config.hpp.

    CliConfig cli; ///< --cli — see CliConfig in system/config/cli_config.hpp.

    JitConfig jit; ///< --jit — see JitConfig in system/config/jit_config.hpp. Kernel-source dumping (`--jit debug ...`) lives in `jit.debug`.

    AutotuneConfig autotune; ///< --autotune — see AutotuneConfig in system/config/autotune_config.hpp.

    bool block_size_explicit = false; ///< True when the user passed `--solver ... blocksize` or `... subgrid` explicitly. @note The autotuner treats an explicit value as an override: that axis is not swept.
    bool subgrids_explicit = false; ///< True when `--solver ... subgrid` fixed the subgrid layout, so the autotuner does not sweep it.

    Type::uint32 fused_tile_c = 0; ///< `--solver ... tile <c> <r>`: force the fused-RK interior tile. @note Freezes the tile axis, so the execution-mode tuner sweeps only this tile if it fits. 0/0 with the keyword absent.
    Type::uint32 fused_tile_r = 0; ///< Fused-RK tile height in rows, set by `--solver ... tile <c> <r>`; 0 when absent.
    bool fused_tile_explicit = false; ///< True when a fused-RK tile was given explicitly, which freezes the tile axis during tuning.

    HarnessConfig harness; ///< --harness — see HarnessConfig in system/config/harness_config.hpp.

    CompareConfig compare; ///< --compare — see CompareConfig in system/config/compare_config.hpp.

    RunsConfig runs; ///< --runs — see RunsConfig in system/config/runs_config.hpp.

    std::vector<PHOENIX::Analysis::PointTrackSpec>  analysis_point_tracks; ///< Headless analysis tooling (--trackPoint / --trackCut / --matrixStats), populated by the CLI parser; empty when no analysis was asked for.
    std::vector<PHOENIX::Analysis::CutTrackSpec>    analysis_cut_tracks; ///< Cut tracks requested with `--trackCut`.
    std::vector<PHOENIX::Analysis::MatrixStatsSpec> analysis_matrix_stats; ///< Matrix statistics requested with `--matrixStats`.

    std::vector<PHOENIX::Analysis::ObservableSpec>    analysis_observables; ///< Analysis: the document's `-- Observables --` plus the `--trackTopology` and `--trackMode` specs. @note Filled by init() and consumed by the AnalysisEngine through the session.
    std::vector<PHOENIX::Analysis::TopologyTrackSpec> analysis_topology_tracks; ///< Topology tracks requested with `--trackTopology`.
    std::vector<PHOENIX::Analysis::ModeTrackSpec>     analysis_mode_tracks; ///< Mode tracks requested with `--trackMode`.

    bool analysis_requested = false; ///< True when any headless analysis tooling was requested on the command line.

    /**
     * @brief True when runtime benchmarking is active for the current step: enabled, inside
     * the record window, within the step limit and below the cache cap.
     * @return [bool] true when benchmark recording applies to the current step.
     */
    bool benchmarkingActive() const {
        if ( !benchmark.enabled ) return false;
        if ( p.t < benchmark.from ) return false;
        if ( benchmark.to > 0.0 && p.t > benchmark.to ) return false;
        if ( benchmark.iter > 0 && (int)iteration >= benchmark.iter ) return false;
        if ( PHOENIX::TimeIt::memoryBytes() >= benchmark.maxSpaceBytes() ) return false;
        return true;
    }

    std::string    timeline_filepath;  ///< Change-recording timeline file (--timeline).
    Type::real     timeline_offset_override = 0; ///< CLI `--timeline ... offset` (survives file load).
    bool           timeline_offset_override_set = false; ///< True when `--timeline ... offset` was given, so the CLI offset overrides the one stored in the timeline file.
    ChangeTimeline timeline;           ///< Replay engine: events loaded from file.

    KernelParameters initial_kernel_parameters; ///< Snapshot of the kernel parameters as resolved at startup, restored by resetSimulationState() ("Reset to Initial").

    std::unordered_map<std::string, ParamValue> initial_system_values_; ///< Snapshot of `system_values` taken alongside the kernel parameters, so a reset restores every declared system parameter and re-evaluates the derived ones.

    std::map<std::string, std::string> initial_envelopes_; ///< Startup envelope runstrings, captured at the end of the argv constructor so a reset can rebuild every envelope exactly as launched, keyed by its CLI key.

    std::vector<std::string> output_keys; ///< Requested output keys.
    bool output_disabled = false;         ///< `--process output never`: write no files at all.

    std::unordered_map<std::string, ParamValue> system_values; ///< The single store for every declared system parameter, keyed by declaration name. @note Base values come from the declared default, the `--system <name> <param> <value>` pairs and the registry setters; derived values from evaluateDerivedFormulas(). The registry's system descriptors and KernelRuntime::scalarValue() route through here.

    bool derived_formulas_ready_ = false; ///< True once the argv constructor has evaluated the derived formulas for the first time. @note Before that the grid built-ins are not resolved, so setSystemValue() only stores the value; afterwards every set re-evaluates them.

    std::string system_name; ///< The selected system: the name (built-in) or path (external) passed to `--system`, and the token exactly as given.
    std::string system_source; ///< Token selecting the active system as given to `--system`, a built-in name or a file path.

    std::map<std::string, int> guard_defines; ///< The evaluated guard map (`name -> 0|1`), filled once at startup by evaluateSystemGuards(). @note Drives matrix allocation, the baked kernel `#define`s and the summation-hook gating. The hot path reads the cached `use_*` booleans, never this map.

    System::EnvelopeRegistry envelope_registry; ///< Envelope slots: every `& envelope` matrix owns its Envelope here, populated from the `--envelope <slot>` grammar.

    std::shared_ptr<const Zones::PatchHierarchy> zone_hierarchy; ///< Atlas packing and transfer tables of `zones`, built by parseZoneClauses() with halo 0 (the solver rebuilds it with the halos it chose); null without zones.
    std::vector<Zones::Zone> zones; ///< Resolved refinement zones in priority order, filled by parseZoneClauses(). @note Experimental: simulated by Solver::initializeZoneLevels() and Solver::recordSuperstep(); written back by toRunstring() as `cells`.

    Units::UnitSystem units_; ///< The run's unit table (built by buildUnitSystem() from the active system).
    bool             units_ready_ = false; ///< True once buildUnitSystem() ran.

    FileHandler filehandler; ///< Output-file handler.

    /**
     * @brief Default constructor; initializes all variables to their default values.
     * The backend name is the registry's first entry, so a Vulkan-only build without
     * `--backend` never names a CUDA backend that is not compiled in. The adaptive
     * tolerance stays strict because a loose one changes the final state.
     */
    SystemParameters();
    /**
     * @brief Resolves the whole run configuration from argv and snapshots it.
     * Order matters: console policy first (the banner and `--help` both print), then
     * the system document and its unit table (inline values are scaled into base
     * units there), then the grid, the formulas that use the grid built-ins, the
     * default timestep, the guards and the envelope schedule, and validation last.
     * `--help` and the device-listing modes run those steps quietly, so their output
     * holds no log lines.
     * @param[in] argc [int] Number of command-line arguments.
     * @param[in,out] argv [char**] Command-line arguments, including the program name at index 0.
     */
    SystemParameters( int argc, char** argv );

    /**
     * @brief Non-copyable: owns a reference member (p) plus non-copyable members.
     */
    SystemParameters( const SystemParameters& ) = delete;
    /**
     * @brief Non-copyable: owns a reference member (p) plus non-copyable members.
     * @return [SystemParameters&] Reference to this object; unavailable because the copy is deleted.
     */
    SystemParameters& operator=( const SystemParameters& ) = delete;
    /**
     * @brief Destructor.
     */
    ~SystemParameters() = default;

    /**
     * @brief True when the scalar series (`scalar.txt`) is selected.
     * The stats channel's own off switch wins over the selection: otherwise
     * `--process stats never` would still flush the series at the end of the run.
     * @return [bool] true when the scalar series is written.
     * @note `scalar`, `max` and `all` imply the series; `not` is honoured, so
     * `all not scalar` is false.
     */
    bool scalarOutputSelected() const;

    /**
     * @brief True when `--output never` was given: write no files at all.
     * @return [bool] true when no files are written.
     */
    bool outputDisabled() const { return output_disabled; }

    /**
     * @brief True when the start-up dump runs (not `--output initial never` / `--output never`).
     * @return [bool] true when the initial dump is enabled.
     */
    bool initialOutputEnabled() const {
        return !output_disabled && ( !output_plan.initial.configured || output_plan.initial.enabled );
    }
    /**
     * @brief True when the end-of-run dump runs (not `--output final never` / `--output never`).
     * @return [bool] true when the final dump is enabled.
     */
    bool finalOutputEnabled() const {
        return !output_disabled && ( !output_plan.final_rule.configured || output_plan.final_rule.enabled );
    }
    /**
     * @brief True when the periodic full-matrix series runs.
     * @return [bool] true when the interval series is enabled.
     */
    bool intervalOutputEnabled() const {
        return !output_disabled && output_plan.interval.configured && output_plan.interval.enabled;
    }
    /**
     * @brief True when history frames are written (`--output matrices` and not `never`).
     * @return [bool] true when history frames are enabled.
     */
    bool historyOutputEnabled() const { return !output_disabled && do_output_history_matrix; }

    /**
     * @brief True when the FFT filter is scheduled (`--fft` given).
     * @return [bool] true when an FFT cadence is enabled.
     * @note Drives the FFT scratch/mask output and the `use_fft` working-buffer allocation.
     */
    bool fftScheduled() const { return fft_cadence.enabled; }

    /**
     * @brief True when the periodic output cycle runs (`--output every`, on by default).
     * @return [bool] true when the global output cadence is enabled.
     */
    bool outputCadenceEnabled() const { return output_schedule.global.enabled; }

    /**
     * @brief Give measurement channel @p ch a simulation-time cadence when the schedule is
     * still at its untouched wall-clock default.
     * Only the untouched 0.5 s wall-clock default is replaced, so an explicit
     * `--output ... every` always wins. Without it a fast run ends before the first
     * tick and a bare `--trackX` run writes empty CSVs.
     * The chosen cadence is `t_max / 200` ps and `exactly`, so it round-trips through toRunstring() without the inexact-cadence warning.
     * @param[in] ch [OutputChannel] Measurement channel that needs a simulation-time cadence.
     * @note A fast run can finish before the wall-clock default ticks, so a GUI-defined
     * analysis track would never sample. A no-op once the user set a global cadence or the
     * channel has an explicit override.
     */
    void ensureAnalysisChannel( OutputChannel ch );
    /**
     * @brief Effective cadence of an output/measurement channel.
     * @param[in] c [OutputChannel] Output or measurement channel.
     * @return [const Cadence&] Override cadence when set, otherwise the global cadence.
     */
    const Cadence& outputCadence( OutputChannel c ) const { return output_schedule.effective( c ); }

    /**
     * @brief Selection used by the start-up dump: the `initial` rule, else the global selection.
     * @return [const std::vector<std::string>&] Output keys of the initial dump.
     */
    const std::vector<std::string>& initialOutputKeys() const {
        return output_plan.initial.hasKeys() ? output_plan.initial.keys : output_keys;
    }
    /**
     * @brief Selection used by the end-of-run dump: the `final` rule, else the global selection.
     * @return [const std::vector<std::string>&] Output keys of the final dump.
     */
    const std::vector<std::string>& finalOutputKeys() const {
        return output_plan.final_rule.hasKeys() ? output_plan.final_rule.keys : output_keys;
    }
    /**
     * @brief Selection used by the periodic `interval` series.
     * @return [const std::vector<std::string>&] Output keys of the interval series.
     */
    const std::vector<std::string>& intervalOutputKeys() const {
        return output_plan.interval.hasKeys() ? output_plan.interval.keys : output_keys;
    }
    /**
     * @brief Selection used by the `at` dumps.
     * @return [const std::vector<std::string>&] Output keys of the `at` dumps.
     */
    const std::vector<std::string>& atOutputKeys() const {
        return output_plan.at_rule.hasKeys() ? output_plan.at_rule.keys : output_keys;
    }
    /**
     * @brief The `at` dump times that still need their own dump.
     * @return [std::vector<AtTime>] The `at` list, empty when output is disabled or the `at` phase is switched off; a time at the very start (or end) of the run is dropped when the initial (or final) dump is enabled with the same selection and already writes it.
     * @note Must be called after `t_max` is known, since a percentage resolves against it.
     */
    std::vector<AtTime> atDumpTimes() const;
    /**
     * @brief Selection used by the history frames.
     * @return [const std::vector<std::string>&] Output keys of the history frames.
     */
    const std::vector<std::string>& historyOutputKeys() const {
        return output_plan.matrices.hasKeys() ? output_plan.matrices.keys : output_keys;
    }

    /**
     * @brief True when at least one `& regen` matrix is active at the current values.
     * @return [bool] true when any regen matrix is active.
     * @note A field with a `scale` parameter is active while that parameter's live value is
     * non-zero; a field without one follows its `only_when` guard, or is always active when
     * it has none.
     */
    bool evaluateStochastic() const;

    /**
     * @brief Amplitude scale of the `& regen` matrix @p matrix: the value of the parameter
     * its `scale` layer names, or 1.0 when it names none.
     * @param[in] matrix [const std::string&] Name of the `& regen` matrix.
     * @return [Type::real] Amplitude scale applied to the regen noise.
     */
    Type::real regenScale( const std::string& matrix ) const;

    /**
     * @brief What resetSimulationState() should restore; any combination of the three.
     */
    enum ResetFlag : int {
        ResetNone      = 0,      ///< Restore nothing.
        ResetMatrices  = 1 << 0, ///< Wavefunction/reservoir (+ buffers) to initial.
        ResetParams    = 1 << 1, ///< Kernel parameters to startup snapshot.
        ResetEnvelopes = 1 << 2, ///< Envelopes to startup runstrings.
        ResetAll       = ResetMatrices | ResetParams | ResetEnvelopes, ///< Restore everything.
    };

    /**
     * @brief Restore kernel parameters and envelopes to the startup snapshot and re-queue
     * all timeline events, honouring @p flags.
     * The halo size and the subgrid layout are excluded from the restore: they are
     * derived by `Solver::initialize()` after the snapshot is taken, so reverting
     * them to the snapshot's zero values would make every kernel read garbage.
     * @param[in] flags [int] Bitwise OR of ResetFlag values selecting what is restored; defaults to ResetAll.
     */
    void resetSimulationState( int flags = ResetAll );

    /**
     * @brief Rebuild the named envelope from a runstring, as snapshot restore and reset need.
     * Both the namespaced `--envelope <key> ...` spelling and the internal
     * `--<key> ...` spelling used by timeline and snapshot runstrings are accepted.
     * An empty runstring clears the slot.
     * @param[in] key [const std::string&] Envelope key, without dashes; the slot name.
     * @param[in] runstring [const std::string&] Envelope runstring, in either the namespaced or the internal spelling; empty clears the slot.
     * @note A no-op when @p runstring is empty.
     */
    void rebuildEnvelope( const std::string& key, const std::string& runstring );

    /**
     * @brief Fills the run configuration from argv.
     * Order is load-bearing: `--time` precedes `--output` (an unconfigured phase
     * defaults to `t_max/50`), and the envelope slots are filled before the `use_*`
     * flags derive from them. A precision the backend cannot run throws instead of
     * exiting, so a GUI launch keeps its session.
     * The clause parsers below run in the order init() calls them; the ones that read `t_max`,
     * the grid or the envelope slots depend on that order.
     * @param[in] argc [int] Argument count.
     * @param[in,out] argv [char**] Argument vector, `argv[0]` being the program name.
     * @throws std::runtime_error on a malformed clause or an unsupported precision.
     */
    void init( int argc, char** argv );
    /**
     * @brief Parses every `--time` block: the END time, `step <DT>` and `at <T> step <DT>` clauses.
     * Leaves `t_max` and the base `dt` untouched when no block is given, and sorts the explicit
     * dt schedule by trigger time.
     * @param[in] argc [int] Argument count.
     * @param[in,out] argv [char**] Argument vector.
     * @throws std::runtime_error on a duplicate END, a missing value, `start`, or an empty block.
     */
    void parseTimeClauses( int argc, char** argv );
    /**
     * @brief Resets the output state and parses every `--output` and `--process` clause.
     * Fills the global selection, the phase rules (`initial`, `interval`, `final`, `matrices`, `at`),
     * the per-channel cadences and `at` lists and the file format defaults; an unconfigured
     * `interval` or `matrices` phase defaults to `t_max / 50`.
     * @param[in] argc [int] Argument count.
     * @param[in,out] argv [char**] Argument vector.
     * @return [bool] true when a clause without a target set the global cadence.
     * @throws std::runtime_error on a malformed clause.
     * @note Must run after parseTimeClauses().
     */
    bool parseOutputClauses( int argc, char** argv );
    /**
     * @brief Resolves the `matrices` output zone and downsampling against the grid size.
     * @note Must run after the grid size is parsed and after parseOutputClauses().
     */
    void finalizeHistoryZone();
    /**
     * @brief Parses the last `--fft [every] <X>` clause into `fft_cadence`.
     * @param[in] argc [int] Argument count.
     * @param[in] argv [char**] Argument vector.
     */
    void parseFftClause( int argc, char** argv );
    /**
     * @brief Parses `--filehandler threads <n> lru <size>` into the file handler.
     * @param[in] argc [int] Argument count.
     * @param[in] argv [char**] Argument vector.
     */
    void parseFilehandlerClause( int argc, char** argv );
    /**
     * @brief Parses the last `--solver <scheme> [keywords...]` clause.
     * Clears the subgrid layout first, then applies the scheme, execution mode, adaptive
     * stepping, launch-shape and stencil keywords and logs the explicit choices.
     * @param[in] argc [int] Argument count.
     * @param[in,out] argv [char**] Argument vector.
     */
    void parseSolverClause( int argc, char** argv );
    /**
     * @brief Parses the last `--initRandom <amplitude> [seed] [noise type] [corr <length>]` clause.
     * Block-separator tokens (blank or whitespace-only) between the arguments are skipped.
     * @param[in] argc [int] Argument count.
     * @param[in,out] argv [char**] Argument vector.
     */
    void parseInitRandomClause( int argc, char** argv );
    /**
     * @brief Parses the last `--noise <type> [corr <length>] [engine <name>]` clause.
     * Block-separator tokens (blank or whitespace-only) between the arguments are skipped.
     * @param[in] argc [int] Argument count.
     * @param[in,out] argv [char**] Argument vector.
     * @note Must run after the backend is known, since the available RNG engines depend on it.
     */
    void parseNoiseClause( int argc, char** argv );
    /**
     * @brief Resets the boundaries to their default and parses the last `--boundary` clause.
     * One condition applies to both axes; two are taken as x then y.
     * @param[in] argc [int] Argument count.
     * @param[in] argv [char**] Argument vector.
     * @throws std::runtime_error on an unknown condition or an absorber coefficient outside [0, 1].
     */
    void parseBoundaryClause( int argc, char** argv );
    /**
     * @brief Parses the analysis track clauses and loads the observables the active system declares.
     * Gives every requested measurement channel a simulation-time cadence when no global output
     * cadence was set.
     * @param[in] argc [int] Argument count.
     * @param[in] argv [char**] Argument vector.
     * @param[in] output_cadence_given [bool] The value parseOutputClauses() returned.
     * @note Must run after parseEnvelopeSlots(), which provides the FFT mask slots it inspects.
     */
    void parseAnalysisClauses( int argc, char** argv, bool output_cadence_given );
    /**
     * @brief Parses the last `--benchmark` clause, either the runtime benchmark or `benchmark kernels`.
     * @param[in] argc [int] Argument count.
     * @param[in] argv [char**] Argument vector.
     */
    void parseBenchmarkClause( int argc, char** argv );
    /**
     * @brief Parses the last `--jit` clause into `jit`.
     * @param[in] argc [int] Argument count.
     * @param[in] argv [char**] Argument vector.
     */
    void parseJitClause( int argc, char** argv );
    /**
     * @brief Parses the last `--autotune` clause into `autotune`.
     * @param[in] argc [int] Argument count.
     * @param[in] argv [char**] Argument vector.
     */
    void parseAutotuneClause( int argc, char** argv );
    /**
     * @brief Parses the last `--harness <spec> [keywords...]` clause into `harness`.
     * @param[in] argc [int] Argument count.
     * @param[in] argv [char**] Argument vector.
     */
    void parseHarnessClause( int argc, char** argv );
    /**
     * @brief Parses the last `--runs <spec> [keywords...]` clause into `runs`.
     * @param[in] argc [int] Argument count.
     * @param[in] argv [char**] Argument vector.
     */
    void parseRunsClause( int argc, char** argv );
    /**
     * @brief Parses the last `--compare <A> <B> [delta <kind>] [normalize] [out <name>]` clause into `compare`.
     * @param[in] argc [int] Argument count.
     * @param[in] argv [char**] Argument vector.
     */
    void parseCompareClause( int argc, char** argv );
    /**
     * @brief Parses the last `--timeline <file> [offset <time>]` clause.
     * @param[in] argc [int] Argument count.
     * @param[in] argv [char**] Argument vector.
     * @throws std::runtime_error on a missing offset value or an unexpected token.
     */
    void parseTimelineClause( int argc, char** argv );
    /**
     * @brief Derive the grid spacing and the (sub)grid layout from --N / --L / --solver.
     * SSFM indexes the whole grid and transforms it with one 2-D FFT, so a subgrid
     * layout would read the wrong buffer and show a 2x2 seam: it is forced to 1x1.
     * Fused and auto execution tile each subgrid internally, so they also default to
     * 1x1 and only warn when a layout was given explicitly.
     * @throws std::runtime_error when the resolved subgrid layout is invalid.
     */
    void calculateAuto();
    /**
     * @brief Resolve the default timestep (`magic_timestep`), apply it to dt when `--time ... step`
     * was not given, and record `base_dt`.
     * `dt_default` is a reserved parameter name; a system that declares it (the GP
     * systems derive it from m_eff) supplies its own default, otherwise
     * `0.5 * dx * dy` applies.
     * @note Runs after evaluateDerivedFormulas(), since the system may declare `dt_default`.
     */
    void resolveTimestep();
    /**
     * @brief Largest angular frequency of the kinetic term on the grid.
     * For the generic kernel names the kinetic prefactor is the declared system parameters
     * `m_eff_scaled` (-h_bar_s^2 / (2 m_eff)) and `one_over_h_bar_s`, which give
     * omega_max = |m_eff_scaled| * one_over_h_bar_s * 4 * (1/dx^2 + 1/dy^2) for the five-cell
     * Laplacian; the `9cell4th` stencil raises the spectral radius by 4/3. Potentials and
     * nonlinear terms are not included.
     * @return [std::optional<Type::real>] omega_max in 1/time units, or nullopt when the system does
     * not declare both parameters as non-zero reals (a custom system with its own kinetic term).
     */
    std::optional<Type::real> kineticOmegaMax() const;
    /**
     * @brief Rejects the impossible combinations among the parsed inputs.
     * Throws rather than exiting: the GUI constructs SystemParameters to validate a
     * Launch runstring while windows are open. Each failure is printed and collected,
     * so the thrown message lists everything that is wrong at once.
     * @throws std::runtime_error when a combination of inputs is impossible, a tracker names a matrix the active system does not declare, or a `--trackPoint` pixel or `--trackCut` index lies outside the grid; the message lists every problem found.
     * @note `--benchmark kernels` never integrates, so the dt/t_max relation is not
     *       checked in that mode. A `compute cached` slot on a moving envelope is
     *       rewritten to `device`, warning once per offending slot.
     */
    void validateInputs();
    /**
     * @brief Build the pseudo-adaptive dt schedule from the temporal envelopes.
     * Requires the final `base_dt`, so it runs after calculateAuto(). Duplicate
     * `(t, dt)` pairs are dropped with a tolerance because toRunstring() re-parses
     * its own output, which would otherwise re-derive them on every relaunch.
     */
    void buildDtScheduleFromEnvelopes();
    /**
     * @brief Serializes the live configuration back to a CLI runstring.
     * Only explicitly chosen launch-shape values are emitted: calculateAuto() and
     * the autotuner always fill the block size and subgrid layout, so emitting them
     * would pin the axes a relaunch should re-tune. Each keyword block is the
     * inverse of its parser, and order matters where a keyword takes trailing
     * tokens.
     * @return [std::string] One `--flag ...` clause per line, in the order the parsers need.
     */
    std::string toRunstring() const;

    /**
     * @brief The text after `--solver` that reproduces the current solver choices.
     * Always names the scheme and the execution mode (the parser defaults to `fused`, so a
     * sequential run must say so), then the adaptive, launch-shape, batch and stencil keywords
     * that were chosen explicitly (the adaptive `max` only when given, so the scheme's stability bound stays derived). It is what toRunstring() emits and what the registry shows
     * as the `--solver` value.
     * @return [std::string] Clause such as `RK4 fused batch 32 hamilton 9cell`.
     */
    std::string toSolverClause() const {
        std::ostringstream ss;
        ss << iterator << " " << executionModeName( execution_mode );
        if ( use_adaptive_timestep ) {
            ss << " adaptive tol " << tolerance << " min " << dt_min;
            if ( dt_max_explicit ) ss << " max " << dt_max;
        }
        if ( block_size_explicit ) ss << " blocksize " << block_size;
        if ( subgrids_explicit ) ss << " subgrid " << p.subgrids_columns << " " << p.subgrids_rows;
        if ( fused_tile_explicit ) ss << " tile " << fused_tile_c << " " << fused_tile_r;
        if ( batch_explicit )
            ss << " batch " << ( batch_mode == BatchMode::Off ? std::string( "nobatch" )
                                : batch_mode == BatchMode::Auto ? std::string( "auto" )
                                                                : std::to_string( batch_steps ) );
        if ( hamilton_stencil_explicit ) ss << " hamilton " << hamilton_stencil;
        return ss.str();
    }

    /**
     * @brief Selects the active system document from the last `--system` token, defaulting to
     * `gpscalar`, and fills the value store with its declared defaults.
     * The last `--system` in argv wins, so an explicit CLI block overrides the one
     * prepended from an imported project.
     * @param[in] argc [int] Number of command-line arguments.
     * @param[in,out] argv [char**] Command-line arguments scanned for `--system`.
     * @throws std::runtime_error when `--system` has no value, or the system is unknown, unreadable or not a valid document.
     * @note Inline `<param> <value>` pairs are applied afterwards by applySystemParameterValues().
     */
    void resolveActiveSystem( int argc, char** argv );
    /**
     * @brief Applies the inline `<param> <value>` pairs of every `--system` block that names the
     * active system.
     * A later block overrides an earlier one, so an explicit CLI block beats the
     * block prepended from an imported project. Each value is parsed with its declared
     * unit, validated against the declaration and stored through setSystemValue().
     * @param[in] argc [int] Number of command-line arguments.
     * @param[in,out] argv [char**] Command-line arguments scanned for `--system` blocks.
     * @throws std::runtime_error when a parameter is unknown, derived, missing its value or fails validation.
     * @note Before the first derived-formula evaluation the values are only stored; the
     * evaluation runs after calculateAuto(), because a formula may use the grid built-ins.
     */
    void applySystemParameterValues( int argc, char** argv );
    /**
     * @brief Stores the declared default of every non-derived parameter that has no value yet.
     * @note Derived parameters are filled by evaluateDerivedFormulas().
     */
    void initializeSystemValues();
    /**
     * @brief Evaluates every `FORMULA(...)` parameter in declaration order and stores the result.
     * Declaration order is enough: the parser guarantees a formula references only
     * built-ins and earlier parameters, so one pass resolves every value. A complex
     * result for a parameter declared real is an error.
     * @throws std::runtime_error when a formula cannot be evaluated or yields a complex value for a real parameter.
     * @note The first evaluation runs after calculateAuto(), because a formula may use
     * the grid built-ins; later ones run after every setSystemValue().
     */
    void evaluateDerivedFormulas();

    /**
     * @brief Value of a derived-formula / guard identifier: a built-in scalar
     *        (builtin_scalars.hpp) first, then a declared system value. Throws
     *        std::runtime_error for an unknown identifier.
     * Built-ins (grid geometry, time, constants) are consulted first; the parser
     * rejects a declared parameter that would shadow one.
     * @param[in] name [const std::string&] Identifier to resolve.
     * @throws std::runtime_error when no built-in scalar or system value has that name.
     * @return [ParamValue] Current value of the identifier.
     */
    ParamValue resolveIdentifier( const std::string& name ) const;
    /**
     * @brief Evaluate the document's `-- Guards --` into `guard_defines` and cache the `use_*`
     * booleans from the guard names.
     * A guard's identifier resolves against the declared system values first and the
     * built-in scalars second; a complex or string value is not comparable.
     * @note Called once from the argv constructor, after evaluateDerivedFormulas() so a guard
     * may reference a derived parameter.
     */
    void evaluateSystemGuards();

    /**
     * @brief Reports whether a fresh guard evaluation differs from the cached one.
     * The previous map is copied first because evaluateSystemGuards() overwrites the
     * cache in place.
     * @return [bool] true when any guard value changed.
     * @note Every live feature toggle is gated by this map, so a live edit that may flip a
     * guard must refresh it before the next plan re-record. Called only on live mutations.
     */
    bool refreshGuards();

    /**
     * @brief Build the EnvelopeRegistry from the active document: one slot per `& envelope`
     * matrix, each owning an empty Envelope.
     * @param[in] argc [int] Number of command-line arguments.
     * @param[in,out] argv [char**] Command-line arguments; the active document is read from the global system state.
     * @note Called early in init(), before parseEnvelopeSlots() and the `use_*` flags.
     */
    void buildEnvelopeRegistry( int argc, char** argv );
    /**
     * @brief Parse every `--envelope <slot> <envelope arguments...>` block into its slot.
     * Slots are ordered by first appearance so the emitted runstring is
     * deterministic; a `NAME1+NAME2` spec gives every named slot the same block.
     * @param[in] argc [int] Number of command-line arguments.
     * @param[in,out] argv [char**] Command-line arguments scanned for `--envelope` blocks.
     * @throws std::runtime_error when a block names an undeclared slot or an envelope argument is invalid.
     * @note Must run after buildEnvelopeRegistry() and before the `use_*` flags are derived
     * from the declared slots. Throws on an unknown slot name.
     */
    void parseEnvelopeSlots( int argc, char** argv );
    /**
     * @brief Parses every `--zone` clause into `zones`: resolves `pos` and `auto` requests against the grid and
     * the envelopes, then validates the zone list (see Zones::validateZones()).
     * `auto` stacks surround each spatially localized envelope term at its initial position; time dependence and
     * movement are ignored.
     * @param[in] argc [int] Argument count.
     * @param[in,out] argv [char**] Argument vector scanned for `--zone` clauses.
     * @throws std::runtime_error (Zones::ZoneError) when a clause is malformed or the zone list violates a zone rule.
     * @note Must run after the grid, boundary, solver, noise and envelope clauses.
     */
    void parseZoneClauses( int argc, char** argv );
    /**
     * @brief The base grid the zones refine: points, size and periodicity of the current parameters.
     * @return [Zones::GridSpec] The grid.
     */
    Zones::GridSpec zoneGrid() const;
    /**
     * @brief The scheme-dependent zone rules of the current parameters: stage count of the iterator, stencil radius, restriction kind (block mean when noise is on), SSFM refusal.
     * @return [Zones::ZoneRules] The rules.
     */
    Zones::ZoneRules zoneRules() const;
    /**
     * @brief Resolves `cells`, `pos` and `auto` requests against the current grid and envelopes (see Zones::resolveZones()).
     * @param[in] requests [const std::vector<Zones::ZoneRequest>&] Parsed requests.
     * @throws Zones::ZoneError When a `pos` request has a non-positive size.
     * @return [Zones::ZoneResolution] The zones in request order plus notes and warnings.
     */
    Zones::ZoneResolution resolveZoneRequests( const std::vector<Zones::ZoneRequest>& requests ) const;
    /**
     * @brief Validates a zone list against the current grid and rules and makes it the run's zones.
     * Clears `zones` and `zone_hierarchy` first, so a failed call leaves the run without zones.
     * @param[in] list [const std::vector<Zones::Zone>&] Resolved zones in priority order; empty clears the zones.
     * @throws Zones::ZoneError When a zone rule is violated (`ZoneError::zone` names the offending zone).
     */
    void applyZones( const std::vector<Zones::Zone>& list );
    /**
     * @brief Merges the zones that lie inside a zone of the same level (Zones::mergeContainedZones()) and prints one info line naming the number of absorbed zones when any was.
     * The one entry through which a requested zone list becomes the run's list: the command line, Solver::setZones() and the GUI commit all call it.
     * @param[in] list [const std::vector<Zones::Zone>&] Requested zones in priority order.
     * @param[in] grid [const Zones::GridSpec&] Base grid the zones refer to.
     * @return [std::vector<Zones::Zone>] The merged list.
     */
    static std::vector<Zones::Zone> mergeZones( const std::vector<Zones::Zone>& list, const Zones::GridSpec& grid );
    /**
     * @brief Bytes one cell of a refined level holds: every state component, current and step buffer, at the run precision.
     * @return [double] Bytes per cell.
     */
    double zoneBytesPerCell() const;
    /**
     * @brief Prints the notice that zones are experimental, plus the atlas, memory and substep summary (state memory, transfer tables).
     * Does nothing without zones. Printed for a simulation and for `--validate`.
     */
    void reportZones() const;
    /**
     * @brief The refinement summary the CLI prints: per level the zone count, atlas size, state memory and level steps per base step, then the totals and the
     * transfer-table memory (`PatchHierarchy::describe()`), headed by the bytes-per-cell the memory figures count.
     * @return [std::string] The multi-line summary, or an empty string without zones.
     */
    std::string zoneSummary() const;
    /**
     * @brief Mutable envelope slot by name (nullptr when unknown).
     * @param[in] name [const std::string&] Envelope slot name.
     * @return [Envelope*] Matching envelope, or nullptr when unknown.
     */
    Envelope* envelopeSlot( const std::string& name );
    /**
     * @brief Const envelope slot by name (nullptr when unknown).
     * @param[in] name [const std::string&] Envelope slot name.
     * @return [const Envelope*] Matching envelope, or nullptr when unknown.
     */
    const Envelope* envelopeSlot( const std::string& name ) const;

    /**
     * @brief Guard result (0/1); 0 when the guard is not declared.
     * @param[in] name [const std::string&] Guard name.
     * @return [int] 1 when the guard holds, otherwise 0.
     */
    int guardValue( const std::string& name ) const {
        const auto it = guard_defines.find( name );
        return it == guard_defines.end() ? 0 : it->second;
    }
    /**
     * @brief Stored value of @p name, or a zero real when the store has none.
     * @param[in] name [const std::string&] Parameter name.
     * @return [ParamValue] Stored value, or a real zero.
     * @note Once the system is resolved, setSystemValue() re-evaluates the derived formulas, so
     * a live edit of a base parameter reaches every value derived from it.
     */
    ParamValue systemValue( const std::string& name ) const;
    /**
     * @brief Stores a value for @p name and re-evaluates the derived formulas.
     * Before the first evaluation the grid built-ins are unresolved, so the value is
     * stored without deriving anything. Afterwards the write is transactional: a
     * value whose derived formulas fail (a division by a new zero turning a real
     * formula complex, say) is rolled back to the previous base and derived values.
     * @param[in] name [const std::string&] Parameter name.
     * @param[in] v [const ParamValue&] Value to store; derived parameters are recomputed from it.
     * @note A rejected value is reported through `print::error` and does not throw. A live edit
     * of a base parameter reaches every value derived from it.
     */
    void setSystemValue( const std::string& name, const ParamValue& v );
    /**
     * @brief True when the store holds a value for @p name.
     * @param[in] name [const std::string&] Parameter name.
     * @return [bool] true when a value is stored.
     */
    bool hasSystemValue( const std::string& name ) const;

    /**
     * @brief `--system <name> <param> <value> ...` line for toRunstring().
     * @return [std::string] `--system <name>` followed by every stored non-derived parameter as `<param> <value>`, terminated by a newline.
     */
    std::string toSystemRunstring() const;

    /**
     * @brief Build the run's unit table from the active system's `-- Units --`
     *        section (plus the hardcoded SI table). Safe to call more than once.
     * A declaration is a base unit when `:` precedes `=` on the line; otherwise it
     * is a custom unit of the form `<name> = <factor> <unit-expr>`.
     * @throws std::runtime_error when a unit declaration is malformed or inconsistent.
     */
    void buildUnitSystem();

    /**
     * @brief The run's unit table (valid once buildUnitSystem() has run).
     * @return [const Units::UnitSystem&] Unit table of the active system.
     */
    const Units::UnitSystem& units() const { return units_; }

    /**
     * @brief True once buildUnitSystem() has populated the table.
     * @return [bool] true when the table has been built.
     */
    bool unitsReady() const { return units_ready_; }

    /**
     * @brief Parse a CLI quantity of dimension @p dim in the active system's base unit,
     * logging any conversion.
     * @param[in] text [const std::string&] CLI text with an optional unit suffix.
     * @param[in] dim [Units::Dim] Dimension whose base unit the result is expressed in.
     * @param[in] label [const std::string&] Argument name used in log and error messages.
     * @throws std::runtime_error on an unknown or mismatched unit, so trailing garbage is never
     * silently dropped.
     * @return [Type::real] Value in the base unit of @p dim.
     */
    Type::real parseQuantityArg( const std::string& text, Units::Dim dim, const std::string& label );

    /**
     * @brief Parse a CLI quantity against a declared unit expression, logging any conversion.
     * An unparseable declared unit falls back to a number-only parse: a legacy
     * annotation must never reject an otherwise valid run.
     * @param[in] text [const std::string&] CLI text with an optional unit suffix.
     * @param[in] expectedUnit [const std::string&] Declared unit expression the result is expressed in.
     * @param[in] label [const std::string&] Argument name used in log and error messages.
     * @throws std::runtime_error when the text is not a number or its unit is unknown or mismatched.
     * @return [Type::real] Value in @p expectedUnit.
     */
    Type::real parseQuantityIn( const std::string& text, const std::string& expectedUnit,
                                const std::string& label );

    /**
     * @brief Parse a `ParamValue` for a declared system parameter, honouring its `& unit`.
     * @param[in] decl [const System::ParameterDecl&] Declaration of the parameter.
     * @param[in] text [const std::string&] CLI text with an optional unit suffix.
     * @return [ParamValue] Value converted to the parameter's declared type and unit.
     */
    ParamValue parseSystemParameterValue( const System::ParameterDecl& decl, const std::string& text );

    /**
     * @brief Prints the `--help` reference in text, Markdown or JSON.
     * Every CLI flag is a ParameterRegistry entry, so this file renders one table and
     * adding a flag means adding one entry there. A filter that names a section (or
     * the active system itself) selects that whole section; any other filter selects
     * matching entries. Entries are deduplicated by key and kept in registry order.
     * @param[in] options [const HelpOptions&] What to print and in which format.
     */
    void printHelp( const HelpOptions& options );
    /**
     * @brief Prints the parameter, envelope and runtime report of a finished run.
     * The parameter and envelope blocks go through `print::result`, which is
     * unfiltered, so `--cli mute` still shows the run's outcome. The device report
     * below ranks as info and is suppressed by it, and the closing rule is printed as
     * a result again so the block closes either way. The steady rate uses the steady
     * window only (first output step excluded, reported as preparation).
     * @param[in] timeit_times [std::map<std::string, std::vector<double>>] Duration in seconds of every timed call, keyed by timer label.
     * @param[in] timeit_times_total [std::map<std::string, double>] Accumulated time in seconds, keyed by timer label.
     */
    void printSummary( std::map<std::string, std::vector<double>> timeit_times, std::map<std::string, double> timeit_times_total );
    /**
     * @brief Prints the backend table and the devices each backend can see.
     * The RNG engines are listed per backend because the answer differs: cuRAND is a
     * CUDA library with no Vulkan equivalent.
     */
    void printCapabilities();
    /**
     * @brief Hands one progress sample to the print module.
     * The print module owns the terminal: it picks the live block, milestone text,
     * JSON records or nothing from `--cli` and the TTY state, and throttles itself.
     * The duration and iterations describe the steady window only, so the ETA is
     * derived from the steady rate rather than from t = 0.
     * @param[in] complete_duration [double] Steady-state wall elapsed time, excluding the first-step
     * preparation.
     * @param[in] complete_iterations [double] Iterations in that window.
     * @param[in] t_start [double] Simulation time at the steady-state origin.
     */
    void printCMD( double complete_duration, double complete_iterations, double t_start );
    /**
     * @brief Erases the live progress block and flushes the buffered log lines.
     */
    void finishCMD();
};

/**
 * @brief Serializes, re-parses into a fresh SystemParameters and diffs the two.
 * @param[in] system [const SystemParameters&] Configuration to serialise and re-parse.
 * @return [int] Process exit code, 0 when the round trip is a fixed point and the re-parse raised no warning.
 * @note toRunstring() is the only way a run is rebuilt, so serialise, re-parse and serialise
 * must reproduce the identical string. This reports the differing lines when it does not, but
 * cannot catch a value that is never emitted at all. Runs no simulation and needs no device.
 */
int runstringRoundtripTest( const SystemParameters& system );

/**
 * @brief Parse the `--cli` keyword block and the `-headless` shorthand from argv into @p cli.
 * A relative `logfile` is resolved against the run workspace (`--path`), not the
 * process cwd, and `logs` is clamped to the 20 rows the renderer supports.
 * @param[in] argc [int] Argument count.
 * @param[in,out] argv [char**] Argument vector.
 * @param[in,out] cli [CliConfig&] Receives the parsed policy; fields not mentioned keep their values.
 * @note Called before the --help branch and before init(), so the requested colour and
 * progress policy also applies to the banner and --help.
 */
void parseCliPolicy( int argc, char** argv, CliConfig& cli );

}

