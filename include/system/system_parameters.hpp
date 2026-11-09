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
#include <bit>
#include <string>
#include <unordered_map>
#include "core/types.hpp"
#include "dsl/kernel_format.hpp"
#include "system/boundary.hpp"
#include "system/cadence.hpp"
#include "system/output_plan.hpp"
#include "system/output_schedule.hpp"
#include "system/param_value.hpp"
#include "system/units.hpp"
#include "system/filehandler.hpp"
#include "system/envelope.hpp"
#include "system/definition/envelope_registry.hpp"
#include "system/change_timeline.hpp"
#include "system/config/run_configs.hpp"
#include "misc/timeit.hpp"
#include "analysis/analysis_engine.hpp"

namespace PHOENIX {

/**
 * @brief How a scheme's generated stage sequence is executed (D-D1-2).
 *
 * `Sequential` is the historical global-intermediate path: every RK stage is
 * written to its own device grid and the next stage reads it back. `Fused` keeps
 * the dependent stages local to a subgrid and writes only the final state.
 * `Auto` (D-D1-9) lets the launch-shape autotuner measure both and pick one;
 * without `--autotune` it resolves to `Sequential`.
 */
enum class ExecutionMode { Sequential, Fused, Auto };

/** @brief Lowercase CLI/JSON spelling of an execution mode ("sequential" | "fused" | "auto"). */
inline const char* executionModeName( ExecutionMode m ) {
    switch ( m ) {
        case ExecutionMode::Fused: return "fused";
        case ExecutionMode::Auto:  return "auto";
        case ExecutionMode::Sequential: break;
    }
    return "sequential";
}

/**
 * @brief How many fixed steps are folded into one recorded plan / GPU submission
 *        (`--solver ... batch ...`).
 *
 * The recorded plan's per-submission driver latency is the dominant cost of a
 * small step, so folding several steps under one replay gives a large speedup.
 * `Auto` picks the largest batch that divides the steps until the next output /
 * FFT / timeline boundary (so the batch length — and the plan — stays stable
 * across an interval); `Fixed` pins the count (still capped short of the next
 * boundary); `Off` submits one step at a time.
 */
enum class BatchMode { Off, Auto, Fixed };

/** @brief Lowercase CLI spelling of a batch mode ("off" | "auto" | "fixed"). */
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
 */
inline bool parseExecutionMode( const std::string& s, ExecutionMode& out ) {
    if ( s == "sequential" || s == "seq" ) { out = ExecutionMode::Sequential; return true; }
    if ( s == "fused" )                    { out = ExecutionMode::Fused; return true; }
    if ( s == "auto" )                     { out = ExecutionMode::Auto; return true; }
    return false;
}

/**
 * @brief Arguments for `SystemParameters::printHelp`.
 *
 * `verbose` selects long descriptions + examples; `markdown` selects the Markdown
 * table; `filters` are the optional `--help <topic>` keywords (empty = every
 * section).
 */
struct HelpOptions {
    bool verbose = false;
    bool markdown = false;
    bool json = false;
    std::vector<std::string> filters;
};

/**
 * @brief Lightweight System Class containing all of the required system variables.
 * The System class reads the inputs from the commandline and saves them. The system class
 * also contains envelope wrappers for the different system variables and provides a few
 * helper functions called by the main loop cpu functions.
 */
class SystemParameters {
   public:
    /**
     * @brief Solver-owned, system-agnostic state: grid and subgrid geometry, time,
     *        and boundary flags.
     *
     * The kernel-visible subset is served through the built-in scalar table
     * (system/definition/builtin_scalars.hpp). Every physics value is a declared
     * system parameter held in `system_values`, never a field here.
     */
    struct KernelParameters {
        /**
         * @brief User-provided default constructor.
         *
         * MUST not be `= default` or omitted (see the Envelope() comment in
         * envelope.hpp). Prevents MSVC Release from treating KernelParameters as
         * an aggregate POD and bulk-initialising SystemParameters via memset,
         * which would corrupt the std::vector members of the neighbouring
         * Envelope objects. The default member initializers below still apply
         * (they run before its empty body), so a `--help` render before init()
         * reads zeros instead of indeterminate values.
         */
        KernelParameters() {}

        Type::uint32 N_c = 0, N_r = 0, N2 = 0; ///< Grid dimensions and their product.
        Type::uint32 halo_size = 0;    ///< Halo-ring width for subgrid exchange.
        Type::uint32 subgrid_N_c = 0, subgrid_N_r = 0, subgrid_N2 = 0, subgrid_N2_with_halo = 0, subgrid_row_offset = 0; ///< Subgrid tile geometry.
        Type::uint32 subgrids_columns = 0, subgrids_rows = 0; ///< Independent per axis: any c x r layout that divides N_c x N_r is allowed.
        Type::real t = 0, dt = 0; ///< Current simulation time and timestep.

        Type::real L_x = 0, L_y = 0, dx = 0, dy = 0, dV = 0, one_over_dx2 = 0, one_over_dy2 = 0, m2_over_dx2_p_dy2 = 0; ///< System geometry and derived spacing terms.

        /// @brief Per-axis boundary condition. `periodic_boundary_*` is kept in
        ///        sync as the cheap flag the kernels and batching code read.
        BoundarySpec boundary_x, boundary_y;
        bool periodic_boundary_x = false, periodic_boundary_y = false; ///< Derived: boundary_*.kind == Periodic.

    } kernel_parameters;
    /** @brief Truncated alias for the kernel parameters so we can use p. instead of kernel_parameters. */
    KernelParameters& p = kernel_parameters;

    Type::uint32 iteration;  ///< Current iteration index.
    bool disableRender;      ///< True when live rendering is disabled.

    Type::real t_max, dt_max, dt_min, tolerance, random_system_amplitude; ///< RK solver limits.
    /**
     * @brief The default timestep when `--tstep` is not given: the active
     *        system's reserved parameter `dt_default` when it declares one, else
     *        the generic `0.5 * dx * dy`. Set by resolveTimestep().
     */
    Type::real magic_timestep;

    /**
     * @brief FFT-filter cadence (`--fft [every <X[unit]>]`).
     *
     * Controls how often `applyFFTFilter` runs (and, consequently, whether the
     * FFT scratch/mask is considered scheduled output). OFF by default: the old
     * `--fftEvery 1` default is gone, so a configured `& fft mask <matrix>` filter is
     * inert unless `--fft` is given.
     */
    Cadence fft_cadence;

    Type::uint32 block_size, omp_max_threads; ///< Kernel block size and host thread count.

    int cuda_device = 0; ///< Device index for the selected backend (--gpu N).

    /**
     * @brief Compute backend selected at runtime via --backend.
     *
     * Must be one of BackendRegistry::all(); validated by the ParameterRegistry
     * setter. The default is the registry's first compiled-in backend, applied in
     * the SystemParameters constructor — NOT a literal, so a Vulkan-only build
     * (PHOENIX_BACKEND_CUDA=OFF) without --backend still lands on "vulkan"
     * instead of a CUDA name the binary cannot use.
     */
    std::string backend;

    /**
     * @brief True when the user passed `--backend` explicitly. Lets the
     * auto-selected default fall back to another compiled-in backend when the
     * preferred one's runtime is missing, without overriding an explicit choice.
     */
    bool backend_explicit = false;

    /**
     * @brief Device precision ceiling: the MAX element precision the run's DSL
     *        kernels and device matrices may use.
     *
     * The host side is always fp64 and converts at the matrix boundary. Each
     * kernel binding resolves to the highest declared type <= this ceiling; the
     * declaration is the FLOOR — an "always fp64" buffer keeps fp64 under any
     * ceiling. fp16 demotes only real buffers that declare it; complex has no
     * fp16 in the catalog, so it stays complex32. CLI --precision; requires a
     * restart. Default fp32 (fastest); a single binary runs any ceiling at
     * runtime.
     */
    DSL::PrecisionCeiling precision = DSL::PrecisionCeiling::FP32;

    bool randomly_initialize_system; ///< Randomly initialize the system.

    std::string iterator;         ///< Selected time-stepping iterator.
    /**
     * @brief Execution strategy for the selected scheme (D-D1-3).
     *
     * Selected with `--solver <scheme> [sequential|fused] [adaptive]`; the mode
     * and `adaptive` keywords may follow the scheme in any order. Defaults to
     * FUSED: for a fixed-step scheme the whole plan then runs as one tiled
     * kernel per subgrid, which moves ~4 field passes per step instead of ~23
     * and launches 2 kernels instead of 8. It degrades automatically and
     * silently to the sequential path where it cannot apply (SSFM, adaptive
     * stepping, no tile fitting shared memory) — see SolverFactory::create.
     */
    ExecutionMode execution_mode = ExecutionMode::Fused;
    bool execution_mode_explicit = false; ///< true when the mode came from the CLI/project (gates the fallback note)
    bool use_adaptive_timestep = false; ///< True when adaptive timestepping is requested (the `adaptive` keyword).

    /**
     * @brief Built-in 2D Laplacian selected for the generic kernel names
     *        (`hamilton_2d` / `derivative_stencil_2d`).
     *
     * `--solver <scheme> hamilton <5cell|9cell|9cell4th>`; default `5cell` keeps
     * the historical five-point stencil. A system body that names a concrete
     * stencil (`derivative_stencil_2d_9cell_4th`) pins it regardless of this
     * setting. The DSL emitter expands the generic call to the selected
     * stencil's code, so the choice is baked into the emitted kernel (and its
     * JIT cache key) and changes nothing at runtime.
     */
    std::string hamilton_stencil = "5cell";
    bool hamilton_stencil_explicit = false; ///< true when set on the CLI (for toRunstring + logging)
    /** @brief Neighbour radius of the selected built-in stencil (set by the solver). */
    Type::uint32 stencil_radius = 1;

    /**
     * @brief Step batching for the recorded plan (`--solver ... batch ...`).
     *
     * `Auto` (default) folds the largest count that divides the interval to the
     * next boundary; `Fixed` uses batch_steps; `Off` disables batching.
     */
    BatchMode batch_mode = BatchMode::Auto;
    Type::uint32 batch_steps = 16;  ///< steps per plan when batch_mode == Fixed
    bool batch_explicit = false;    ///< true when set on the CLI (for toRunstring + logging)

    Type::uint32 random_seed; ///< Seed for the random number generator.

    /**
     * @brief RNG engine for the stochastic noise (philox | curand).
     *
     * The CUDA backend exposes both; philox is the cross-backend default, curand
     * is the native-CUDA stream engine.
     */
    std::string rng_engine = "philox";

    /**
     * @brief Bake kernel parameters as immediates at codegen (`-bake`).
     *
     * When true the JIT kernels are compiled with the physics constants (all
     * scalars except t/dt/t_max, which stay runtime) baked into the source, so a
     * parameter change recompiles + re-records the graph. When false (default)
     * they are vector-loaded and edits need no recompile.
     */
    bool bake_parameters = false;

    /**
     * @brief Launch directive (`-start`): construct the solver straight from the
     *        parsed command line.
     *
     * Describes HOW the run was started, not WHAT is simulated, so toRunstring()
     * never emits it.
     */
    bool start_immediately = false;

    /**
     * @brief Stochastic noise distribution: "gauss" (default) | "random" (uniform)
     *        | "perlin" (spatially correlated Gaussian).
     *
     * Consumed by the RNG backend.
     */
    std::string noise_type = "gauss";

    /**
     * @brief Correlation length of the perlin noise in physical units (only used when
     * noise_type == "perlin").
     */
    Type::real noise_correlation_length = 1.0;

    /**
     * @brief Distribution used by `--initRandom` for the INITIAL state only:
     *        "uniform" (default, bit-identical to the historical draw) | "gauss"
     *        | "perlin" (spatially correlated). Independent of `noise_type`,
     *        which controls the per-step stochastic term.
     */
    std::string init_noise_type = "uniform";
    /** @brief Correlation length for `--initRandom ... perlin` (base length unit). */
    Type::real init_noise_correlation_length = 1.0;

    Type::uint32 history_matrix_start_x = 0, history_matrix_start_y = 0, history_matrix_end_x = 0, history_matrix_end_y = 0;
    Type::uint32 history_matrix_output_increment = 1;   ///< Legacy/GUI single subsample (sets both axes).
    Type::uint32 history_matrix_output_increment_x = 1; ///< History x subsample (--output matrices downsample).
    Type::uint32 history_matrix_output_increment_y = 1; ///< History y subsample.
    bool do_output_history_matrix = false;            ///< True when history matrices are written.
    Type::real output_history_start_time = 0.0;       ///< Only output history matrices after this time.
    /**
     * @brief Stop outputting history matrices after this time (0 = until simulation end).
     *
     * Registry-owned (--historyEndTime) and therefore
     * initialised HERE rather than in init(): the registry pass
     * (applyParametersFromArgv) runs before init()'s history block, so a default
     * assigned in that block would clobber a value given on the command line.
     * Keep the registry the only writer for anything with a cli_arg key.
     */
    Type::real output_history_end_time = 0.0;
    OutputSchedule output_schedule;           ///< Global + per-channel output/measurement cadences.
    OutputPlan     output_plan;               ///< Structured `--output initial/final/interval/matrices` phases.

    /**
     * @brief True when the user set an explicit global `--output ... every`
     * cadence. Together with `do_output_history_matrix` it selects the binary
     * default file format (D-E1-4).
     */
    bool output_cadence_explicit = false;

    bool do_overwrite_dt; ///< True when the timestep may be overwritten.

    /**
     * @brief Pseudo-adaptive dt schedule: sorted (trigger_time, new_dt) pairs.
     * At each trigger_time, p.dt is changed to new_dt.
     */
    std::vector<std::pair<Type::real, Type::real>> dt_schedule;
    Type::real base_dt = 0.0; ///< dt after resolveTimestep(); used as restore target by envelope ads.

    Type::real imag_time_amplitude = 0.0; ///< Amplitude of the imaginary-time propagation.
    /**
     * @brief Whether imaginary-time propagation is active at all.
     *
     * The amplitude is only applied when this is set, so the GUI can show a clear
     * Imaginary Time checkbox independent of the amplitude value (0 already means
     * "off", but editing the amplitude down to 0 must not silently disable the
     * feature).
     */
    bool use_imaginary_time = false;


    bool started_without_args = false; ///< True when the program was launched with no CLI arguments.

    /**
     * @brief Test hook: exercise the backend-migration scaffold (drain -> re-record ->
     * restore round-trip) before the simulation starts.
     */
    bool test_backend_migration = false;

    /**
     * @brief Test hook: check that toRunstring() is a fixed point (see
     * runstringRoundtripTest below). Set by --test-runstring-roundtrip; never
     * emitted by toRunstring(), so the re-parsed system does not re-run the test.
     */
    bool test_runstring_roundtrip = false;

    /**
     * @brief Run-mode configuration structs, aliased from PHOENIX namespace scope.
     *
     * The structs live in include/system/config/ (BenchmarkConfig, CliConfig,
     * JitConfig, AutotuneConfig, HarnessConfig), so a consumer can include just
     * the one it needs. These aliases keep the `SystemParameters::JitConfig`
     * spelling of every existing call site valid. DebugConfig is nested inside
     * JitConfig (`--jit debug ...`) and is reached as `SystemParameters::jit.debug`.
     */
    using BenchmarkConfig = PHOENIX::BenchmarkConfig;
    using CliConfig       = PHOENIX::CliConfig;
    using JitConfig       = PHOENIX::JitConfig;
    using AutotuneConfig  = PHOENIX::AutotuneConfig;
    using HarnessConfig   = PHOENIX::HarnessConfig;
    using RunsConfig      = PHOENIX::RunsConfig;

    /**
     * @brief RUNTIME benchmark configuration — see BenchmarkConfig in
     * system/config/benchmark_config.hpp.
     */
    BenchmarkConfig benchmark;

    /** @brief --cli — see CliConfig in system/config/cli_config.hpp. */
    CliConfig cli;

    /**
     * @brief --jit — see JitConfig in system/config/jit_config.hpp.
     *        Kernel-source dumping (`--jit debug ...`) lives in `jit.debug`.
     */
    JitConfig jit;

    /** @brief --autotune — see AutotuneConfig in system/config/autotune_config.hpp. */
    AutotuneConfig autotune;

    /**
     * @brief True when the user passed `--solver ... blocksize` / `... subgrid`
     *        on the command line (or via the GUI).
     *
     * The autotuner treats an explicit value as an override: that axis is not
     * swept and never changed.
     */
    bool block_size_explicit = false;
    bool subgrids_explicit = false;

    /**
     * @brief `--solver ... tile <c> <r>`: force the fused-RK interior tile
     *        (D-D1-10).
     *
     * Freezes the fused tile axis: the execution-mode tuner sweeps only this
     * tile (if it fits) instead of its candidate set. 0/0 with the keyword absent.
     */
    Type::uint32 fused_tile_c = 0;
    Type::uint32 fused_tile_r = 0;
    bool fused_tile_explicit = false;

    /** @brief --harness — see HarnessConfig in system/config/harness_config.hpp. */
    HarnessConfig harness;

    /**
     * @brief --runs — see RunsConfig in system/config/runs_config.hpp.
     *
     * Production batch mode (M6.4): many full runstrings sequentially in one
     * process, sharing the JIT cache.
     */
    RunsConfig runs;

    /**
     * @brief Headless analysis tooling (--trackPoint / --trackCut / --matrixStats).
     *
     * Populated by the CLI parser in system_initialization.cpp and consumed by
     * the SimulationSession's AnalysisEngine. Empty when no analysis was asked for.
     */
    std::vector<PHOENIX::Analysis::PointTrackSpec>  analysis_point_tracks;
    std::vector<PHOENIX::Analysis::CutTrackSpec>    analysis_cut_tracks;
    std::vector<PHOENIX::Analysis::MatrixStatsSpec> analysis_matrix_stats;

    /**
     * @brief Analysis: `-- Observables --` (copied from the active document),
     *        `--trackTopology` and `--trackMode` specs.
     *
     * Filled by init(): observables from the system document, topologies/modes
     * from the CLI. Consumed by the AnalysisEngine through the session.
     */
    std::vector<PHOENIX::Analysis::ObservableSpec>    analysis_observables;
    std::vector<PHOENIX::Analysis::TopologyTrackSpec> analysis_topology_tracks;
    std::vector<PHOENIX::Analysis::ModeTrackSpec>     analysis_mode_tracks;

    bool analysis_requested = false; ///< True when any headless analysis tooling was requested on the command line.

    /**
     * @brief True when runtime benchmarking is active for the current step.
     *
     * Enabled AND inside the record window AND within the step limit AND below
     * the cache-size cap. Evaluated per step by the kernels.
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
    bool           timeline_offset_override_set = false;
    ChangeTimeline timeline;           ///< Replay engine: events loaded from file.

    /**
     * @brief Snapshot of the kernel parameters as resolved at startup (after init,
     * calculateAuto, buildDtScheduleFromEnvelopes, validateInputs). Restored by
     * resetSimulationState() ("Reset to Initial" in the GUI).
     */
    KernelParameters initial_kernel_parameters;

    /**
     * @brief Snapshot of `system_values` taken alongside initial_kernel_parameters,
     * so "Reset to Initial" restores every declared system parameter (not only a
     * fixed GP subset). Derived values are re-evaluated after the restore.
     */
    std::unordered_map<std::string, ParamValue> initial_system_values_;

    /**
     * @brief Startup envelope runstrings, captured at end of the argv ctor so
     * "Reset to Initial" can rebuild pulse/pump/potential/... exactly as
     * launched. Keyed by the envelope CLI key ("pulse", "pump", ...).
     */
    std::map<std::string, std::string> initial_envelopes_;

    std::vector<std::string> output_keys; ///< Requested output keys.
    bool output_disabled = false;         ///< `--output never`: write no files at all.

    /**
     * @brief Generic per-system parameter store: the single store for every
     *        declared system parameter.
     *
     * The active system document declares the system's parameters (name, type,
     * default, range, or a `FORMULA(...)`). Their values live here, keyed by
     * declaration name: base values from the declared default, the
     * `--system <name> <param> <value>` pairs and the registry setters; derived
     * values (real or complex) from evaluateDerivedFormulas(). The
     * ParameterRegistry's system descriptors get/set route through this store,
     * and KernelRuntime::scalarValue() resolves kernel scalars from it.
     */
    std::unordered_map<std::string, ParamValue> system_values;

    /**
     * @brief True once the argv constructor has evaluated the derived formulas
     *        for the first time.
     *
     * Before that the grid built-ins are not resolved, so setSystemValue() only
     * stores the value; afterwards every set re-evaluates the derived formulas.
     */
    bool derived_formulas_ready_ = false;

    /**
     * @brief Selected system: the name (built-in) or path (external) passed to
     *        `--system`, and the token exactly as given (for diagnostics/round-trip).
     */
    std::string system_name;
    std::string system_source;

    /**
     * @brief Evaluated guard map (`name -> 0|1`).
     *
     * Every `-- Guards --` expression is evaluated ONCE at startup (after the
     * system values and derived formulas resolve) by evaluateSystemGuards().
     * The map drives matrix allocation (`only_when`), the baked kernel
     * `#define`s, and the summation hook / `regen` gating. No per-step
     * evaluation or string lookup: the `use_*` booleans are cached from the map,
     * and the hot path reads those.
     */
    std::map<std::string, int> guard_defines;

    /**
     * @brief Envelope slots: every `& envelope` matrix owns its Envelope here; the
     * values are populated from the `--envelope <slot>` grammar.
     */
    System::EnvelopeRegistry envelope_registry;

    /** @brief The run's unit table (built by buildUnitSystem() from the active system). */
    Units::UnitSystem units_;
    bool             units_ready_ = false; ///< True once buildUnitSystem() ran.

    FileHandler filehandler; ///< Output-file handler.

    /** @brief Default constructor; initializes all variables to their default values. */
    SystemParameters();
    /** @brief Command-line argument constructor; initializes passed variables from argv. */
    SystemParameters( int argc, char** argv );

    /**
     * @brief Non-copyable: owns a reference member (p) plus non-copyable members
     * (Envelope, FileHandler).
     */
    SystemParameters( const SystemParameters& ) = delete;
    SystemParameters& operator=( const SystemParameters& ) = delete;
    /** @brief Destructor. */
    ~SystemParameters() = default;

    /**
     * @brief True when the scalar series (`scalar.txt`) is selected.
     *
     * `scalar`, `max` and `all` are the pseudo-selection tokens that imply the
     * series; `not` is honoured, so `all not scalar` and `not all` are false.
     */
    bool scalarOutputSelected() const;

    /** @brief True when `--output never` was given: write no files at all. */
    bool outputDisabled() const { return output_disabled; }

    /** @brief True when the start-up dump runs (not `--output initial never` / `--output never`). */
    bool initialOutputEnabled() const {
        return !output_disabled && ( !output_plan.initial.configured || output_plan.initial.enabled );
    }
    /** @brief True when the end-of-run dump runs (not `--output final never` / `--output never`). */
    bool finalOutputEnabled() const {
        return !output_disabled && ( !output_plan.final_rule.configured || output_plan.final_rule.enabled );
    }
    /** @brief True when the periodic full-matrix series runs. */
    bool intervalOutputEnabled() const {
        return !output_disabled && output_plan.interval.configured && output_plan.interval.enabled;
    }
    /** @brief True when history frames are written (`--output matrices` and not `never`). */
    bool historyOutputEnabled() const { return !output_disabled && do_output_history_matrix; }

    /**
     * @brief True when the FFT filter is scheduled (`--fft` given).
     *
     * Replaces the old `fft_every < t_max` sentinel. Drives FFT scratch/mask
     * output and the `use_fft` working-buffer allocation.
     */
    bool fftScheduled() const { return fft_cadence.enabled; }

    /** @brief True when the periodic output cycle runs (`--output every`, on by default). */
    bool outputCadenceEnabled() const { return output_schedule.global.enabled; }

    /**
     * @brief Give measurement channel @p ch a simulation-time cadence when the
     *        schedule is still at its untouched wall-clock default.
     *
     * A fast or steady run can finish (or sit) before the wall-clock default
     * ticks, so a GUI-defined analysis track would never sample. A no-op once
     * the user set a global cadence or the channel has an explicit override.
     */
    void ensureAnalysisChannel( OutputChannel ch );
    /** @brief Effective cadence of an output/measurement channel. */
    const Cadence& outputCadence( OutputChannel c ) const { return output_schedule.effective( c ); }

    // --- Structured output phases (include/system/output_plan.hpp) ----------

    /** @brief Selection used by the start-up dump: the `initial` rule, else the legacy list. */
    const std::vector<std::string>& initialOutputKeys() const {
        return output_plan.initial.hasKeys() ? output_plan.initial.keys : output_keys;
    }
    /** @brief Selection used by the end-of-run dump: the `final` rule, else the legacy list. */
    const std::vector<std::string>& finalOutputKeys() const {
        return output_plan.final_rule.hasKeys() ? output_plan.final_rule.keys : output_keys;
    }
    /** @brief Selection used by the periodic `interval` series. */
    const std::vector<std::string>& intervalOutputKeys() const {
        return output_plan.interval.hasKeys() ? output_plan.interval.keys : output_keys;
    }
    /** @brief Selection used by the history frames. */
    const std::vector<std::string>& historyOutputKeys() const {
        return output_plan.matrices.hasKeys() ? output_plan.matrices.keys : output_keys;
    }

    /**
     * @brief True when any declared `& regen` noise field is active.
     *
     * A field whose `& init random <flavour> scale <param>` layer names a scale
     * parameter is active while that parameter's live value is non-zero (its
     * allocation guard was decided at startup). A field without a scale
     * parameter is active while its `only_when` guard is (or when it has none).
     */
    bool evaluateStochastic() const;

    /**
     * @brief Amplitude scale of the `& regen` matrix `matrix`: the value of the
     *        parameter its `& init random ... scale <param>` layer names, or 1.0
     *        when it names none.
     */
    Type::real regenScale( const std::string& matrix ) const;

    /**
     * @brief What resetSimulationState() / "Reset to Initial" should restore.
     * Any combination of the three.
     */
    enum ResetFlag : int {
        ResetNone      = 0,      ///< Restore nothing.
        ResetMatrices  = 1 << 0, ///< Wavefunction/reservoir (+ buffers) to initial.
        ResetParams    = 1 << 1, ///< Kernel parameters to startup snapshot.
        ResetEnvelopes = 1 << 2, ///< Envelopes to startup runstrings.
        ResetAll       = ResetMatrices | ResetParams | ResetEnvelopes, ///< Restore everything.
    };

    /**
     * @brief Restore kernel parameters / envelopes to the startup snapshot and re-queue
     * all timeline events for replay (backend logic; called by the GUI's
     * "Reset to Initial"). Only restores the parts selected in `flags`.
     */
    void resetSimulationState( int flags = ResetAll );

    /**
     * @brief Rebuild the named envelope (e.g. "pulse") from a runstring. Used by
     * snapshot restore and reset. No-op if `runstring` is empty (clears it).
     */
    void rebuildEnvelope( const std::string& key, const std::string& runstring );

    /** @brief Initialize the system from argv. */
    void init( int argc, char** argv );
    /** @brief Derive the grid spacing and the (sub)grid layout from --N / --L / --solver. */
    void calculateAuto();
    /**
     * @brief Resolve the default timestep (`magic_timestep`), apply it to dt when
     *        `--tstep` was not given, and record `base_dt`. Runs after
     *        evaluateDerivedFormulas(), since the system may declare `dt_default`.
     */
    void resolveTimestep();
    /** @brief Validate the parsed inputs. */
    void validateInputs();
    /** @brief Build the pseudo-adaptive dt schedule from the temporal envelopes. */
    void buildDtScheduleFromEnvelopes();
    /** @brief Serialize the run back to a CLI runstring. */
    std::string toRunstring() const;

    /**
     * @brief System parameter plumbing.
     *
     * resolveActiveSystem() selects the document named by `--system` (default
     * gpscalar) and fills the store with the declared defaults.
     * applySystemParameterValues() applies the inline `<param> <value>` pairs.
     * evaluateDerivedFormulas() evaluates every `FORMULA(...)` in declaration
     * order into the store; it first runs after calculateAuto() (formulas may
     * use the grid built-ins), then again after every setSystemValue().
     */
    void resolveActiveSystem( int argc, char** argv );
    void applySystemParameterValues( int argc, char** argv );
    void initializeSystemValues();
    void evaluateDerivedFormulas();

    /**
     * @brief Value of a derived-formula / guard identifier: a built-in scalar
     *        (builtin_scalars.hpp) first, then a declared system value. Throws
     *        std::runtime_error for an unknown identifier.
     */
    ParamValue resolveIdentifier( const std::string& name ) const;
    /**
     * @brief Evaluate the active document's `-- Guards --` into `guard_defines` and
     * cache the `use_*` booleans from the corresponding guard names. Called once
     * from the argv constructor, after evaluateDerivedFormulas() so a guard may
     * reference a derived parameter.
     */
    void evaluateSystemGuards();

    /**
     * @brief Re-evaluate `-- Guards --` against the current parameter/envelope
     *        state and report whether the map changed.
     *
     * The guard map is the gate every live feature toggle goes through
     * (`only_when` allocation, baked `#if PHOENIX_USE_*`, summation-hook inputs,
     * `regen`), so a live edit that may flip a guard must refresh it before the
     * next plan re-record. Cheap (a handful of comparisons over the declared
     * guards); called only on live mutations, never per step.
     *
     * @return true when any guard value changed.
     */
    bool refreshGuards();

    /**
     * @brief Declared envelope slots.
     *
     * buildEnvelopeRegistry() builds the EnvelopeRegistry from the active
     * document: one slot per `& envelope` matrix, each owning an empty Envelope
     * that parseEnvelopeSlots() fills from the `--envelope <slot>` grammar.
     * Called early in init(), before parseEnvelopeSlots() and the `use_*` flags;
     * evaluateSystemGuards() runs after.
     */
    void buildEnvelopeRegistry( int argc, char** argv );
    /**
     * @brief Parse every `--envelope <slot> <envelope arguments...>` block and store it
     * in the matching declared slot. Must run after buildEnvelopeRegistry()
     * (the registry owns the slots) and before the `use_*` feature flags are
     * derived from the declared slots. Throws on an unknown slot name.
     */
    void parseEnvelopeSlots( int argc, char** argv );
    /** @brief Mutable envelope slot by name (nullptr when unknown). */
    Envelope* envelopeSlot( const std::string& name );
    /** @brief Const envelope slot by name (nullptr when unknown). */
    const Envelope* envelopeSlot( const std::string& name ) const;

    /** @brief Guard result (0/1); 0 when the guard is not declared. */
    int guardValue( const std::string& name ) const {
        const auto it = guard_defines.find( name );
        return it == guard_defines.end() ? 0 : it->second;
    }
    /**
     * @brief Generic store access, used by the registry's system descriptors (GUI,
     * timeline replay) and by kernel-scalar resolution.
     *
     * Once the system is resolved (derived_formulas_ready_), setSystemValue()
     * re-evaluates the derived formulas, so a live edit of a base parameter
     * reaches every value derived from it through the same dirty / re-sync
     * (or -bake recompile) path as the edited value itself.
     */
    ParamValue systemValue( const std::string& name ) const;
    void setSystemValue( const std::string& name, const ParamValue& v );
    bool hasSystemValue( const std::string& name ) const;

    /** @brief `--system <name> <param> <value> ...` line for toRunstring(). */
    std::string toSystemRunstring() const;

    /**
     * @brief Build the run's unit table from the active system's `-- Units --`
     *        section (plus the hardcoded SI table). Safe to call more than once.
     */
    void buildUnitSystem();

    /** @brief The run's unit table (valid once buildUnitSystem() has run). */
    const Units::UnitSystem& units() const { return units_; }

    /** @brief True once buildUnitSystem() has populated the table. */
    bool unitsReady() const { return units_ready_; }

    /**
     * @brief Parse a CLI quantity of dimension @p dim using the active system's
     *        base unit for that dimension, logging any conversion.
     *
     * A bare number is read as already being in the base unit; a suffixed number
     * (e.g. `1mm`, `1ns`) is scaled. Throws std::runtime_error on an unknown or
     * mismatched unit, so trailing garbage is never silently dropped.
     */
    Type::real parseQuantityArg( const std::string& text, Units::Dim dim, const std::string& label );

    /**
     * @brief Parse a CLI quantity against a declared unit expression (e.g. a
     *        system parameter's `& unit eV*mum^2`), logging any conversion.
     */
    Type::real parseQuantityIn( const std::string& text, const std::string& expectedUnit,
                                const std::string& label );

    /** @brief Parse a `ParamValue` for a declared system parameter, honouring its `& unit`. */
    ParamValue parseSystemParameterValue( const System::ParameterDecl& decl, const std::string& text );

    /** @brief Print the parameter help (filtered by HelpOptions::filters). */
    void printHelp( const HelpOptions& options );
    /** @brief Print the timing summary. */
    void printSummary( std::map<std::string, std::vector<double>> timeit_times, std::map<std::string, double> timeit_times_total );
    /** @brief Print the backend capabilities. */
    void printCapabilities();
    /**
     * @brief Print the final command-line summary.
     *
     * @p complete_duration is the steady-state wall elapsed time (excludes the
     * first-step preparation); @p complete_iterations the iterations in that
     * window; @p t_start the simulation time at the steady-state origin.
     */
    void printCMD( double complete_duration, double complete_iterations, double t_start );
    /** @brief Finalize the command-line output. */
    void finishCMD();
};

/**
 * @brief Developer hook behind --test-runstring-roundtrip.
 *
 * toRunstring() is the only way a run is rebuilt (SystemParameters is
 * non-copyable and init() is a partial reset), so it has to be a FIXED POINT:
 * serializing, re-parsing and serializing again must produce the identical
 * string. This runs exactly that and reports the differing lines if it does not.
 * It does NOT catch a value that is never emitted at all — only an emission that
 * fails to parse back to the value it came from.
 *
 * Runs no simulation and needs no device. Returns a process exit code
 * (0 = round trip is a fixed point).
 */
int runstringRoundtripTest( const SystemParameters& system );

/**
 * Parse the `--cli` keyword block (and the `-headless` shorthand) from argv into
 * `cli`. Called once from the SystemParameters(argc, argv) constructor before the
 * --help branch and before init(), so print::configure() can apply the requested
 * colour/progress policy to the banner and --help too.
 */
void parseCliPolicy( int argc, char** argv, CliConfig& cli );

} // namespace PHOENIX
