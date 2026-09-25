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
#include "system/cadence.hpp"
#include "system/output_schedule.hpp"
#include "system/param_value.hpp"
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
    /** @brief Kernel-visible parameters. These are also passed to the kernels. */
    struct KernelParameters {
        /**
         * @brief User-provided default constructor.
         *
         * MUST not be `= default` or omitted (see the Envelope() comment in
         * envelope.hpp). Prevents MSVC Release from treating KernelParameters as
         * an aggregate POD and bulk-initialising SystemParameters via memset,
         * which would corrupt the std::vector members of the neighbouring
         * Envelope objects.
         */
        KernelParameters() {}

        Type::uint32 N_c, N_r, N2; ///< Grid dimensions and their product.
        Type::uint32 halo_size;    ///< Halo-ring width for subgrid exchange.
        Type::uint32 subgrid_N_c, subgrid_N_r, subgrid_N2, subgrid_N2_with_halo, subgrid_row_offset; ///< Subgrid tile geometry.
        Type::uint32 subgrids_columns, subgrids_rows; ///< Independent per axis: any c x r layout that divides N_c x N_r is allowed.
        Type::real t, dt; ///< Current simulation time and timestep.

        Type::real m_e, h_bar, e_e, h_bar_s, m_eff, m_eff_scaled; ///< SI rescaling units.

        Type::real L_x, L_y, dx, dy, dV, stochastic_amplitude, one_over_dx2, one_over_dy2, m2_over_dx2_p_dy2; ///< System geometry and derived spacing terms.
        Type::real gamma_c, gamma_r, g_c, g_r, R, g_pm, delta_LT; ///< GP physics constants.

        Type::real one_over_h_bar_s; ///< 1 / h_bar_s.
        Type::complex minus_i_over_h_bar_s, i_h_bar_s; ///< Pre-scaled imaginary constants.
        Type::complex i = { 0.0, 1.0 };             ///< The imaginary unit.
        Type::complex half_i = { 0.0, 0.5 };        ///< i/2.
        Type::complex minus_half_i = { 0.0, -0.5 }; ///< -i/2.
        Type::complex minus_i = { 0.0, -1.0 };      ///< -i.

        bool periodic_boundary_x, periodic_boundary_y; ///< Per-axis boundary condition (true = periodic).

    } kernel_parameters;
    /** @brief Truncated alias for the kernel parameters so we can use p. instead of kernel_parameters. */
    KernelParameters& p = kernel_parameters;

    Type::uint32 iteration;  ///< Current iteration index.
    bool disableRender;      ///< True when live rendering is disabled.

    Type::real t_max, dt_max, dt_min, tolerance, random_system_amplitude, magic_timestep; ///< RK solver limits and derived timestep constants.

    /**
     * @brief FFT-filter cadence (`--fft [every <X> [it|ps|s]]`).
     *
     * Controls how often `applyFFTFilter` runs (and, consequently, whether the
     * FFT scratch/mask is considered scheduled output). OFF by default: the old
     * `--fftEvery 1` default is gone, so a configured `fft filter_by` mask is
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
     * sequential, so every legacy runstring/project is unaffected.
     */
    ExecutionMode execution_mode = ExecutionMode::Sequential;
    bool use_adaptive_timestep;   ///< True when adaptive timestepping is requested (the `adaptive` keyword).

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

    Type::uint32 history_matrix_start_x = 0, history_matrix_start_y = 0, history_matrix_end_x = 0, history_matrix_end_y = 0, history_matrix_output_increment = 1; ///< History-matrix region and subsampling.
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

    bool do_overwrite_dt; ///< True when the timestep may be overwritten.

    /**
     * @brief Pseudo-adaptive dt schedule: sorted (trigger_time, new_dt) pairs.
     * At each trigger_time, p.dt is changed to new_dt.
     */
    std::vector<std::pair<Type::real, Type::real>> dt_schedule;
    Type::real base_dt = 0.0; ///< dt after calculateAuto(); used as restore target by envelope ads.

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

    /** @brief Flags for the different system branches. These are set after the input is read. */
    bool use_reservoir, use_pulses, use_pumps, use_potentials, use_stochastic, use_twin_mode, use_fft_mask;
    bool use_dense = false; ///< When true, all matrices are allocated regardless of envelope presence.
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
     * @brief M6.2/M6.5 analysis: `-- Observables --` (copied from the active
     *        document), `--trackRadial` and `--trackMode` specs.
     *
     * Filled by init(): observables from the system document, radials/modes from
     * the CLI. Consumed by the AnalysisEngine through the session.
     */
    std::vector<PHOENIX::Analysis::ObservableSpec>  analysis_observables;
    std::vector<PHOENIX::Analysis::RadialTrackSpec> analysis_radial_tracks;
    std::vector<PHOENIX::Analysis::ModeTrackSpec>   analysis_mode_tracks;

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
    ChangeTimeline timeline;           ///< Replay engine: events loaded from file.

    /**
     * @brief Snapshot of the kernel parameters as resolved at startup (after init,
     * calculateAuto, buildDtScheduleFromEnvelopes, validateInputs). Restored by
     * resetSimulationState() ("Reset to Initial" in the GUI).
     */
    KernelParameters initial_kernel_parameters;

    /**
     * @brief Startup envelope runstrings, captured at end of the argv ctor so
     * "Reset to Initial" can rebuild pulse/pump/potential/... exactly as
     * launched. Keyed by the envelope CLI key ("pulse", "pump", ...).
     */
    std::map<std::string, std::string> initial_envelopes_;

    std::vector<std::string> output_keys; ///< Requested output keys.

    /**
     * @brief Generic per-system parameter store.
     *
     * The active system document declares the system's parameters (name, type,
     * default, range). Their values live here, keyed by declaration name; the
     * ParameterRegistry's system descriptors get/set route through this store,
     * and `resolveSystemParameters()` copies the kernel-visible ones into the
     * typed `kernel_parameters` fields the JIT reads (no per-step lookup).
     */
    std::unordered_map<std::string, ParamValue> system_values;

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
     * @brief True when any of `args` is a requested output key.
     * @tparam Args  key types comparable against std::string.
     */
    template <typename... Args>
    bool doOutput( const Args&... args ) {
        return ( ( std::find( output_keys.begin(), output_keys.end(), args ) != output_keys.end() ) || ... );
    }

    /**
     * @brief True when the FFT filter is scheduled (`--fft` given).
     *
     * Replaces the old `fft_every < t_max` sentinel. Drives FFT scratch/mask
     * output and the `use_fft` working-buffer allocation.
     */
    bool fftScheduled() const { return fft_cadence.enabled; }

    /** @brief True when the periodic output cycle runs (`--output every`, on by default). */
    bool outputCadenceEnabled() const { return output_schedule.global.enabled; }
    /** @brief Effective cadence of an output/measurement channel. */
    const Cadence& outputCadence( OutputChannel c ) const { return output_schedule.effective( c ); }

    /** @brief True when the stochastic term is enabled. */
    bool evaluateStochastic();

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
    /** @brief Derive the auto-computed solver quantities. */
    void calculateAuto();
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
     * resolveSystemParameters() copies the store into the typed kernel fields;
     * evaluateDerivedFormulas() runs after calculateAuto() so formulas can use
     * the solver-computed base quantities.
     */
    void resolveActiveSystem( int argc, char** argv );
    void applySystemParameterValues( int argc, char** argv );
    void initializeSystemValues();
    void resolveSystemParameters();
    void evaluateDerivedFormulas();
    /**
     * @brief Evaluate the active document's `-- Guards --` into `guard_defines` and
     * cache the `use_*` booleans from the corresponding guard names. Called once
     * from the argv constructor, after evaluateDerivedFormulas() so a guard may
     * reference a derived parameter.
     */
    void evaluateSystemGuards();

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
     * @brief Re-read the typed kernel fields into the store, for paths that restore
     * kernel_parameters wholesale (Reset to Initial / snapshot restore).
     */
    void syncSystemValuesFromKernelFields();

    /**
     * @brief Generic store access, used by the registry's system descriptors (GUI,
     * timeline replay) and by kernel-scalar resolution.
     */
    ParamValue systemValue( const std::string& name ) const;
    void setSystemValue( const std::string& name, const ParamValue& v );
    bool hasSystemValue( const std::string& name ) const;

    /** @brief `--system <name> <param> <value> ...` line for toRunstring(). */
    std::string toSystemRunstring() const;

    /**
     * @brief Typed kernel field a declared system scalar maps onto (nullptr when the
     * scalar is not kernel-visible).
     */
    static Type::real KernelParameters::* kernelScalarMember( const std::string& name );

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

// Inline generic-store accessors.
//
// Inline so a host-only consumer (the registry test) can build the system
// descriptors without linking the whole SystemParameters translation unit; the
// store is plain data and the kernel bridge is a fixed member-pointer table.
inline Type::real SystemParameters::KernelParameters::* SystemParameters::kernelScalarMember( const std::string& name ) {
    using K = KernelParameters;
    static const std::unordered_map<std::string, Type::real K::*> kBridge = {
        { "gamma_c",              &K::gamma_c },
        { "gamma_r",              &K::gamma_r },
        { "g_c",                  &K::g_c },
        { "g_r",                  &K::g_r },
        { "R",                    &K::R },
        { "g_pm",                 &K::g_pm },
        { "delta_LT",             &K::delta_LT },
        { "m_eff",                &K::m_eff },
        { "h_bar_s",              &K::h_bar_s },
        { "stochastic_amplitude", &K::stochastic_amplitude },
    };
    const auto it = kBridge.find( name );
    return it == kBridge.end() ? nullptr : it->second;
}

inline ParamValue SystemParameters::systemValue( const std::string& name ) const {
    const auto it = system_values.find( name );
    if ( it != system_values.end() ) return it->second;
    return ParamValue{ Type::real( 0 ) };
}

inline bool SystemParameters::hasSystemValue( const std::string& name ) const {
    return system_values.find( name ) != system_values.end();
}

inline void SystemParameters::setSystemValue( const std::string& name, const ParamValue& v ) {
    system_values[name] = v;
    if ( Type::real KernelParameters::* member = kernelScalarMember( name ) ) {
        if ( const auto* r = std::get_if<Type::real>( &v ) )
            kernel_parameters.*member = *r;
    }
    if ( name == "stochastic_amplitude" )
        use_stochastic = p.stochastic_amplitude > 0.0;
}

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
