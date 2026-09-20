#pragma once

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
 * @brief Lightweight System Class containing all of the required system variables.
 * The System class reads the inputs from the commandline and saves them. The system class
 * also contains envelope wrappers for the different system variables and provides a few
 * helper functions called by the main loop cpu functions.
 */
class SystemParameters {
   public:
    // System Parameters. These are also passed to the Kernels
    struct KernelParameters {
        // User-provided default constructor (see the Envelope() comment in
        // envelope.hpp for why this MUST not be = default or omitted).
        // Prevents MSVC Release from treating KernelParameters as an aggregate
        // POD and bulk-initialising SystemParameters via memset, which would
        // corrupt the std::vector members of the neighbouring Envelope objects.
        KernelParameters() {}

        // Size Variables
        Type::uint32 N_c, N_r, N2;
        // Subgrid and Halo
        Type::uint32 halo_size;
        Type::uint32 subgrid_N_c, subgrid_N_r, subgrid_N2, subgrid_N2_with_halo, subgrid_row_offset;
        Type::uint32 subgrids_columns, subgrids_rows; // Independent per axis: any c x r layout that divides N_c x N_r is allowed.
        // Time variables
        Type::real t, dt;

        // SI Rescaling Units
        Type::real m_e, h_bar, e_e, h_bar_s, m_eff, m_eff_scaled;

        // System Variables
        Type::real L_x, L_y, dx, dy, dV, stochastic_amplitude, one_over_dx2, one_over_dy2, m2_over_dx2_p_dy2;
        Type::real gamma_c, gamma_r, g_c, g_r, R, g_pm, delta_LT;

        // Complex Scaled Values
        Type::real one_over_h_bar_s;
        Type::complex minus_i_over_h_bar_s, i_h_bar_s;
        Type::complex i = { 0.0, 1.0 };
        Type::complex half_i = { 0.0, 0.5 };
        Type::complex minus_half_i = { 0.0, -0.5 };
        Type::complex minus_i = { 0.0, -1.0 };

        // Boundary Conditions
        bool periodic_boundary_x, periodic_boundary_y;

        ////////////////////////////////
        // Custom Parameters go here! //
        ////////////////////////////////
        // TODO: maybe (at compile time) do a "include custom_parameters.hpp" here. bad practice, but it works

    } kernel_parameters;
    // Truncated alias for the Kernel parameters so we can use p. instead of kernel_parameters.
    KernelParameters& p = kernel_parameters;

    // Numerics
    Type::uint32 iteration;
    bool disableRender;

    // RK Solver Variables
    Type::real t_max, dt_max, dt_min, tolerance, fft_every, random_system_amplitude, magic_timestep;

    // Kernel Block Size
    Type::uint32 block_size, omp_max_threads;

    // CUDA device index (selected via --gpu N)
    int cuda_device = 0;

    // Compute backend selected at runtime via --backend. Must be one of
    // BackendRegistry::all(); validated by the ParameterRegistry setter.
    // The default is the registry's first compiled-in backend, applied in the
    // SystemParameters constructor — NOT this literal, so a Vulkan-only build
    // (PHOENIX_BACKEND_CUDA=OFF) without --backend still lands on "vulkan"
    // instead of a CUDA name the binary cannot use.
    std::string backend;

    // Device precision ceiling: the MAX element precision the run's DSL kernels
    // and device matrices may use (the host side is always fp64 and converts at
    // the matrix boundary). Each kernel binding resolves to the highest declared
    // type <= this ceiling; the declaration is the FLOOR — an "always fp64"
    // buffer keeps fp64 under any ceiling. fp16 demotes only real buffers that
    // declare it; complex has no fp16 in the catalog, so it stays complex32.
    // CLI --precision; requires a restart. Default fp32 (fastest); a single
    // binary runs any ceiling at runtime.
    DSL::PrecisionCeiling precision = DSL::PrecisionCeiling::FP32;

    // Initialize the system randomly
    bool randomly_initialize_system;

    // User Choice for iterator
    std::string iterator;
    bool use_adaptive_timestep;

    // Seed for random number generator
    Type::uint32 random_seed;

    // RNG engine for the stochastic noise (philox | curand). The CUDA backend
    // exposes both; philox is the cross-backend default, curand is the
    // native-CUDA legacy-stream engine.
    std::string rng_engine = "philox";

    // Bake kernel parameters as immediates at codegen (`-bake`): when true the
    // JIT kernels are compiled with the physics constants (all scalars except
    // t/dt/t_max, which stay runtime) baked into the source, so a parameter
    // change recompiles + re-records the graph. When false (default) they are
    // vector-loaded and edits need no recompile.
    bool bake_parameters = false;

    // Launch directive (`-start`): skip the GUI launcher/setup workspace and
    // construct the solver straight from the parsed command line. It describes
    // HOW the run was started, not WHAT is simulated, so toRunstring() never
    // emits it. Currently parsed but inert -- the setup workspace it will switch
    // off does not exist yet, so the GUI run mode always launches immediately.
    bool start_immediately = false;

    // Stochastic noise distribution: "gauss" (default) | "random" (uniform) |
    // "perlin" (spatially correlated Gaussian). Consumed by the RNG backend.
    std::string noise_type = "gauss";

    // Correlation length of the perlin noise in physical units (only used when
    // noise_type == "perlin").
    Type::real noise_correlation_length = 1.0;

    // History Output
    Type::uint32 history_matrix_start_x, history_matrix_start_y, history_matrix_end_x, history_matrix_end_y, history_matrix_output_increment;
    bool do_output_history_matrix;
    Type::uint32 output_history_matrix_every; // Scales outEvery for the history matrices with this value
    Type::real output_history_start_time;     // Only output history matrices after this time
    // These two are registry-owned (--historyEndTime / --historyInterval) and are
    // therefore initialised HERE rather than in init(): the registry pass
    // (applyParametersFromArgv) runs before init()'s history block, so a default
    // assigned in that block would clobber a value given on the command line.
    // Keep the registry the only writer for anything with a cli_arg key.
    Type::real output_history_end_time = 0.0; // Stop outputting history matrices after this time (0 = until simulation end)
    Type::real history_interval_ps = 0.0;     // History interval in ps; 0 = fall back to output_history_matrix_every (steps)
    Type::real output_every;

    bool do_overwrite_dt;

    // Pseudo-adaptive dt schedule: sorted (trigger_time, new_dt) pairs.
    // At each trigger_time, p.dt is changed to new_dt.
    std::vector<std::pair<Type::real, Type::real>> dt_schedule;
    Type::real base_dt = 0.0; // dt after calculateAuto(); used as restore target by envelope ads

    // Imag Time Amp
    Type::real imag_time_amplitude;
    // Whether imaginary-time propagation is active at all. The amplitude is only
    // applied when this is set, so the GUI can show a clear Imaginary Time
    // checkbox independent of the amplitude value (0 already means "off", but
    // editing the amplitude down to 0 must not silently disable the feature).
    bool use_imaginary_time = false;

    // Flags for the different system branches. These will be set after the input is read.
    bool use_reservoir, use_pulses, use_pumps, use_potentials, use_stochastic, use_twin_mode, use_fft_mask;
    bool use_dense = false; // When true, all matrices are allocated regardless of envelope presence
    // Legacy `-noReservoir` override, re-applied after guard evaluation so an
    // explicit user request still wins over the PHOENIX_USE_RESERVOIR guard.
    bool no_reservoir = false;
    bool started_without_args = false; // True when the program was launched with no CLI arguments

    // Test hook: exercise the backend-migration scaffold (drain -> re-record ->
    // restore round-trip) before the simulation starts.
    bool test_backend_migration = false;

    // Test hook: check that toRunstring() is a fixed point (see
    // runstringRoundtripTest below). Set by --test-runstring-roundtrip; never
    // emitted by toRunstring(), so the re-parsed system does not re-run the test.
    bool test_runstring_roundtrip = false;

    // The run-mode configuration structs now live at PHOENIX namespace scope in
    // include/system/config/ (BenchmarkConfig, DebugConfig, JitConfig,
    // AutotuneConfig, HarnessConfig), so a consumer can include just the one it
    // needs. These aliases keep the historical `SystemParameters::JitConfig`
    // spelling of every existing call site valid.
    using BenchmarkConfig = PHOENIX::BenchmarkConfig;
    using CliConfig       = PHOENIX::CliConfig;
    using DebugConfig     = PHOENIX::DebugConfig;
    using JitConfig       = PHOENIX::JitConfig;
    using AutotuneConfig  = PHOENIX::AutotuneConfig;
    using HarnessConfig   = PHOENIX::HarnessConfig;

    // RUNTIME benchmark configuration — see BenchmarkConfig in
    // system/config/benchmark_config.hpp.
    BenchmarkConfig benchmark;

    // --cli — see CliConfig in system/config/cli_config.hpp.
    CliConfig cli;

    // --debug — see DebugConfig in system/config/debug_config.hpp.
    DebugConfig debug;

    // --jit — see JitConfig in system/config/jit_config.hpp.
    JitConfig jit;

    // --autotune — see AutotuneConfig in system/config/autotune_config.hpp.
    AutotuneConfig autotune;

    // True when the user passed --blocksize / --sg/--subgrids on the command
    // line (or via config/timeline setters). The autotuner treats an explicit
    // value as an override: that axis is not swept and never changed.
    bool block_size_explicit = false;
    bool subgrids_explicit = false;

    // --harness — see HarnessConfig in system/config/harness_config.hpp.
    HarnessConfig harness;

    // Headless analysis tooling (--trackPoint / --trackCut / --matrixStats).
    // Populated by the CLI parser in system_initialization.cpp and consumed by
    // the SimulationSession's AnalysisEngine. Empty when no analysis was asked for.
    std::vector<PHOENIX::Analysis::PointTrackSpec>  analysis_point_tracks;
    std::vector<PHOENIX::Analysis::CutTrackSpec>    analysis_cut_tracks;
    std::vector<PHOENIX::Analysis::MatrixStatsSpec> analysis_matrix_stats;

    // True when any headless analysis tooling was requested on the command line.
    bool analysis_requested = false;

    // Active for the current simulation step: enabled AND inside the record
    // window AND within the step limit AND below the cache-size cap.
    // Evaluated per step by the kernels.
    bool benchmarkingActive() const {
        if ( !benchmark.enabled ) return false;
        if ( p.t < benchmark.from ) return false;
        if ( benchmark.to > 0.0 && p.t > benchmark.to ) return false;
        if ( benchmark.iter > 0 && (int)iteration >= benchmark.iter ) return false;
        if ( PHOENIX::TimeIt::memoryBytes() >= benchmark.maxSpaceBytes() ) return false;
        return true;
    }

    // Change Recording timeline (for --timeline playback / recording)
    std::string    timeline_filepath;  // Set via --timeline <file>
    ChangeTimeline timeline;           // Replay engine: events loaded from file

    // Snapshot of the kernel parameters as resolved at startup (after init,
    // calculateAuto, buildDtScheduleFromEnvelopes, validateInputs). Restored by
    // resetSimulationState() ("Reset to Initial" in the GUI).
    KernelParameters initial_kernel_parameters;

    // Startup envelope runstrings, captured at end of the argv ctor so
    // "Reset to Initial" can rebuild pulse/pump/potential/... exactly as
    // launched. Keyed by the envelope CLI key ("pulse", "pump", ...).
    std::map<std::string, std::string> initial_envelopes_;

    // Output of Variables
    std::vector<std::string> output_keys;

    // ---- C1 subplan 03: generic per-system parameter store ----
    //
    // The active system document declares the system's parameters (name, type,
    // default, range). Their values live here, keyed by declaration name; the
    // ParameterRegistry's system descriptors get/set route through this store,
    // and `resolveSystemParameters()` copies the kernel-visible ones into the
    // typed `kernel_parameters` fields the JIT reads (no per-step lookup).
    std::unordered_map<std::string, ParamValue> system_values;

    // Selected system: the name (built-in) or path (external) passed to
    // `--system`, and the token exactly as given (for diagnostics/round-trip).
    std::string system_name;
    std::string system_source;

    // ---- C1 subplan 05: evaluated guard map (`name -> 0|1`) ----
    //
    // Every `-- Guards --` expression is evaluated ONCE at startup (after the
    // system values and derived formulas resolve) by evaluateSystemGuards().
    // The map drives matrix allocation (`only_when`), the baked kernel
    // `#define`s, and (subplan 07) the summation hook / `regen` gating. No
    // per-step evaluation or string lookup: the legacy `use_*` booleans are
    // cached from the map, and the hot path reads those.
    std::map<std::string, int> guard_defines;

    // Envelope ReadIns
    PHOENIX::Envelope pulse, pump, mask, initial_state, initial_reservoir, fft_mask, potential;

    // C1 subplan 08: the declared envelope slots (from the active system
    // document), each resolved to its Envelope. The built-in slot names borrow
    // the fixed members above; an arbitrary declared slot owns its Envelope
    // here. Built at the end of init(); drives the temporal amplitudes, the
    // per-slot upload and the guard `empty`/`not empty` leaves.
    System::EnvelopeRegistry envelope_registry;

    FileHandler filehandler;

    // Default Constructor; Initializes all variables to their default values
    SystemParameters();
    // CMD Argument Constructor; Initializes passed variables according to the CMD arguments
    SystemParameters( int argc, char** argv );

    // Non-copyable: owns a reference member (p) plus non-copyable members
    // (Envelope, FileHandler). Deleting explicitly to make the intent clear.
    SystemParameters( const SystemParameters& ) = delete;
    SystemParameters& operator=( const SystemParameters& ) = delete;
    ~SystemParameters() = default;

    template <typename... Args>
    bool doOutput( const Args&... args ) {
        return ( ( std::find( output_keys.begin(), output_keys.end(), args ) != output_keys.end() ) || ... );
    }

    bool evaluateStochastic();

    // What resetSimulationState() / "Reset to Initial" should restore.
    // Any combination of the three.
    enum ResetFlag : int {
        ResetNone      = 0,
        ResetMatrices  = 1 << 0, // wavefunction/reservoir (+ buffers) to initial
        ResetParams    = 1 << 1, // kernel parameters to startup snapshot
        ResetEnvelopes = 1 << 2, // envelopes to startup runstrings
        ResetAll       = ResetMatrices | ResetParams | ResetEnvelopes,
    };

    // Restore kernel parameters / envelopes to the startup snapshot and re-queue
    // all timeline events for replay (backend logic; called by the GUI's
    // "Reset to Initial"). Only restores the parts selected in `flags`.
    void resetSimulationState( int flags = ResetAll );

    // Rebuild the named envelope (e.g. "pulse") from a runstring. Used by
    // snapshot restore and reset. No-op if `runstring` is empty (clears it).
    void rebuildEnvelope( const std::string& key, const std::string& runstring );

    void init( int argc, char** argv );
    void calculateAuto();
    void validateInputs();
    void buildDtScheduleFromEnvelopes();
    std::string toRunstring() const;

    // ---- C1 subplan 03: system parameter plumbing ----
    //
    // resolveActiveSystem() selects the document named by `--system` (default
    // gpscalar) and fills the store with the declared defaults.
    // applySystemParameterValues() applies the inline `<param> <value>` pairs.
    // resolveSystemParameters() copies the store into the typed kernel fields;
    // evaluateDerivedFormulas() runs after calculateAuto() so formulas can use
    // the solver-computed base quantities.
    void resolveActiveSystem( int argc, char** argv );
    void applySystemParameterValues( int argc, char** argv );
    void initializeSystemValues();
    void resolveSystemParameters();
    void evaluateDerivedFormulas();
    // Evaluate the active document's `-- Guards --` into `guard_defines` and
    // cache the legacy `use_*` booleans from the corresponding guard names
    // (C1 subplan 05). Called once from the argv constructor, after
    // evaluateDerivedFormulas() so a guard may reference a derived parameter.
    void evaluateSystemGuards();

    // ---- C1 subplan 08: declared envelope slots ----
    //
    // buildEnvelopeRegistry() resolves every `-- Envelopes --` slot to its
    // Envelope: the built-in slot names borrow the fixed members, anything else
    // gets an empty Envelope owned by the registry. Called early in init(),
    // before parseEnvelopeSlots() and the `use_*` flags; evaluateSystemGuards()
    // runs after.
    void buildEnvelopeRegistry( int argc, char** argv );
    // Parse every `--envelope <slot> <envelope arguments...>` block (C1 subplan
    // 13 / D-C1-11) and store it in the matching declared slot. Must run after
    // buildEnvelopeRegistry() (arbitrary slots are owned there) and before the
    // `use_*` feature flags are derived from the fixed members. Throws on an
    // unknown slot name.
    void parseEnvelopeSlots( int argc, char** argv );
    Envelope* envelopeSlot( const std::string& name );
    const Envelope* envelopeSlot( const std::string& name ) const;
    // The fixed member a built-in slot name maps onto (nullptr when not one).
    Envelope* builtinEnvelopeSlot( const std::string& name );

    // Guard result (0/1); 0 when the guard is not declared.
    int guardValue( const std::string& name ) const {
        const auto it = guard_defines.find( name );
        return it == guard_defines.end() ? 0 : it->second;
    }
    // Re-read the typed kernel fields into the store, for paths that restore
    // kernel_parameters wholesale (Reset to Initial / snapshot restore).
    void syncSystemValuesFromKernelFields();

    // Generic store access, used by the registry's system descriptors (GUI,
    // timeline replay) and by kernel-scalar resolution.
    ParamValue systemValue( const std::string& name ) const;
    void setSystemValue( const std::string& name, const ParamValue& v );
    bool hasSystemValue( const std::string& name ) const;

    // `--system <name> <param> <value> ...` line for toRunstring().
    std::string toSystemRunstring() const;

    // Typed kernel field a declared system scalar maps onto (nullptr when the
    // scalar is not kernel-visible). The GP bridge until C1 subplan 10 makes
    // the component/scalar storage generic.
    static Type::real KernelParameters::* kernelScalarMember( const std::string& name );

    void printHelp( bool verbose, bool markdown );
    void printSummary( std::map<std::string, std::vector<double>> timeit_times, std::map<std::string, double> timeit_times_total );
    void printCapabilities();
    void printCMD( double complete_duration, double complete_iterations );
    void finishCMD();
};

// ---- C1 subplan 03: inline generic-store accessors ------------------------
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
