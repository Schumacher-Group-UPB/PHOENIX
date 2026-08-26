#pragma once

#include <fstream>
#include <iostream>
#include <map>
#include <vector>
#include <algorithm>
#include <memory>
#include <bit>
#include "core/types.hpp"
#include "dsl/kernel_format.hpp"
#include "system/filehandler.hpp"
#include "system/envelope.hpp"
#include "system/change_timeline.hpp"
#include "misc/timeit.hpp"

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
        Type::uint32 subgrids_columns, subgrids_rows; // For now, subgrids_columns = subgrids_rows at all times, even if N_c != N_r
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

        // TODO: REMOVE THESE TWO. do templated branching
        // Twin Mode
        // bool use_twin_mode;
        // Use Reservoir
        // bool use_reservoir;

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
    // "cuda" is the only backend compiled in today (Vulkan lands in a later phase).
    std::string backend = "cuda";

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
    Type::real output_history_end_time;       // Stop outputting history matrices after this time (0 = until simulation end)
    Type::real history_interval_ps;           // History interval in ps; 0 = fall back to output_history_matrix_every (steps)
    Type::real output_every;

    bool do_overwrite_dt;

    // Pseudo-adaptive dt schedule: sorted (trigger_time, new_dt) pairs.
    // At each trigger_time, p.dt is changed to new_dt.
    std::vector<std::pair<Type::real, Type::real>> dt_schedule;
    Type::real base_dt = 0.0; // dt after calculateAuto(); used as restore target by envelope ads

    // Imag Time Amp
    Type::real imag_time_amplitude;

    // Flags for the different system branches. These will be set after the input is read.
    bool use_reservoir, use_pulses, use_pumps, use_potentials, use_stochastic, use_twin_mode, use_fft_mask;
    bool use_dense = false; // When true, all matrices are allocated regardless of envelope presence
    bool started_without_args = false; // True when the program was launched with no CLI arguments

    // Test hook: exercise the backend-migration scaffold (drain -> re-record ->
    // restore round-trip) before the simulation starts.
    bool test_backend_migration = false;

    // RUNTIME benchmark configuration (backend). CLI-parsed at startup,
    // live-editable from the benchmark window; both drive the same per-step
    // active check.
    //
    // "Runtime" is the operative word: this samples kernels IN SITU, by
    // timestamping a live simulation's execution plan. That is what makes it
    // useful as a live readout, and also what makes it an approximation — the
    // instrumentation is not free, and it is not equally not-free across
    // backends (CUDA carries per-kernel event nodes inside the captured graph;
    // Vulkan writes timestamps into an already-serial command buffer). The
    // --harness two-pass report measures that overhead and prints it, so nobody
    // has to guess.
    //
    // For authoritative per-kernel numbers use the ISOLATED kernel benchmark,
    // `--benchmark kernels` (KernelsConfig below), which is a separate run mode
    // and carries no observer effect at all.
    struct BenchmarkConfig {
        bool        enabled = false;
        Type::real  from    = 0.0;  // ps; start of the record window
        Type::real  to      = 0.0;  // ps; end of the record window, 0 == t_end
        std::string filter;         // export-only kernel-name glob ("" = all kernels)
        std::string path;           // output dir override ("" = filehandler.outputPath)
        int         warmup  = 0;    // discard the first N samples per kernel from stats
        int         iter    = 0;    // stop recording after N steps (0 = unlimited)
        int         verbose = 0;    // print a text summary at simulation end
        size_t      max_space = 0;  // bytes cap for the in-memory benchmark cache (0 = 1 GB)
        // Device bandwidth in GB/s for the roofline. 0 = measure it with the
        // STREAM probe at startup, which is the honest default; set it to
        // compare against a vendor datasheet figure instead.
        double      peak_gbs = 0.0;
        // Read the plan's timestamps back every nth step. Each readback costs a
        // device sync; every other step is an untouched plan replay. A long run
        // still yields plenty of samples, so this trades sample count (which was
        // never scarce) for the overhead that made benchmarking unusable.
        int         every   = 10;

        // `--benchmark kernels ...`: the ISOLATED kernel benchmark.
        //
        // A run mode, not a sampling option. It builds the full system from an
        // ordinary runstring (pump, pulse, initial state — everything), then
        // instead of simulating, runs each kernel on its own and reports how
        // long it takes. No physics is produced and the results are discarded.
        //
        // It carries no observer effect because it times BATCHES rather than
        // individual launches (backend/kernel_timing.hpp): no events, no
        // timestamp queries, no per-launch synchronization on either backend.
        struct KernelsConfig {
            bool enabled = false;
            int  warmup  = 5;   // untimed batch replays before measuring
            int  batch   = 32;  // launches recorded into one plan
            int  reps    = 20;  // timed replays of that plan
            // Highest summation order to sweep. 0 = the iterator's k_max. A
            // larger value sweeps beyond what this run's iterator uses, which is
            // the point: the cost curve is what tells you what a higher-order
            // iterator would cost before you switch to one.
            int  maxorder = 0;
            // Also measure each kernel cache-COLD, by evicting L2 between
            // launches. On by default: the hot number alone reads as faster than
            // any real step can be, because a real step's neighbouring kernels
            // evict what this one just loaded.
            bool cold = true;
            // Size in MiB of the buffer swept to evict L2. 0 = derive it from
            // the device (2x the reported L2 on CUDA; a default on Vulkan, which
            // has no standard query for it).
            int  flushmb = 0;
        } kernels;

        // Effective cache cap: explicit value or the default 1 GB.
        size_t maxSpaceBytes() const {
            return max_space > 0 ? max_space : ( size_t )1024 * 1024 * 1024;
        }
    } benchmark;

    // --debug [kernels [<glob>]] [path <dir>] [stdout] [cuda]
    //
    // Developer inspection of the JIT pipeline. `kernels` dumps every DSL kernel
    // exactly as it is handed to the JIT compiler — the emitted Slang source,
    // with geometry, feature flags and baked scalars already substituted — so the
    // thing you read is the thing that gets compiled. `cuda` additionally dumps
    // slangc's CUDA translation of it. The optional glob filters by kernel family
    // or entry name ("sum*", "gp_scalar*").
    //
    // Dumping happens once per distinct kernel (at compile time, on cache miss),
    // not per launch, so it costs nothing after the first step.
    struct DebugConfig {
        bool        dump_kernels = false;  // --debug kernels
        bool        dump_cuda    = false;  // also write slangc's CUDA output
        bool        to_stdout    = false;  // also print the source to the console
        std::string filter;                // glob on family/entry name ("" = all)
        std::string path;                  // output dir override ("" = <--path>/debug/kernels/)

        bool any() const {
            return dump_kernels;
        }
    } debug;

    // --jit [nostall | stall | stallfor <ps>] [alwaysrecompile] [cache <dir> |
    //       nocache] [noprewarm] [workers <n>] [verbose]
    //
    // How the JIT schedules its compiles. Only `-bake` produces recompiles during
    // a run (a baked value edit changes the emitted source, so the kernel it was
    // baked into must be rebuilt); this decides what the solver does while that
    // rebuild is in flight.
    //
    // The default keeps the solver stepping on the PREVIOUS variant of the same
    // kernel until the new one is ready — never a stall, but a window of steps
    // computed with the old constants. `stall` trades that window for a pause;
    // `stallfor` allows a bounded window. Note the very first compile of a kernel
    // has no previous variant to fall back on and therefore always blocks.
    struct JitConfig {
        // No  = keep stepping on the old variant, swap in when ready (default)
        // Always = never run a superseded variant; block until the new one is ready
        // After  = run the old variant for at most `stall_for` ps, then block
        enum class Stall { No, Always, After };

        Stall       stall = Stall::No;
        Type::real  stall_for = 0.0;      // ps of SIMULATION time (Stall::After)
        bool        always_recompile = false; // ignore stored PTX on load (still stores)
        bool        no_cache = false;     // no disk cache at all (no load, no store)
        std::string cache_dir;            // "" = PHOENIX_CACHE_DIR, else ~/.cache/phoenix
        bool        prewarm = true;       // eager stage-1 compile at solver init
        int         workers = 1;          // compile worker threads
        bool        verbose = false;      // per-compile timings + stall reporting
    } jit;

    // --autotune [off | on] [blocks <b> <b> ...] [warmup <n>] [reps <n>]
    //
    // Launch-shape autotuning (D-41): OPT-IN — the default is OFF. Passing
    // --autotune (bare or with keywords) enables it: the first run for a given
    // {device, driver, precision, grid, feature flags} sweeps candidate block
    // sizes and subgrid layouts, times the dominant kernel families (full
    // per-step proxy, warm-up + steady-state median), and caches the winner in
    // the JIT disk cache (subplan 19). Later runs load the cached config and
    // skip the sweep — tuning must not slow startup beyond the cache check.
    //
    // Manual overrides always win: an explicit --blocksize or --sg/--subgrids
    // freezes that axis (the tuner never overrides a user-chosen value). The
    // tuner is skipped entirely when both axes are explicit, when --autotune
    // off is given, or when the JIT disk cache is disabled (--jit nocache).
    struct AutotuneConfig {
        bool enabled = false;
        // --autotune force: re-run the sweep even when a cached result matches,
        // and overwrite the cache entry with the fresh answer. For re-tuning
        // after a driver/hardware change, or when the machine was busy during
        // the run that produced the cached value. Deliberately separate from
        // `--jit nocache`: that disables the KERNEL cache, so using it to force
        // a re-tune would pay a full recompile for an unrelated reason.
        bool force = false;
        // Directory for the human-readable tuning report (autotune.txt). Empty =
        // the run's --path, so the report lands next to the data it describes;
        // a given value is used as-is. Same shape as DebugConfig::path and
        // HarnessConfig::path. The report is a record for the reader — the
        // machine-readable result still lives in the JIT disk cache.
        std::string path;
        std::vector<Type::uint32> block_sizes = { 128, 256, 512, 1024 };
        int warmup = 10; // launches discarded before timing (steady-state ramp)
        int reps = 30;   // timed launches per candidate; median of these wins
    } autotune;

    // True when the user passed --blocksize / --sg/--subgrids on the command
    // line (or via config/timeline setters). The autotuner treats an explicit
    // value as an override: that axis is not swept and never changed.
    bool block_size_explicit = false;
    bool subgrids_explicit = false;

    // Informal benchmark harness: runs a matrix of full runstrings (one per line
    // in `spec`) back-to-back, times each steady-state, and emits a comparison
    // report into `path` (default <--path>/benchmarks/). No acceptance gates.
    struct HarnessConfig {
        std::string spec;   // spec file: one full runstring per line, '#' comments
        int         warmup = 10;  // steps discarded before timing (steady-state ramp)
        int         reps   = 100; // recorded steps per config (median over these)
        // Results dir: empty = <--path>/benchmarks/; a given value is used as an
        // absolute path (not resolved relative to the data folder). Named `path`
        // to match --debug path and --autotune path; the keyword used to be `out`.
        std::string path;
        bool        detail = false;     // also write per-config benchmark_*.json/.csv/_series.csv
    } harness;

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

    // Envelope ReadIns
    PHOENIX::Envelope pulse, pump, mask, initial_state, initial_reservoir, fft_mask, potential;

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

    void printHelp( bool verbose, bool markdown );
    void printSummary( std::map<std::string, std::vector<double>> timeit_times, std::map<std::string, double> timeit_times_total );
    void printCapabilities();
    void printCMD( double complete_duration, double complete_iterations );
    void finishCMD();
};

} // namespace PHOENIX
