#pragma once

/**
 * @file kernel_runtime.hpp
 * @brief The solver's JIT kernel runtime (with source/backend/kernel_runtime.cpp).
 *
 * Backend-NEUTRAL: everything here is expressed in DSL sources, LaunchShape /
 * StreamHandle and the two small backend seams at the bottom of this header
 * (KernelProgram + the three virtuals on KernelRuntime). The CUDA realization
 * is include/backend/cuda/kernel_runtime_cuda.hpp; a second backend supplies
 * its own KernelProgram and compileProgram() and reuses the rest verbatim.
 *
 * Owns the DSL kernel lifecycle for the RK physics + summation + SSFM kernels:
 *   - emit + compile on cache miss (the backend's compileProgram; on CUDA:
 *     JitCompiler, slangc -> CUDA C++ -> NVRTC), backed by the disk cache
 *     (JitCache: PTX under ~/.cache/phoenix/, keyed by emitted-source hash +
 *     toolchain identity)
 *   - per-kernel scalar buffers: the unbaked scalars each kernel declares are
 *     materialized into per-kernel device vectors (vector-loads) in the kernel's
 *     own declaration order. Values come from a single name -> value provider
 *     over the built-in scalars, the declared system values and the envelope
 *     counts, so kernels stay
 *     independent of any shared param-vector layout.
 *   - per-(kernel, subgrid) KernelArgList storage: the void** arrays a recorded
 *     CUDA graph re-reads on replay must outlive the capture.
 *   - benchmark-aware launches (Bench sink).
 *
 * Capture discipline (a cudaMalloc/memcpy inside stream capture is illegal):
 * the dispatcher runs a PREPARE pass (compile + allocate + fill + arglist) with
 * `preparing_` set before cudaStreamBeginCapture, then the recorded content
 * only LAUNCHES (no allocation, no memcpy) because `capturing_` is set. In
 * non-graph (adaptive/benchmark/SSFM) mode both flags are false and the first
 * launch compiles + fills on the fly.
 *
 * Async compile + fallback + debounce: the compiled-kernel key is the codegen
 * identity PLUS a hash of the emitted source, so a baked-value edit (same
 * flags/geometry, new immediates) yields a new key while the old variant stays
 * installed as the fallback. On a memory+disk miss with a fallback available the
 * compile is queued on a worker thread and the last variant of the same
 * family+geometry keeps running ("solver never stalls"); the dispatcher calls
 * installReadyKernels() at each step boundary to install finished variants and
 * re-record once. First use (no fallback) compiles inline — the accepted
 * 0.1-2 s first-use budget, reduced to milliseconds by a disk-cache hit.
 *
 * That fallback behaviour is the DEFAULT, not the only one: --jit (parsed into
 * SystemParameters::JitConfig) chooses it. `stall` refuses to serve a superseded
 * variant at all — compileKernel() waits or compiles inline instead — and
 * `stallfor <ps>` lets the fallback run for a bounded amount of SIMULATION time
 * before installReadyKernels() blocks on it. The same flag sizes the worker pool
 * and configures the disk cache.
 */

#include <condition_variable>
#include <atomic>
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "backend/halo_types.hpp"
#include "core/types.hpp"
#include "backend/buffer.hpp"
#include "backend/launch_types.hpp"
#include "dsl/jit_cache.hpp"
#include "dsl/jit_toolchain.hpp"
#include "dsl/kernel_args.hpp"
#include "misc/kernel_cost.hpp"
#include "dsl/kernel_format.hpp"
#include "solver/iterator/step_plan.hpp"

namespace PHOENIX {

class Solver;
class Dispatcher;

/**
 * @brief One compiled, launchable kernel — the backend seam for the
 *        module/launch tail.
 *
 * On CUDA this wraps {CudaModule, CUfunction} and calls cuLaunchKernel; on
 * Vulkan a {VkPipeline, descriptor sets} and vkCmdDispatch.
 *
 * It takes the whole KernelArgList rather than its void** array, because the two
 * backends need different views of the same resolved bindings: CUDA passes the
 * positional block straight to cuLaunchKernel (`args.pointers()`), while a
 * descriptor-based backend must place each buffer in the slot the reflection
 * assigned to its NAME (`args.named()`). Handing over only the void** would force
 * Vulkan to reverse-engineer the block's layout.
 */
class KernelProgram {
   public:
    /**
     * @brief Virtual destructor; unloads the backend module/pipeline.
     */
    virtual ~KernelProgram() = default;

    /**
     * @brief Launch the compiled kernel.
     * @param shape   the launch geometry.
     * @param args    the resolved argument bindings (positional and named views).
     * @param stream  the submission context to launch onto.
     */
    virtual void launch( const LaunchShape& shape, DSL::KernelArgList& args, StreamHandle stream ) = 0;
};

/**
 * @brief Owns the compiled DSL kernels, their scalar buffers and argument lists.
 *
 * Backend-neutral; a concrete backend supplies KernelProgram, probeToolchain(),
 * target() and compileProgram(). See the file comment for the lifecycle and the
 * capture/async-compile discipline.
 */
class KernelRuntime {
   public:
    /**
     * @brief Kernel family; selects the emitted DSL source and skeleton.
     */
    enum class Family {
        Physics,        ///< gp_scalar (RK RHS, scalar + TE/TM, all features)
        SumToInput,     ///< intermediate K sums (out = in + dt * sum)
        AddToInput,     ///< final K sums (io += dt * sum)
        Error,          ///< adaptive error sums (rk_error += |dt * sum|^2)
        LinearFourier,  ///< SSFM linear half-step
        Nonlinear,      ///< SSFM nonlinear full-step
        Independent,    ///< SSFM pulse/stochastic/swap step
        FftMask,        ///< spectral-analysis mask: data/N * mask
        FftShift,       ///< 2-D quadrant swap of a real filter mask
        HaloSync,       ///< cross-subgrid halo copy via the halo map
        HaloToSubgrid,  ///< full grid -> halo-padded subgrids
        HaloToFull,     ///< halo-padded subgrids -> full grid
        ReduceBlocks,   ///< pass 1: per-block partials
        ReduceFinish,   ///< pass 2: single-block finish
        ReduceExtremaBlocks, ///< extrema pass 1: per-block {min, max} partials
        ReduceExtremaFinish, ///< extrema pass 2: single-block {min, max} fold
        ReduceStatsBlocks,  ///< stats pass 1: per-block {abs2 min/max, Re min/max, Im min/max, sum|z|}
        ReduceStatsFinish,  ///< stats pass 2: single-block stats fold
        RngGaussian,    ///< Philox Gaussian noise fill
        RngUniform,     ///< Philox uniform noise fill
        NoiseConvolve,  ///< separable Gaussian convolution pass
        NoiseScale,     ///< in-place per-channel rescale
        BandwidthProbe, ///< STREAM-style copy; measures achievable bandwidth
        FusedRK,        ///< whole fixed-step stage sequence in one tiled kernel
        Gather,         ///< full grid -> compact region/point/line gather
        EnvelopeFill,   ///< device-side envelope fill: matrix = phx_env_<slot>(...)
    };

    /**
     * @brief Element type of the buffer a utility family operates on: Complex (two
     * reals) or Real (one real). The concrete DSL source differs per element
     * type; the host knows it via sizeof.
     */
    enum class Elem { Complex, Real };

    /**
     * @brief Pre-reduction map for the reduce-family pass-1 kernels.
     *
     *   Sum   plain element sum (keeps the element's own family)
     *   Abs2  |x|^2 (norm / max-|psi|^2); real accumulator
     *   Abs   |x| (mean magnitude); real accumulator
     *   Re    real part; real accumulator
     *   Im    imaginary part (0 for a real element); real accumulator
     *
     * The map is part of the codegen identity (see cacheKey) and is baked into
     * the emitted pass-1 source, so one compiled variant serves exactly one map.
     */
    enum class ReduceMap { Sum, Abs2, Abs, Re, Im };

    /**
     * @brief Codegen identity of one kernel: family + baked parameters + flags.
     */
    struct Key {
        Family family = Family::Physics; ///< which kernel family to emit
        int stage = 0;              ///< 1..k_max for physics/summation
        int ch = 0;                 ///< baked current halo (0 for full-grid kernels)
        double w = 0.0;             ///< baked RK stage abscissa (physics)
        bool complex_dt = false;    ///< summation: -i*dt update
        bool reset = true;          ///< error only: overwrite (true) vs accumulate
        std::vector<double> weights;///< summation: Butcher coefficients
        /**
         * @brief Number of declared state components the kernel was emitted over. The
         * emitted source already carries every component's accessor, so this is
         * part of the codegen identity — two systems with different component
         * counts can never share a compiled variant.
         */
        int components = 0;
        /**
         * @brief The state component a summation kernel writes. Selects the system
         * summation-hook statements for `out(<hook_target>)` and is part of the
         * kernel identity (plus and minus variants differ).
         */
        std::string hook_target;
        Elem elem = Elem::Complex;  ///< halo / reduce element type
        ReduceMap map = ReduceMap::Sum; ///< reduce pass-1 map
        int axis = 0;               ///< noise_convolve: 0=horizontal, 1=vertical
        int n = 0;                  ///< linear domain (reduce count / RNG count /
                                    ///< convolve area) — part of the cache identity
        /**
         * @brief Strided reduce pass 1: the reduction domain is `n` interior elements
         * laid out as `rows x reduce_cols` with `reduce_stride` between rows
         * (0/0 = contiguous). Part of the codegen identity because the index
         * remap is baked.
         */
        int reduce_cols = 0;
        int reduce_stride = 0;
        /**
         * @brief Gather family: the global region (origin, strides) and the
         * compact output shape. `gather_full_w` is the source full-grid row
         * stride. Baked into the emitted body and part of the codegen identity.
         */
        int gather_x0 = 0, gather_y0 = 0, gather_sx = 1, gather_sy = 1;
        int gather_out_w = 0, gather_full_w = 0;
        HaloTransferGeometry grid;  ///< halo scatter/gather: the MATRIX's own layout
                                    ///< (may differ from the solver's, e.g. the 1x1
                                    ///< halo-0 fft display matrices)
        /**
         * @brief FusedRK: the fixed-step plan to inline, and the interior tile
         * size (cells per block). Both are part of the codegen identity — the
         * emitted source bakes every stage's abscissa/weights and the tile shape.
         */
        StepPlan fused_plan;
        int fused_tile_c = 0;
        int fused_tile_r = 0;

        /**
         * @brief EnvelopeFill: the slot to materialize. Part of the codegen
         * identity (the emitted helper and body are slot-specific).
         */
        std::string env_fill_slot;

        /**
         * @brief Deterministic codegen-selector key (family + stage + ch + w +
         * element/map/axis/n + weights + hook target + fused plan + component
         * count). The six legacy feature booleans are deliberately absent: the
         * feature identity lives in the evaluated guard define map, which
         * emitKernel() folds into the variant group. The full compiled kernel
         * identity additionally folds in geometry, block size, system and the
         * emitted-source hash (see kernel()).
         */
        std::string cacheKey() const;
    };

    /**
     * @brief Logical matrix name -> device buffer, per launch (built by the dispatcher
     * verbs from the current subgrid's MatrixContainer::Pointers + temporal
     * oscillation vectors + k-slot offsets).
     */
    using MatrixBindings = std::map<std::string, DSL::SlangBuffer>;

    /**
     * @brief Construct the runtime around its owning solver and dispatcher.
     * @param solver      the solver whose kernels this runtime serves.
     * @param dispatcher  the dispatcher the launches are submitted through.
     */
    KernelRuntime( Solver& solver, Dispatcher& dispatcher );

    /**
     * @brief Virtual destructor; stops the compile workers and unloads the kernels.
     */
    virtual ~KernelRuntime();

    /**
     * @brief Non-copyable: owns the compiled-kernel cache and the worker pool.
     */
    KernelRuntime( const KernelRuntime& ) = delete;
    /**
     * @brief Non-copyable: owns the compiled-kernel cache and the worker pool.
     */
    KernelRuntime& operator=( const KernelRuntime& ) = delete;

    /**
     * @brief Drop the cached arglists (per-subgrid pointer layouts change on geometry
     * changes). Compiled kernels are NOT dropped: the compiled kernel key
     * includes a hash of the emitted source, so a baked-value edit produces a
     * new key and the old variant stays installed as the async fallback until
     * its replacement compiles. Called from dispatcher teardown.
     */
    void invalidate();

    /**
     * @brief Install any finished async-compiled kernels and mark the plan dirty so
     * the dispatcher re-records with them at the next step boundary. Safe to
     * call outside a stream capture only (the dispatcher runs it at the top of
     * solverSequence, before the record/replay decision). No-op when the worker
     * has nothing ready.
     */
    void installReadyKernels();

    /**
     * @brief Prefetch brackets: with `prefetch_` set, launch() only EMITS and
     *        ENQUEUES the variant for a missing kernel and returns — it never
     *        compiles inline and never touches scalars/arglists.
     *
     * The dispatcher runs one such sweep over the step sequence before its real
     * prepare pass, then blocks in waitAllCompiles(). That turns the cold-start
     * compile from a serial chain (every first-use kernel compiled inline on the
     * solver thread) into a parallel batch across the --jit worker pool. The
     * subsequent prepare sweep finds every kernel installed and only builds
     * arglists. Must be used together with beginPrepare()/endPrepare() so the
     * non-launch work in the sequence is gated exactly as in the real pass.
     */
    void beginPrefetch();
    /**
     * @brief End the prefetch bracket.
     */
    void endPrefetch();

    /**
     * @brief Block until the compile queue is empty and no worker is mid-compile.
     *        Results stay staged in async_results_ until installReadyKernels().
     *        Call outside any stream capture. No-op when nothing is in flight.
     */
    void waitAllCompiles();

    /**
     * @brief Eagerly compile the standard GPE variant (stage 1, the solver's feature
     * flags) on the worker thread at load, so the first graph capture finds it
     * compiled or compiling. Called from Solver::initialize (the subgrid
     * geometry only exists after that point).
     */
    void prewarm();

    /**
     * @brief Synchronously compile (or load from the disk cache) the exact kernel
     * variant for `key` and install it, bypassing the async-compile fallback
     * machinery. The autotuner uses this to time the PRECISE variant of each
     * candidate launch shape — the async path could serve a different baked
     * variant as a stand-in, which would make the timing meaningless. Installs
     * like a normal compile (see install()).
     */
    void kernelSync( const Key& key );

    /**
     * @brief Every fused-RK tile that fits this backend's static shared-memory
     *        budget for `key`, largest first (D1 subplan 09).
     *
     * Emit-only (no compile): each candidate is emitted and rejected when the
     * `groupshared` budget is exceeded, so the returned list is exactly the tiles
     * `emitKernel` would accept. Shared by the fit probe and the autotuner's
     * measured sweep, so both agree on the candidate space.
     *
     * @param key  the fused codegen identity WITHOUT a tile (plan/geometry/flags
     *             set; tile fields ignored).
     * @return     fitting `{tile_c, tile_r}` interiors, largest first; empty when
     *             even the smallest tile does not fit.
     */
    std::vector<std::pair<int, int>> fusedTileCandidates( const Key& key );

    /**
     * @brief True when a specific fused-RK tile fits this backend's static
     *        shared-memory budget for `key`.
     *
     * Emit-only, no compile: the small validation step behind `--solver ... tile`.
     *
     * @param key     the fused codegen identity WITHOUT a tile.
     * @param tile_c  interior tile width to test.
     * @param tile_r  interior tile height to test.
     */
    bool fusedTileFits( const Key& key, int tile_c, int tile_r );

    /**
     * @brief Choose the fused-RK tile to use when the launch-shape tuner did not
     *        pick one (a FusedRK key whose `fused_tile_c`/`fused_tile_r` ignored).
     *
     * Runs at plan-record time (once per run; the caller caches the result).
     * Prefers the largest fitting tile that still yields at least as many blocks
     * as the device has streaming multiprocessors (so a small subgrid does not
     * leave the device idle); otherwise the largest fit. Returns `{0,0}` when even
     * the smallest tile does not fit — the caller must then fall back to the
     * sequential path.
     *
     * @param key  the fused codegen identity WITHOUT a tile (plan/geometry/flags
     *             set; tile fields ignored).
     * @return     the chosen interior tile size in cells, or `{0,0}` for no fit.
     */
    std::pair<int, int> chooseFusedTile( const Key& key );

    /**
     * @brief True when nothing is queued for compilation and no worker is
     *        currently inside a compile.
     *
     * Exists for the GUI's Developer window, which must gate
     *  edits to the two DebugConfig STRINGS (`filter`, `path`): a compile worker
     *  reads them from inside compileProgram() via debugSelects()/debugDumpDir()
     *  (see workerMain -> dumpKernelCuda), and ScopedSolverPause parks the solver
     *  thread but NOT the compile workers — so writing them while a compile is in
     *  flight is a genuine std::string tear.
     *
     *  Takes async_mutex_ for the duration of two container checks and never
     *  waits on a compile. `async_inflight_` is the authoritative test: it covers
     *  both the queued and the currently-compiling requests, whereas the queue
     *  alone goes empty the moment a worker picks a job up. */
    bool compileQueueIdle() const;

    /**
     * @brief The toolchain identity (device name / driver / arch flag), for the
     * autotuner's cache key. Same object the compile workers use.
     */
    const DSL::JitToolchain& toolchain() const {
        return toolchain_;
    }

    /**
     * @brief The shared disk cache (null when --jit nocache). The autotuner stores its
     * tuning result here (storeText/loadText) so a device/grid only tunes once.
     */
    DSL::JitCache* cache() {
        return cache_.get();
    }

    /**
     * @brief Prepare pass brackets: with `preparing_` set, launch() compiles, fills
     * scalar buffers and builds arglists WITHOUT launching. The dispatcher runs
     * one such pass before cudaStreamBeginCapture so no device allocation or
     * copy happens inside the capture.
     */
    void beginPrepare();
    /**
     * @brief End the prepare pass.
     */
    void endPrepare();

    /**
     * @brief Capture brackets: with `capturing_` set, launch() skips the scalar-buffer
     * fill (already done by the prepare pass) — a synchronous H2D copy is
     * illegal inside stream capture. Set around cudaStreamBeginCapture /
     * cudaStreamEndCapture.
     */
    void beginCapture();
    /**
     * @brief End the capture bracket.
     */
    void endCapture();

    /**
     * @brief One scalar parameter value as (re, im) doubles (int/real use re only).
     * Declared before launch() because its signature references it.
     */
    struct ScalarValue {
        double re = 0.0; ///< real part (the only part for int/real scalars)
        double im = 0.0; ///< imaginary part (complex scalars)
    };

    /**
     * @brief Compile (on first use) and launch one kernel. In prepare mode only the
     * compile/allocate/arglist work runs. `matrices` binds the kernel's declared
     * matrix names for the current subgrid.
     *
     * Two distinct cache identities are in play, and conflating them is a
     * correctness bug: the Key identifies the COMPILED KERNEL (codegen inputs
     * only), while (Key, bindings, subgrid) identifies the ARGUMENT LIST, which
     * holds the device pointers. The same generated kernel is deliberately
     * shared across buffer sets — e.g. the plus and minus wavefunction sums in
     * twin mode — so the arglist must not be keyed on the Key alone.
     *
     * `overrides` supplies per-launch scalar values that are not solver params
     * (RNG seed/step/amplitudes, convolve width/height/sigma): names that would
     * otherwise be unknown to scalarValue(). nullptr keeps the kernel's declared
     * scalars reading their solver values. Values only refresh the device
     * scalar buffers when they actually change (the last_scalar_bytes cache).
     */
    void launch( const Key& key, const MatrixBindings& matrices, Type::uint32 subgrid,
                 LaunchShape shape, const char* prefix, Type::uint32 label_index, StreamHandle stream,
                 const std::map<std::string, ScalarValue>* overrides = nullptr );

    /**
     * @brief Forget the kernels recorded into the last plan.
     *
     * Called at the start of a plan recording so syncPlanKernelScalars() only
     * touches the kernels the plan actually launches.
     */
    void clearPlanKernels() {
        plan_kernel_keys_.clear();
    }
    /**
     * @brief Re-sync the device scalar buffers of every kernel the recorded plan
     *        launches.
     *
     * A recorded plan replays its kernels without going through launch(), so
     * their scalar buffers (t/dt/t_max — the values that are NOT baked) would
     * otherwise stay frozen at the values they held during recording. This runs
     * on the replay path, just before the plan is submitted, so a per-step
     * change (a dt clamp, say) reaches the GPU. The per-kernel last_scalar_bytes
     * cache makes it a no-op when nothing changed.
     */
    void syncPlanKernelScalars();

    /**
     * @brief Everything launch() was asked to do, recorded so it can be done again
     * later, on its own.
     *
     * This is what lets the isolated kernel benchmark (--benchmark kernels)
     * measure exactly the kernels a real step runs, with the real bindings,
     * shapes and baked feature flags, without rebuilding any of that by hand —
     * a hand-built copy would drift from the solver the first time a verb
     * changed.
     *
     * NOT to be confused with beginCapture()/endCapture() above, which is CUDA
     * *stream* capture (building a graph). This captures a DESCRIPTION of the
     * launch on the host; that one captures the launch itself onto the device.
     */
    struct CapturedLaunch {
        std::string label; ///< "K1", "Sum for K2", ... — prefix + label_index
        Key key; ///< the codegen identity of the captured kernel
        MatrixBindings matrices; ///< the bindings the launch was made with
        Type::uint32 subgrid = 0; ///< the subgrid the launch targeted
        LaunchShape shape; ///< the launch geometry
        std::string prefix; ///< diagnostic prefix ("K", "Sum for K", ...)
        Type::uint32 label_index = 0; ///< per-prefix index appended to the label
        /**
         * @brief BY VALUE, not the caller's pointer: the override map is routinely a
         * local in the calling verb, so it is gone long before a captured
         * launch is replayed.
         */
        std::map<std::string, ScalarValue> overrides; ///< per-launch scalar overrides
        bool has_overrides = false; ///< whether `overrides` is meaningful
    };

    /**
     * @brief Arm/disarm the sink. While armed, every launch() appends its descriptor
     * AND still launches: capture is observational, so the solver's state stays
     * valid and one ordinary iterate() yields the whole step's launch list.
     */
    void beginLaunchCapture( std::vector<CapturedLaunch>* sink ) {
        capture_sink_ = sink;
    }
    /**
     * @brief Disarm the sink.
     */
    void endLaunchCapture() {
        capture_sink_ = nullptr;
    }

    /**
     * @brief Re-issue a captured launch onto `stream`. The arglist cache is keyed on
     * (kernel identity, bindings, subgrid), so replaying costs no more than the
     * original did.
     */
    void replayCaptured( const CapturedLaunch& c, StreamHandle stream ) {
        launch( c.key, c.matrices, c.subgrid, c.shape, c.prefix.c_str(), c.label_index, stream,
                c.has_overrides ? &c.overrides : nullptr );
    }

   protected:
    /**
     * @brief Fill in the device-dependent half of the toolchain identity: the arch
     * flag, the device name and driver version that key the disk cache, and any
     * toolkit include path the compiler needs. Also where a backend records the
     * device its compile workers must bind to.
     */
    virtual void probeToolchain( DSL::JitToolchain& tool ) = 0;

    /**
     * @brief Which backend the emitted kernels are compiled for. Baked into every
     * kernel as the PHOENIX_TARGET_CUDA / PHOENIX_TARGET_VULKAN defines, so a
     * DSL body can carry backend-specialized sections. Defaults to CUDA; the
     * Vulkan runtime overrides it.
     */
    virtual DSL::DslTarget target() const {
        return DSL::DslTarget::CUDA;
    }

    /**
     * @brief Called once at the top of every compile worker thread, before the first
     * compile: CUDA makes the primary context current there. Default no-op.
     */
    virtual void bindWorkerThread() {}

    /**
     * @brief One backend-assembly artifact produced at compile time for
     * `--jit debug asm`: the file extension (".ptx", ".sass", ".spvasm") and the
     * text to write. Built by the backend, which owns the disassembler.
     */
    struct AsmArtifact {
        std::string ext;  ///< file extension, including the leading dot
        std::string text; ///< the assembly text
    };

    /**
     * @brief What a backend compile produces.
     *
     * `aux_source` is the intermediate the toolchain went through (slangc's
     * CUDA C++ on CUDA) — kept only so `--jit debug cuda` can show what the
     * low-level compiler saw; empty on a disk-cache hit and for backends that
     * have no such stage. `asm_artifacts` is the backend assembly for
     * `--jit debug asm` (PTX + SASS on CUDA, SPIR-V assembly on Vulkan), also
     * empty on a disk-cache hit. `from_cache` reports a disk-cache hit (it
     * suppresses the dumps and annotates the note).
     */
    struct CompileOutcome {
        std::unique_ptr<KernelProgram> program; ///< the launchable compiled kernel
        std::string aux_source; ///< intermediate source (slangc CUDA C++), if any
        std::vector<AsmArtifact> asm_artifacts; ///< backend assembly, if requested
        bool from_cache = false; ///< true on a disk-cache hit
        /**
         * @brief Static instruction mix, counted by the backend from whatever IR it
         * just produced (PTX on CUDA, SPIR-V on Vulkan). Only the op fields are
         * meaningful here — the byte fields are filled per launch, where the
         * bindings are known.
         */
        KernelCostStore::Cost cost;
    };

    /**
     * @brief Compile one emitted kernel into a launchable program. Runs on the solver
     * thread (compileInline / kernelSync) AND on the compile workers, so it must
     * be thread-safe; `tool` is the CALLER's toolchain (each worker has its own
     * scratch directory), never toolchain_. When @p want_asm is set the backend
     * also fills CompileOutcome::asm_artifacts.
     */
    virtual CompileOutcome compileProgram( const DSL::DslKernel& meta, const DSL::JitToolchain& tool,
                                           bool want_asm = false ) = 0;

    /**
     * @brief Second construction phase. probeToolchain() is virtual, so it cannot run
     * from this class's constructor; the concrete backend calls startWorkers()
     * at the END of its own constructor, once its vtable is in place. Probes the
     * toolchain, opens the disk cache and spawns the --jit workers <n> threads.
     */
    void startWorkers();

    /**
     * @brief First teardown phase, the mirror of startWorkers(): stops and joins the
     * compile workers. The concrete backend calls this at the TOP of its
     * destructor — a worker may be inside compileProgram()/bindWorkerThread(),
     * which are gone once the derived part is destroyed. Idempotent;
     * ~KernelRuntime calls it again as a safety net.
     */
    void stopWorkers();

    /**
     * @brief The solver the runtime serves. Only reachable through solver_access.hpp
     * from neutral code (solver.hpp is nvcc-only); a backend subclass compiled
     * by nvcc may use it directly.
     */
    Solver& solver_;

   private:
    struct CompiledKernel {
        /**
         * @brief Take ownership of an emitted kernel and its compiled program.
         */
        CompiledKernel( DSL::DslKernel m, std::unique_ptr<KernelProgram> p )
            : meta( std::move( m ) ), program( std::move( p ) ) {}
        DSL::DslKernel meta; ///< the emitted DSL kernel (geometry + flags baked)
        std::unique_ptr<KernelProgram> program; ///< the launchable compiled program
        /**
         * @brief The compiled kernel's identity (cacheKey + geometry + emitted-source
         * hash, see kernel()). Distinct baked variants share an entry name but
         * NOT an identity, and the arglist cache is keyed on it: an arglist
         * built from the old variant's scalar buffers must never be served to
         * the new one.
         */
        std::string identity;
        /**
         * @brief Per-vector device buffers holding the kernel's unbaked scalars in
         * declaration order (PersistentDevice).
         */
        std::map<DSL::VectorType, std::unique_ptr<Buffer>> scalar_buffers;
        /**
         * @brief Per-vector scalar slot layout: for each type, the declared scalar
         * names in index order.
         */
        std::map<DSL::VectorType, std::vector<std::string>> scalar_slots;
        /**
         * @brief Last packed scalar bytes per vector — the device side is only
         * refreshed when the values actually changed (dt moves every adaptive
         * step; the physics constants do not).
         */
        std::map<DSL::VectorType, std::vector<std::uint8_t>> last_scalar_bytes;
        bool scalars_dirty = true; ///< true when the device scalars must be refreshed
        /**
         * @brief The compile's static op counts, carried so every launch can report
         * them alongside the traffic it computes from the bindings.
         */
        KernelCostStore::Cost cost;
        /**
         * @brief Set once the traffic has been computed and published. The cost of a
         * kernel is fixed by its bindings and its compiled code, so doing this
         * per launch was pure overhead in the benchmark hot path -- an
         * O(bindings^2) name match plus a mutex, hundreds of times per step.
         */
        bool cost_published = false;
    };

    struct ArgSlot {
        std::map<Type::uint32, std::unique_ptr<DSL::KernelArgList>> by_subgrid; ///< one arglist per subgrid
    };

    /**
     * @brief One queued compile: enough to drive the worker without touching solver
     * state (safest: the worker never reads solver_).
     */
    struct AsyncRequest {
        std::string full_key; ///< identity of the requested compiled kernel
        std::string family_geo; ///< family+geometry key the request installs into
        bool baked = false; ///< whether -bake is in effect for this compile
        bool dump_cuda = false; ///< whether --jit debug cuda was requested
        bool dump_asm = false; ///< whether --jit debug asm was requested
        bool verbose = false; ///< --jit verbose: append the compile time to the note
        Key key; ///< the codegen key of the requested kernel
        DSL::DslKernel meta; ///< the emitted DSL kernel to compile
    };
    /**
     * @brief A finished compile, installed by the solver thread via
     * installReadyKernels (or taken directly on the first-use wait path).
     */
    struct AsyncResult {
        std::string full_key; ///< identity of the finished compiled kernel
        std::string family_geo; ///< family+geometry key it installs into
        std::unique_ptr<CompiledKernel> kernel; ///< the finished compiled kernel
        /**
         * @brief The "JIT compiled ..." line, printed by the SOLVER thread when the
         * result is installed. The worker must not touch std::cout: it would
         * interleave with the progress bar the solver thread is drawing.
         */
        std::string note;
    };
    /**
     * @brief Emitted kernel + its identity, produced by emitKernel() and shared by
     * kernel() and prewarm() (DRY: one emission path).
     */
    struct Emitted {
        DSL::DslKernel meta; ///< the emitted DSL kernel
        std::string full_key; ///< its full identity key
        std::string family_geo; ///< its family+geometry key
    };

    /**
     * @brief One compile worker. Takes its toolchain BY VALUE: with --jit workers <n>
     * each worker needs its own scratch directory (see the constructor).
     */
    void workerMain( DSL::JitToolchain tool );

    /**
     * @brief --jit stallfor <ps>: block until every compile that has been in flight for
     * at least `stall_for` ps of simulation time has landed. Called from
     * installReadyKernels (solver thread, outside any capture).
     */
    void stallForOverdueCompiles();

    /**
     * @brief Emit the DSL kernel for `key` and derive its identity keys.
     */
    Emitted emitKernel( const Key& key, const std::string& kstr );
    /**
     * @brief Compute the bytes one launch moves from the bound arglist and publish
     * them, with the compile's static op counts, to the KernelCostStore. Only
     * called once per compiled variant (the answer cannot change while it lives).
     *
     * @param key  the launch key: a summation's Butcher weights decide how many
     *             bound K stages the emitted body actually reads (the emitter
     *             compiles zero-weight terms out), so the traffic figure must
     *             charge only those.
     */
    void recordLaunchCost( const std::string& name, const Key& key, CompiledKernel& ck,
                           const DSL::KernelArgList& al, const LaunchShape& shape ) const;

    /**
     * @brief Wrap a compiled program as a CompiledKernel; `cost` is the compile's
     * static op mix (the byte fields are ignored).
     */
    std::unique_ptr<CompiledKernel> makeCompiledKernel( const std::string& full_key,
                                                        DSL::DslKernel meta, std::unique_ptr<KernelProgram> program,
                                                        const KernelCostStore::Cost& cost = {} );
    /**
     * @brief The currently installed variant for a family+geometry, or nullptr. This
     * is the async-compile fallback: while the new variant compiles, the last
     * one keeps running (stale but never stalling).
     */
    CompiledKernel* currentVariant( const std::string& family_geo );
    /**
     * @brief Insert a compiled kernel as the live variant of its family+geometry,
     * retiring the previous one. Called from the solver thread only.
     */
    void install( const std::string& full_key, const std::string& family_geo,
                  std::unique_ptr<CompiledKernel> ck );
    /**
     * @brief Drop arglists whose kernel has been replaced. Must run outside a stream
     * capture; the dispatcher does so.
     */
    void purgeArgLists();
    /**
     * @brief Emit `key` and, when no variant of it is installed/queued/failed,
     *        enqueue a compile on the worker pool. The prefetch sweep's entry
     *        point; never compiles inline. `--jit debug` still dumps here so
     *        a prefetched kernel is dumped exactly once, like any other miss.
     */
    void prefetchKernel( const Key& key );

    /**
     * @brief Compile `em` for `key`, honouring the async-compile policy.
     */
    CompiledKernel& compileKernel( const Key& key, Emitted em );
    /**
     * @brief Compile `em` for `key` synchronously on the calling thread.
     */
    CompiledKernel& compileInline( const Key& key, Emitted em );
    /**
     * @brief Caller holds `lk` (async_mutex_); the result for full_key is present and
     * not an error. Unlocks, installs and returns the installed kernel.
     */
    CompiledKernel& takeReadyResult( std::unique_lock<std::mutex>& lk,
                                     const std::string& full_key, const std::string& family_geo );
    /**
     * @brief Build the "JIT compiled ..." note for a freshly compiled kernel.
     */
    std::string compileNote( const Key& key, bool baked ) const;

    /**
     * @brief Resolve (compiling on miss) the installed kernel for `key`. Both this
     * and kernel() take the caller's prebuilt key.cacheKey() so launch()
     * formats it once instead of once per lookup (it renders a dozen doubles).
     */
    CompiledKernel& kernel( const Key& key, const std::string& key_str );
    /**
     * @brief Refresh a kernel's device scalar buffers when their values changed.
     */
    void syncKernelScalars( CompiledKernel& ck, const std::map<std::string, ScalarValue>* overrides );
    /**
     * @brief Turn the listed scalars into immediates in the emitted source.
     */
    void bakeScalars( const DSL::DslSource& src, DSL::EmitConfig& cfg ) const;
    /**
     * @brief Resolve (or build and cache) the argument list for (kernel, bindings, subgrid).
     */
    DSL::KernelArgList& arglist( CompiledKernel& ck, const MatrixBindings& matrices, Type::uint32 subgrid );
    /**
     * @brief Resolve one scalar's current value by name.
     */
    ScalarValue scalarValue( const std::string& name ) const;
    /**
     * @brief The runtime's device precision ceiling.
     */
    DSL::PrecisionCeiling ceiling() const;
    /**
     * @brief Cheap fingerprint of the mutable EMIT CONTEXT: everything that
     *        changes the emitted source except the baked scalar values
     *        (feature booleans, block size, precision, target, active system,
     *        geometry, periodic flags, guard map, halo-map size).
     *
     * Used to validate a memoized emission (emit_memo_) without re-building the
     * DSL source. Deliberately conservative: a false mismatch only costs one
     * redundant emission, while a MISS would serve a stale kernel.
     */
    std::string emitContextFingerprint( const Key& key ) const;
    /**
     * @brief Fingerprint of an emitted kernel's baked scalar VALUES, recomputed
     *        from its recorded bindings. Empty when `-bake` is off, because the
     *        source then carries no parameter immediates (the always-baked
     *        lo_init/hi_init and summation weights are run-invariant or ride on
     *        the key). This is what turns a live `-bake` GUI edit into a new
     *        emitted-source hash — and therefore a recompile — even though the
     *        cacheKey() is unchanged.
     */
    std::string bakedScalarFingerprint( const DSL::DslKernel& meta ) const;

    /**
     * @brief --jit debug (JitConfig::debug): dump each generated
     * kernel as it is handed to the JIT compiler. Called on the compile path
     * only, so at most once per distinct kernel.
     */
    std::string debugDumpDir() const;
    /**
     * @brief Whether this kernel matches the --jit debug glob filter.
     */
    bool debugSelects( const Key& key, const DSL::DslKernel& meta ) const;
    /**
     * @brief Dump the emitted kernel source.
     */
    void dumpKernelSource( const Key& key, const std::string& key_str, const DSL::DslKernel& meta ) const;
    /**
     * @brief Dump slangc's CUDA C++ translation.
     */
    void dumpKernelCuda( const Key& key, const DSL::DslKernel& meta, const std::string& aux_source ) const;
    /**
     * @brief Dump the backend assembly (`--jit debug asm`): one file per artifact
     * (PTX/SASS on CUDA, SPIR-V assembly on Vulkan).
     */
    void dumpKernelAsm( const Key& key, const DSL::DslKernel& meta,
                        const std::vector<AsmArtifact>& artifacts ) const;

    /**
     * @brief Warn once when a debug dump was suppressed by a JIT disk-cache hit.
     *
     * `.slang` and `index.txt` are written per distinct kernel either way, but
     * `.cu` / `.ptx` / `.sass` (CUDA) and `.spvasm` (Vulkan) only exist when the
     * kernel is actually compiled. The warning names the workaround instead of
     * silently producing a partial dump or forcing a recompile.
     */
    void warnWarmCacheDumpOnce() const;

    Dispatcher& dispatcher_; ///< the dispatcher launches are submitted through
    DSL::JitToolchain toolchain_; ///< the probed toolchain identity
    /**
     * @brief Run-unique base of the per-compiler scratch directories; startWorkers()
     * hands each worker `work_base_/w<i>` (see the constructor).
     */
    std::string work_base_;
    std::map<std::string, std::unique_ptr<CompiledKernel>> kernels_; ///< installed compiled kernels, keyed by identity
    mutable std::atomic<bool> warm_dump_warned_{ false }; ///< one-shot latch for warnWarmCacheDumpOnce()
    /**
     * @brief Full keys of the kernels recorded into the last plan; their scalar
     *        buffers are re-synced on every replay (see syncPlanKernelScalars).
     */
    std::set<std::string> plan_kernel_keys_;
    /**
     * @brief Memoized emitKernel() result, keyed by the caller's cacheKey().
     *
     * Re-building the DSL source (parsing the system document, resolving `#if`
     * blocks, substituting accessors, emitting the skeleton) on every launch is
     * the dominant CPU cost of every NON-recorded path: `--benchmark`, adaptive
     * and SSFM stepping, and the isolated kernel benchmark. The recorded hot
     * loop only launches while recording, so this mostly serves those paths —
     * but it is what makes `--benchmark` (and its per-kernel breakdown) usable
     * at all, and what keeps the GUI responsive while a live edit recompiles.
     *
     * `fingerprint` is re-checked on every lookup; a change in the emit context
     * or in the baked scalar values (a live GUI edit under `-bake`) discards
     * the entry so a fresh variant is emitted and scheduled. The key is the
     * cacheKey(), so the map is bounded by the number of distinct kernels, not
     * by the number of launches.
     */
    struct EmitMemo {
        Emitted emitted;      ///< the memoized emission (source + identity keys)
        std::string fingerprint; ///< context + baked-value fingerprint it was built under
    };
    std::map<std::string, EmitMemo> emit_memo_;
    /**
     * @brief Variants replaced by a newer build of the same family+geometry. Destroying
     * a CompiledKernel unloads its CUmodule, which invalidates the CUfunctions a
     * recorded graph still holds — and install() can run inside a stream capture
     * (the launch-path compile). So replaced kernels are parked here and freed by
     * installReadyKernels(), which runs outside any capture, one re-record later.
     */
    std::vector<std::unique_ptr<CompiledKernel>> retired_;
    std::map<std::string, std::unique_ptr<ArgSlot>> arglists_; ///< cached arglists, keyed by kernel identity
    bool preparing_ = false; ///< true during the prepare pass (compile/fill without launching)
    bool capturing_ = false; ///< true during stream capture (skip scalar fills)
    /**
     * @brief true during the dispatcher's prefetch sweep (see beginPrefetch):
     * launch() emits + enqueues a missing kernel and returns instead of
     * compiling it inline, so the whole step's first-use variants compile in
     * parallel on the worker pool.
     */
    bool prefetch_ = false;

    /**
     * @brief Non-null while a launch capture is armed; see beginLaunchCapture(). Not
     * owned — the caller keeps the vector alive for the capture's duration.
     */
    std::vector<CapturedLaunch>* capture_sink_ = nullptr;

    std::unique_ptr<DSL::JitCache> cache_; ///< the shared disk cache; null = --jit nocache
    std::vector<std::thread> workers_; ///< --jit workers <n>, at least one
    /**
     * @brief mutable: compileQueueIdle() is a const observer that must still lock.
     */
    mutable std::mutex async_mutex_;
    std::condition_variable async_cv_; ///< signals the workers when a request arrives
    std::deque<AsyncRequest> async_queue_; ///< queued compiles awaiting a worker
    /**
     * @brief full_key -> the simulation time (ps) at which the compile was queued. The
     * timestamp is what --jit stallfor <ps> measures its deadline against.
     */
    std::map<std::string, Type::real> async_inflight_;
    std::map<std::string, AsyncResult> async_results_; ///< finished, awaiting install
    std::map<std::string, std::string> async_errors_; ///< full_key -> failure message
    bool async_stop_ = false; ///< set to tell the workers to exit
    /**
     * @brief The installed variant key per family+geometry (the async fallback).
     */
    std::map<std::string, std::string> variant_key_;
};

} // namespace PHOENIX
