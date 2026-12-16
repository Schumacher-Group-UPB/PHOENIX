#pragma once

/**
 * @file kernel_runtime.hpp
 * @brief The solver's JIT kernel runtime: emits, compiles, caches and launches DSL kernels.
 *
 * Backend-neutral: the compile seam is KernelProgram plus three virtuals, so a second backend
 * supplies its own program and compileProgram() and reuses the rest. Every buffer a recorded
 * graph re-reads on replay (arglists, per-kernel scalars) is owned here. The implementation is
 * split by concern: kernel_runtime.cpp (lifecycle, cache, launch), kernel_emit.cpp (emission),
 * kernel_compile_workers.cpp (asynchronous compile) and kernel_debug_dump.cpp (`--jit debug`).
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
#include "backend/kernel_compiled.hpp"
#include "backend/kernel_debug_dump.hpp"
#include "backend/kernel_emitted.hpp"
#include "backend/kernel_key.hpp"
#include "backend/kernel_program.hpp"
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
class KernelEmitter;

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
     * @brief Kernel family; see KernelFamily.
     */
    using Family = KernelFamily;
    /**
     * @brief Element type of a utility family's buffer; see KernelElem.
     */
    using Elem = KernelElem;
    /**
     * @brief Pre-reduction map of the reduce pass-1 kernels; see KernelReduceMap.
     */
    using ReduceMap = KernelReduceMap;
    /**
     * @brief Codegen identity of one kernel; see KernelKey.
     */
    using Key = KernelKey;

    /**
     * @brief Logical matrix name -> device buffer, per launch (built by the dispatcher
     * verbs from the current subgrid's MatrixContainer::Pointers + temporal
     * oscillation vectors + k-slot offsets).
     */
    using MatrixBindings = std::map<std::string, DSL::SlangBuffer>;

    /**
     * @brief Construct the runtime around its owning solver and dispatcher.
     * Each compiler gets its own directory under one run-unique base, because slangc names its input
     * file after the kernel entry name, which carries no emitted-source hash: two baked variants of one
     * key would otherwise share a filename. `host` belongs to the solver thread, `w<i>` to worker i.
     * @param[in,out] solver [Solver&] the solver whose kernels this runtime serves.
     * @param[in,out] dispatcher [Dispatcher&] the dispatcher the launches are submitted through.
     */
    KernelRuntime( Solver& solver, Dispatcher& dispatcher );

    /**
     * @brief Virtual destructor; stops the compile workers and unloads the kernels.
     * The workers are joined first, so nothing can still be writing; the removal failure is discarded
     * because teardown must never abort.
     */
    virtual ~KernelRuntime();

    /**
     * @brief Non-copyable: owns the compiled-kernel cache and the worker pool.
     */
    KernelRuntime( const KernelRuntime& ) = delete;
    /**
     * @brief Non-copyable: owns the compiled-kernel cache and the worker pool.
     * @return [KernelRuntime&] Never returns; the operator is deleted.
     */
    KernelRuntime& operator=( const KernelRuntime& ) = delete;

    /**
     * @brief Drop the cached arglists (per-subgrid pointer layouts change on geometry
     * changes) and the emission memo. Called from dispatcher teardown.
     * @note invalidate() is the explicit "the world changed" seam (autotuner re-shape, backend
     * migration). Compiled kernels are NOT dropped: their identity carries a hash of the emitted
     * source, so a baked-value edit produces a new key and the old variant stays installed as the
     * async fallback until its replacement compiles.
     */
    void invalidate();

    /**
     * @brief Install any finished async-compiled kernels and mark the plan dirty so
     * the dispatcher re-records with them at the next step boundary. No-op when the worker
     * has nothing ready.
     * The dispatcher calls this at the top of solverSequence, outside any stream capture, which is what
     * makes the arglist purge and the retired-variant release safe. Variants retired by the previous
     * round are freed first, since a full re-record has happened since and no live graph can still
     * reference them. A worker's note is printed here, on the solver thread.
     */
    void installReadyKernels();

    /**
     * @brief Prefetch brackets: while `prefetch_` is set, launch() only emits and enqueues a
     * missing variant, never compiling inline or touching scalars or arglists.
     * @note The dispatcher sweeps the step sequence this way before its real prepare pass, then
     * blocks in waitAllCompiles(), turning the cold-start compile from a serial chain into a
     * parallel batch across the worker pool. Use with beginPrepare()/endPrepare().
     */
    void beginPrefetch();
    /**
     * @brief Ends the prefetch bracket.
     */
    void endPrefetch();

    /**
     * @brief Block until the compile queue is empty and no worker is mid-compile.
     * Call outside any stream capture. No-op when nothing is in flight.
     * Workers erase their entry on failure as well as success, so a failed compile ends the wait instead
     * of hanging it; the error surfaces at the next kernel() call for that key. Results stay staged in
     * async_results_ until installReadyKernels().
     */
    void waitAllCompiles();

    /**
     * @brief Eagerly compile the standard GPE variant (stage 1, the solver's feature
     * flags) on the worker thread at load, so the first graph capture finds it
     * compiled or compiling. Called from Solver::initialize (the subgrid
     * geometry only exists after that point).
     * This is a warm-up, not a promise: the stage abscissa `w` comes from the iterator's tableau, so for
     * an iterator whose first stage has w != 0 the queued variant is not the one the first launch asks
     * for, at the cost of one extra compile. It can never be served in place of the real kernel, since
     * `w` is part of the variant group. A zero halo (SSFM) has no RK stage to warm.
     */
    void prewarm();

    /**
     * @brief Synchronously compile (or load from the disk cache) the exact kernel
     * variant for `key` and install it, bypassing the async-compile fallback
     * machinery. Installs like a normal compile (see install()).
     * @param[in] key [const Key&] The codegen identity of the variant to compile.
     * @note The autotuner needs this: kernel() goes through the async path and could hand back a
     * different baked variant as a fallback, which would make a timing meaningless.
     */
    void kernelSync( const Key& key );

    /**
     * @brief Every fused tile that emits within this backend's static shared-memory budget.
     * Descending candidates because the shared budget is linear in `(tile + 2*halo)^2 * components *
     * (stages + 2)`, so a larger tile amortises the halo read. Probed emit-only, and the same helper backs
     * the autotuner's sweep, so the candidate space cannot drift between probe and tuner.
     * @param[in] key [const Key&] The fused codegen identity without a tile; tile fields are ignored.
     * @return [std::vector<std::pair<int, int>>] Fitting `{tile_c, tile_r}` interiors, largest first; empty when even the
     * smallest tile does not fit.
     * @note Each candidate is emitted and rejected when the `groupshared` budget is exceeded, so
     * this is exactly the set `emitKernel` would accept.
     */
    std::vector<std::pair<int, int>> fusedTileCandidates( const Key& key );

    /**
     * @brief Whether one fused tile emits within the shared-memory budget; emit-only, no compile.
     * @param[in] key [const Key&] The fused codegen identity without a tile.
     * @param[in] tile_c [int] Interior tile width in cells.
     * @param[in] tile_r [int] Interior tile height in cells.
     * @return [bool] True when the tile emits; false for a non-positive tile or one over budget.
     * @note This is the validation behind `--solver ... tile`.
     */
    bool fusedTileFits( const Key& key, int tile_c, int tile_r );

    /**
     * @brief Chooses the fused-RK tile when the launch-shape tuner did not pick one.
     * Prefers the largest fitting tile that still yields at least one block per SM, so a small subgrid
     * does not leave most of the device idle; 0 SMs means "unknown" and imposes no constraint. Runs once
     * at plan-record time and the caller caches the answer.
     * @param[in] key [const Key&] The fused codegen identity without a tile.
     * @return [std::pair<int, int>] The chosen interior tile in cells, or `{0,0}` for no fit — the caller must then
     * fall back to the sequential path.
     */
    std::pair<int, int> chooseFusedTile( const Key& key );

    /**
     * @brief Whether nothing is queued and no worker is compiling; a snapshot, not a wait.
     * `async_inflight_` is the authoritative test: it covers both queued and currently
     * compiling requests, whereas the queue alone empties as soon as a worker picks a job up.
     * @return [bool] True when the compile queue and the in-flight set are both empty.
     * @note Exists for the GUI Developer window, which gates edits to the two DebugConfig
     * strings: a compile worker reads them inside compileProgram(), and ScopedSolverPause does
     * not park the workers, so writing them mid-compile is a genuine std::string tear.
     */
    bool compileQueueIdle() const;

    /**
     * @brief The toolchain identity (device name / driver / arch flag), for the
     * autotuner's cache key. Same object the compile workers use.
     * @return [const DSL::JitToolchain&] The probed toolchain.
     */
    const DSL::JitToolchain& toolchain() const {
        return toolchain_;
    }

    /**
     * @brief The shared disk cache (null when --jit nocache). The autotuner stores its
     * tuning result here (storeText/loadText) so a device/grid only tunes once.
     * @return [DSL::JitCache*] The cache, or null when the disk cache is disabled.
     */
    DSL::JitCache* cache() {
        return cache_.get();
    }

    /**
     * @brief Prepare pass brackets: with `preparing_` set, launch() compiles, fills
     * scalar buffers and builds arglists WITHOUT launching. The dispatcher runs
     * one such pass before the stream capture begins so no device allocation or
     * copy happens inside the capture.
     */
    void beginPrepare();
    /**
     * @brief End the prepare pass.
     */
    void endPrepare();

    /**
     * @brief Whether the dispatcher's prepare pass is running.
     * @return [bool] true between beginPrepare() and endPrepare().
     */
    bool preparing() const {
        return preparing_;
    }
    /**
     * @brief Whether the dispatcher's prefetch sweep is running.
     * @return [bool] true between beginPrefetch() and endPrefetch().
     */
    bool prefetching() const {
        return prefetch_;
    }

    /**
     * @brief Capture brackets: with `capturing_` set, launch() skips the scalar-buffer
     * fill (already done by the prepare pass) — a synchronous H2D copy is
     * illegal inside stream capture. Set around the stream capture begin and end.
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
     * @brief Compiles (on first use) and launches one kernel.
     * In prepare mode only the compile, allocate and arglist work runs. Scalar values refresh the
     * device buffers only when they actually change, which the last_scalar_bytes cache detects.
     *
     * In prefetch mode the launch only emits and enqueues. The prepare pass allocates, fills scalars and
     * builds the arglist without submitting; a replayed plan skips launch() entirely, which is why the
     * kernels it used are remembered for the scalar re-sync. Scalar buffers are filled only outside a
     * capture, since a synchronous host-to-device copy is illegal there. The cost model is published once
     * per compiled variant, deliberately not gated on an active benchmark, because the isolated kernel
     * benchmark reads it while benchmark timing is off.
     * @param[in] key [const Key&] The codegen identity of the kernel to launch.
     * @param[in] matrices [const MatrixBindings&] Binds the kernel's declared matrix names for the current subgrid.
     * @param[in] subgrid [Type::uint32] Selects the per-subgrid argument list.
     * @param[in] shape [LaunchShape] The launch geometry.
     * @param[in] prefix [const char*] Diagnostic prefix of the launch label ("K", "Sum for K", ...).
     * @param[in] label_index [Type::uint32] Per-prefix index appended to the label; 0 appends nothing.
     * @param[in] stream [StreamHandle] Null for an eager launch, or the recorded plan's stream to capture the launch.
     * @param[in] overrides [const std::map<std::string, ScalarValue>*] Per-launch scalar values that are not solver params (RNG seed, step,
     * amplitudes, convolve width, height, sigma); null keeps the kernel's declared scalars
     * reading their solver values.
     * @param[in] scalar_slot [Type::uint32] Which scalar slot of the kernel's scalar buffer this launch reads: the substep within the
     * superstep of the kernel's level (see scalarValue()). Slot 0 is the only slot of a run without refinement.
     * @note Two cache identities are in play, and conflating them is a correctness bug: the Key
     * identifies the compiled kernel (codegen inputs only), while (Key, bindings, subgrid)
     * identifies the argument list, which holds the device pointers. The same generated kernel
     * is deliberately shared across buffer sets, so the arglist cannot be keyed on the Key alone.
     */
    void launch( const Key& key, const MatrixBindings& matrices, Type::uint32 subgrid,
                 LaunchShape shape, const char* prefix, Type::uint32 label_index, StreamHandle stream,
                 const std::map<std::string, ScalarValue>* overrides = nullptr, Type::uint32 scalar_slot = 0 );

    /**
     * @brief Forgets the kernels recorded into the last plan, so syncPlanKernelScalars touches
     * only what the new plan actually launches.
     */
    void clearPlanKernels() {
        plan_kernel_keys_.clear();
    }
    /**
     * @brief Number of launches issued onto a plan stream since the last resetPlanLaunchCount().
     * @return [std::uint64_t] Launches recorded into the plan being (or last) recorded; prepare passes do not count.
     */
    std::uint64_t planLaunchCount() const {
        return plan_launch_count_;
    }
    /**
     * @brief Restarts the plan launch count; called right before a plan is recorded.
     */
    void resetPlanLaunchCount() {
        plan_launch_count_ = 0;
    }
    /**
     * @brief Re-syncs the device scalar buffers of every kernel the recorded plan launches.
     * @note A replayed plan never goes through launch(), so the unbaked scalars (t, dt, t_max)
     * would otherwise stay frozen at their recording-time values. Runs on the replay path just
     * before submission, so a per-step clamp reaches the GPU; the last_scalar_bytes cache makes
     * it a no-op when nothing changed.
     */
    void syncPlanKernelScalars();

    /**
     * @brief A description of one launch() call, replayable on its own later.
     *
     * This is what lets the isolated kernel benchmark measure exactly the kernels a real step
     * runs, with the real bindings, shapes and flags, without a hand-built copy drifting from
     * the solver.
     *
     * NOT to be confused with beginCapture()/endCapture(), which is CUDA *stream* capture: this
     * captures a description of the launch on the host.
     */
    struct CapturedLaunch {
        std::string label; ///< "K1", "Sum for K2", ... — prefix + label_index
        Key key; ///< the codegen identity of the captured kernel
        MatrixBindings matrices; ///< the bindings the launch was made with
        Type::uint32 subgrid = 0; ///< the subgrid the launch targeted
        LaunchShape shape; ///< the launch geometry
        std::string prefix; ///< diagnostic prefix ("K", "Sum for K", ...)
        Type::uint32 label_index = 0; ///< per-prefix index appended to the label
        std::map<std::string, ScalarValue> overrides; ///< BY VALUE, not the caller's pointer: the override map is routinely a local in the calling verb, so it is gone long before a captured launch is replayed.
        bool has_overrides = false; ///< whether `overrides` is meaningful
        Type::uint32 scalar_slot = 0; ///< the scalar slot the launch read
    };

    /**
     * @brief Arms the sink. While armed, every launch() appends its descriptor and still
     * launches, so capture is observational and the solver's state stays valid.
     * @param[in,out] sink [std::vector<CapturedLaunch>*] Receives one descriptor per launch; must outlive the capture.
     */
    void beginLaunchCapture( std::vector<CapturedLaunch>* sink ) {
        capture_sink_ = sink;
    }
    /**
     * @brief Disarms the sink.
     */
    void endLaunchCapture() {
        capture_sink_ = nullptr;
    }

    /**
     * @brief Re-issues a captured launch onto @p stream; the arglist cache makes it cheap.
     * @param[in] c [const CapturedLaunch&] The descriptor recorded by an armed launch().
     * @param[in] stream [StreamHandle] The submission context to launch onto.
     */
    void replayCaptured( const CapturedLaunch& c, StreamHandle stream ) {
        launch( c.key, c.matrices, c.subgrid, c.shape, c.prefix.c_str(), c.label_index, stream,
                c.has_overrides ? &c.overrides : nullptr, c.scalar_slot );
    }

   protected:
    /**
     * @brief Fill in the device-dependent half of the toolchain identity: the arch
     * flag, the device name and driver version that key the disk cache, and any
     * toolkit include path the compiler needs. Also where a backend records the
     * device its compile workers must bind to.
     * @param[in,out] tool [DSL::JitToolchain&] The toolchain to complete.
     */
    virtual void probeToolchain( DSL::JitToolchain& tool ) = 0;

    /**
     * @brief Which backend the emitted kernels are compiled for. Baked into every
     * kernel as the PHOENIX_TARGET_CUDA / PHOENIX_TARGET_VULKAN defines, so a
     * DSL body can carry backend-specialized sections. Defaults to CUDA; the
     * Vulkan runtime overrides it.
     * @return [DSL::DslTarget] The target of this backend.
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
     * @brief One backend-assembly file for `--jit debug asm`: extension and text, built by the
     * backend that owns the disassembler.
     */
    using AsmArtifact = KernelAsmArtifact;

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
        KernelCostStore::Cost cost; ///< Static instruction mix, counted by the backend from whatever IR it just produced (PTX on CUDA, SPIR-V on Vulkan). Only the op fields are meaningful here — the byte fields are filled per launch, where the bindings are known.
    };

    /**
     * @brief Compile one emitted kernel into a launchable program. Runs on the solver
     * thread (compileInline / kernelSync) AND on the compile workers, so it must
     * be thread-safe; `tool` is the CALLER's toolchain (each worker has its own
     * scratch directory), never toolchain_. When @p want_asm is set the backend
     * also fills CompileOutcome::asm_artifacts.
     * @param[in] meta [const DSL::DslKernel&] The emitted kernel to compile.
     * @param[in] tool [const DSL::JitToolchain&] The calling thread's toolchain.
     * @param[in] want_asm [bool] Whether to render the backend assembly.
     * @return [CompileOutcome] The program plus the optional intermediates.
     */
    virtual CompileOutcome compileProgram( const DSL::DslKernel& meta, const DSL::JitToolchain& tool,
                                           bool want_asm = false ) = 0;

    /**
     * @brief Second construction phase. probeToolchain() is virtual, so it cannot run
     * from this class's constructor; the concrete backend calls startWorkers()
     * at the END of its own constructor, once its vtable is in place. Probes the
     * toolchain, opens the disk cache and spawns the --jit workers <n> threads.
     * A null cache_ after this is the "no disk cache" state, which JitCompiler::compile() reads as a
     * straight fall-through to compileSlow. At least one worker always exists so the async fallback
     * path is never starved.
     */
    void startWorkers();

    /**
     * @brief First teardown phase, the mirror of startWorkers(): stops and joins the
     * compile workers. Idempotent; ~KernelRuntime calls it again as a safety net.
     * @note The concrete backend calls this at the TOP of its destructor, before the derived part is
     * gone, because a worker may still be inside compileProgram() or bindWorkerThread().
     */
    void stopWorkers();

    Solver& solver_; ///< The solver the runtime serves. Only reachable through solver_access.hpp from neutral code (solver.hpp is nvcc-only); a backend subclass compiled by nvcc may use it directly.

   private:
    friend class KernelEmitter;

    /**
     * @brief The emitted kernel plus its identity keys; see EmittedKernel.
     */
    using Emitted = EmittedKernel;

    /**
     * @brief One compile worker. Takes its toolchain BY VALUE: with --jit workers <n>
     * each worker needs its own scratch directory (see the constructor).
     * Everything but the compile itself is guarded by async_mutex_; the worker never prints and never
     * reads solver state, which is why AsyncRequest carries everything it needs. A failure is staged as
     * a message instead of thrown, so the solver thread reports it at the next kernel() call.
     * @param[in] tool [DSL::JitToolchain] This worker's own toolchain, so each worker has its own scratch directory.
     */
    void workerMain( DSL::JitToolchain tool );

    /**
     * @brief `--jit stallfor <ps>`: blocks until every compile in flight for at least that much
     * simulation time has landed.
     * A compile queued at simulation time t0 may keep running on its stale fallback until
     * t >= t0 + stall_for. Waits for all overdue compiles, not just the first, since every fallback
     * involved is equally stale; a failed compile erases its inflight entry and ends the wait.
     */
    void stallForOverdueCompiles();

    /**
     * @brief Emits the DSL kernel for @p key and derives its identity keys.
     * The compiled-kernel identity is `kstr`, the geometry and define-map digest, the active system, the
     * baked block size and a hash of the emitted source. That last hash is what makes a baked-value edit a
     * NEW kernel rather than a stale cache hit. The identity minus the hash is the variant group, which
     * keeps the old variant alive as the async-compile fallback. The work is done by KernelEmitter.
     * @param[in] key [const Key&] The codegen identity to emit.
     * @param[in] kstr [const std::string&] The caller's already-built key.cacheKey(); passing it avoids formatting a dozen
     * doubles twice per launch.
     * @throws std::runtime_error When the active system lacks the kernel block, a fused tile exceeds the
     * shared-memory budget, or an envelope slot is not expressible on the device.
     * @return [Emitted] The emitted kernel with its full key and variant-group key.
     */
    Emitted emitKernel( const Key& key, const std::string& kstr );
    /**
     * @brief Publishes the traffic one launch moves, with the compile's static op counts.
     * The traffic is read from the arglist rather than the declared bindings, so a binding the baked flags
     * compiled out is absent by construction. Only one pass per array is counted — the floor on traffic,
     * hence the ceiling on speed — and the K binding is scaled by the stages the body really reads, since
     * the emitter drops zero-weight terms. A read-write binding is charged as a write, which understates
     * the in-place families.
     * @param[in] name [const std::string&] The launch label the cost is recorded under.
     * @param[in] key [const Key&] The launch key: a summation's Butcher weights decide how many bound K stages
     * the body reads, since zero-weight terms are compiled out, so the traffic must charge only
     * those.
     * @param[in,out] ck [CompiledKernel&] The kernel whose cost is published; its `cost_published` is set.
     * @param[in] al [const DSL::KernelArgList&] The resolved bindings the traffic is read from.
     * @param[in] shape [const LaunchShape&] The launch geometry, for the element count.
     * @note Called once per compiled variant; the answer cannot change while it lives.
     */
    void recordLaunchCost( const std::string& name, const Key& key, CompiledKernel& ck,
                           const DSL::KernelArgList& al, const LaunchShape& shape ) const;

    /**
     * @brief Wraps a compiled program as a CompiledKernel; @p cost is the compile's static op
     * mix, whose byte fields are ignored.
     * The unbaked scalars are grouped per vector type in declaration order; `-- Shared --` groupshared
     * arrays are compile-time storage, so they and the baked scalars are skipped.
     * @param[in] full_key [const std::string&] The kernel's full identity key.
     * @param[in] meta [DSL::DslKernel] The emitted kernel; moved into the result.
     * @param[in] program [std::unique_ptr<KernelProgram>] The compiled program; ownership moves in.
     * @param[in] level [int] Refinement level the kernel was emitted for; its scalar slots read that level's values.
     * @param[in] cost [const KernelCostStore::Cost&] The compile's static op counts.
     * @return [std::unique_ptr<CompiledKernel>] The wrapped kernel, not yet installed.
     */
    std::unique_ptr<CompiledKernel> makeCompiledKernel( const std::string& full_key,
                                                        DSL::DslKernel meta, std::unique_ptr<KernelProgram> program,
                                                        int level, const KernelCostStore::Cost& cost = {} );
    /**
     * @brief The installed variant for a family+geometry, or nullptr when none is installed.
     * @param[in] family_geo [const std::string&] The variant-group key.
     * @return [CompiledKernel*] The live variant, or null.
     * @note This is the async-compile fallback: while the new variant compiles, the last one
     * keeps running, stale but never stalling.
     */
    CompiledKernel* currentVariant( const std::string& family_geo );
    /**
     * @brief Insert a compiled kernel as the live variant of its family+geometry,
     * retiring the previous one. Called from the solver thread only.
     * A replaced kernel is retired rather than destroyed: a recorded graph may still hold its module's
     * function handles and install() can run inside a capture, so installReadyKernels() frees the retired
     * set at a safe point, together with the argument lists that referenced it.
     * @param[in] full_key [const std::string&] The kernel's full identity key.
     * @param[in] family_geo [const std::string&] The variant-group key it becomes the live variant of.
     * @param[in] ck [std::unique_ptr<CompiledKernel>] The kernel to install; ownership moves in.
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
     * enqueue a compile on the worker pool. The prefetch sweep's entry
     * point; never compiles inline.
     * The prefetch sweep's purpose is to get every first-use variant onto the pool at once so the workers
     * compile concurrently; the prepare pass then finds them installed. A key already installed, queued
     * or failed is skipped — the first two would be redundant and the last surfaces from kernel() later.
     * A prefetched kernel is still dumped under --jit debug, so it appears exactly once like any miss.
     * @param[in] key [const Key&] The codegen identity to prefetch.
     */
    void prefetchKernel( const Key& key );

    /**
     * @brief Compile `em` for `key`, honouring the async-compile policy.
     * Paths in order: the worker already finished (install or throw); it is in flight and a fallback may
     * be used (return the current variant, which the solver keeps stepping on until
     * installReadyKernels re-records); in flight with no usable fallback (wait); not in flight (enqueue
     * when a fallback may be used, else compile inline). "May be used" is the --jit stall policy, applied
     * here rather than in installReadyKernels because it must stop a stale kernel from being handed out
     * at all; `stallfor` is a deadline on an already-running fallback and lives at the step boundary.
     * @param[in] key [const Key&] The codegen identity being compiled.
     * @param[in] em [Emitted] The emission to compile; its kernel may be moved into the worker queue.
     * @throws std::runtime_error When the compile failed or the worker pool was stopped while waiting.
     * @return [CompiledKernel&] The kernel to launch now; a stale fallback while the real one compiles.
     */
    CompiledKernel& compileKernel( const Key& key, Emitted em );
    /**
     * @brief Compiles @p em on the calling thread and installs it.
     * @param[in] key [const Key&] The codegen identity being compiled.
     * @param[in] em [Emitted] The emission to compile; its kernel is moved into the installed kernel.
     * @return [CompiledKernel&] The installed kernel.
     * @note The disk cache makes this milliseconds; a genuine miss costs the accepted first-use budget.
     */
    CompiledKernel& compileInline( const Key& key, Emitted em );
    /**
     * @brief Caller holds `lk` (async_mutex_); the result for full_key is present and
     * not an error. Unlocks, installs and returns the installed kernel.
     * @param[in,out] lk [std::unique_lock<std::mutex>&] Held async_mutex_ on entry and left unlocked on return.
     * @param[in] full_key [const std::string&] The finished kernel's full identity key.
     * @param[in] family_geo [const std::string&] The variant-group key it installs into.
     * @return [CompiledKernel&] The installed kernel.
     * @note The worker never prints; its note is emitted here, on the solver thread, so it cannot
     * interleave with the progress bar.
     */
    CompiledKernel& takeReadyResult( std::unique_lock<std::mutex>& lk,
                                     const std::string& full_key, const std::string& family_geo );
    /**
     * @brief Build the "JIT compiled ..." note for a freshly compiled kernel.
     * @param[in] key [const Key&] The compiled kernel's codegen identity.
     * @param[in] baked [bool] Whether -bake was in effect for the compile.
     * @return [std::string] The note text.
     */
    std::string compileNote( const Key& key, bool baked ) const;
    /**
     * @brief The calling thread's id as a short string, for `--jit verbose` compile notes.
     * The notes are the quickest way to tell a compile on the solver thread from one on a worker
     * or on the GUI frame loop, which is what a context-binding bug looks like from the outside.
     * @return [std::string] The thread id.
     */
    static std::string compileThreadLabel();

    /**
     * @brief Resolve (compiling on miss) the installed kernel for `key`. Both this
     * and kernel() take the caller's prebuilt key.cacheKey() so launch()
     * formats it once instead of once per lookup (it renders a dozen doubles).
     * Emission is memoized because building the DSL source costs far more than checking the
     * fingerprint, and every non-recorded path launches every step. On a fingerprint match a variant
     * that is still compiling resolves through compileKernel, which serves the async fallback. The
     * fingerprint is taken before the emission is handed over, since compileKernel may move its meta
     * into the worker queue.
     * @param[in] key [const Key&] The codegen identity to resolve.
     * @param[in] key_str [const std::string&] The caller's key.cacheKey().
     * @return [CompiledKernel&] The kernel to launch; a stale fallback while the real one compiles.
     */
    CompiledKernel& kernel( const Key& key, const std::string& key_str );
    /**
     * @brief Refresh a kernel's device scalar buffers when their values changed.
     * Packs every scalar slot the kernel has been launched with into one buffer per vector type and
     * uploads it once; slot `s` holds the values of substep `s` of the kernel's level.
     * @param[in,out] ck [CompiledKernel&] The kernel whose scalar buffers are refreshed.
     * @param[in] overrides [const std::map<std::string, ScalarValue>*] Per-launch values that replace the solver's for the named scalars (in every slot); null reads every
     * scalar from the solver.
     * @note The packed bytes are compared against the last upload, so a steady step costs a handful of
     * byte compares: only dt actually moves per step.
     */
    void syncKernelScalars( CompiledKernel& ck, const std::map<std::string, ScalarValue>* overrides );
    /**
     * @brief Grows a kernel's scalar buffer to hold at least @p slots slots.
     * A buffer that already exists is dropped and the kernel's arglists are purged, because they hold
     * the old buffer's address; the next sync re-allocates and refills it.
     * @param[in,out] ck [CompiledKernel&] The kernel whose scalar slot count is raised.
     * @param[in] slots [Type::uint32] Required slot count; a smaller or equal value is a no-op.
     * @note Growth only happens in the prepare pass, outside any stream capture, because a launch with a
     * new slot is always seen there first.
     */
    void ensureScalarSlots( CompiledKernel& ck, Type::uint32 slots );
    /**
     * @brief Bakes the kernel's declared scalars into the emitted source as immediates.
     * Only runs under -bake. t/dt/t_max and the stage abscissa `w` stay dynamic. The baked values are part
     * of the compiled artifact, so changing one recompiles through the emitted-source hash. A wide
     * literal carries the `lf` suffix: Slang lexes an unsuffixed decimal as `float`, so a bare
     * `double(0.15)` would round to fp32 before the cast.
     * @param[in] src [const DSL::DslSource&] The source whose declared scalars are baked.
     * @param[in,out] cfg [DSL::EmitConfig&] Receives the literals in `bake_set`.
     * @param[in] level [int] Refinement level whose grid values (`dx`, `dV`, ...) are baked.
     */
    void bakeScalars( const DSL::DslSource& src, DSL::EmitConfig& cfg, int level ) const;
    /**
     * @brief Resolves (or builds and caches) the argument list for one kernel, bindings and subgrid.
     * The cache key is the compiled identity, NOT the caller's cacheKey(): distinct baked variants share
     * a key_str but must never share an arglist, because the list holds the old variant's scalar-buffer
     * pointers. The binding hash is folded in for the same reason — the same kernel runs on different
     * buffers. Scalar vectors resolve through deviceAddress(), never devicePtr(), which is null on a
     * backend without a flat address space.
     * @param[in,out] ck [CompiledKernel&] The kernel the list is built for.
     * @param[in] matrices [const MatrixBindings&] The launch's matrix bindings.
     * @param[in] subgrid [Type::uint32] The subgrid the list targets.
     * @param[in] scalar_slot [Type::uint32] The scalar slot the list binds: the scalar vectors are bound as the sub-range of that slot,
     * the same way a batched step binds its slice of a temporal amplitude buffer. Slot 0 adds nothing to the cache key.
     * @return [DSL::KernelArgList&] The cached or freshly built list.
     */
    DSL::KernelArgList& arglist( CompiledKernel& ck, const MatrixBindings& matrices, Type::uint32 subgrid,
                                 Type::uint32 scalar_slot );
    /**
     * @brief Resolve one scalar's current value by name, for a level and substep.
     * The system-agnostic built-ins come from the one table the scalar catalog is derived from; `w` has
     * no getter because it is baked per stage. An envelope count resolves from the registry's group size,
     * not from the amp buffer count, which is 0 until the first updateKernelTime(). The extrema sentinels
     * match the ceiling, so an fp32 kernel bakes FLT_MAX rather than a DBL_MAX the cast would overflow to
     * infinity, and no real value can cross them.
     * The grid and time built-ins are read from the level's parameters: `t` of substep `s` is
     * `t + s * dt` of that level, `dt` is the level's own step.
     * @param[in] name [const std::string&] The scalar's declared name.
     * @param[in] level [int] Refinement level whose grid and time values are read; 0 is `system.p`.
     * @param[in] substep [Type::uint32] Substep within the superstep; 0 leaves `t` untouched.
     * @throws std::runtime_error When no source knows the name.
     * @throws std::out_of_range When the level does not exist.
     * @return [ScalarValue] The current value.
     */
    ScalarValue scalarValue( const std::string& name, int level, Type::uint32 substep = 0 ) const;
    /**
     * @brief The run's device precision ceiling, which every DSL kernel is compiled for.
     * @return [DSL::PrecisionCeiling] The ceiling of the solver's system.
     */
    DSL::PrecisionCeiling ceiling() const;
    /**
     * @brief Cheap fingerprint of the mutable EMIT CONTEXT: everything that
     * changes the emitted source except the baked scalar values.
     * Used to validate a memoized emission (emit_memo_) without re-building the DSL source. Covers the
     * emitted source's inputs that the Key does not: the evaluated guard map (fingerprinted generically,
     * so a custom system's own guards invalidate the memo too), block size, bake mode, precision, target,
     * active system, solver geometry, periodic flags, halo-map size and the inline envelope specs.
     * Conservative by construction — an extra field only costs a redundant re-emit, while a missing one
     * would serve a stale kernel.
     * @param[in] key [const Key&] Selects the refinement level whose geometry enters the fingerprint; the rest of the key's
     * selectors already live in the caller's cache key.
     * @return [std::string] The fingerprint.
     */
    std::string emitContextFingerprint( const Key& key ) const;
    /**
     * @brief Fingerprint of an emitted kernel's baked scalar VALUES, recomputed from its recorded bindings.
     * This is what turns a live `-bake` GUI edit into a new emitted-source hash — and therefore a
     * recompile — even though the cacheKey() is unchanged. A baked binding records its literal and index
     * -1; re-resolving the live value is what detects the edit. A name that does not resolve is a baked
     * weight or type limit, already covered by the key or the ceiling.
     * @param[in] meta [const DSL::DslKernel&] The emitted kernel whose baked bindings are re-resolved.
     * @param[in] level [int] Refinement level the kernel was emitted for.
     * @return [std::string] The fingerprint; empty when -bake is off, because the source then carries
     * no parameter immediates.
     */
    std::string bakedScalarFingerprint( const DSL::DslKernel& meta, int level ) const;

    Dispatcher& dispatcher_; ///< the dispatcher launches are submitted through
    KernelDebugDump debug_dump_; ///< writes the `--jit debug` dumps of the kernels this runtime compiles
    DSL::JitToolchain toolchain_; ///< the probed toolchain identity
    std::string work_base_; ///< Run-unique base of the per-compiler scratch directories; startWorkers() hands each worker `work_base_/w<i>` (see the constructor).
    std::map<std::string, std::unique_ptr<CompiledKernel>> kernels_; ///< installed compiled kernels, keyed by identity
    std::set<std::string> plan_kernel_keys_; ///< Full keys of the kernels recorded into the last plan; their scalar buffers are re-synced on every replay (see syncPlanKernelScalars).
    std::map<std::string, EmitMemo> emit_memo_; ///< memoized emissions, keyed by the caller's cacheKey()
    std::vector<std::unique_ptr<CompiledKernel>> retired_; ///< Variants replaced by a newer build of the same family+geometry. Destroying a CompiledKernel unloads its CUmodule, which invalidates the CUfunctions a recorded graph still holds — and install() can run inside a stream capture (the launch-path compile). So replaced kernels are parked here and freed by installReadyKernels(), which runs outside any capture, one re-record later.
    std::map<std::string, std::unique_ptr<ArgSlot>> arglists_; ///< cached arglists, keyed by kernel identity
    std::uint64_t plan_launch_count_ = 0; ///< Launches issued onto a plan stream since resetPlanLaunchCount().
    bool preparing_ = false; ///< true during the prepare pass (compile/fill without launching)
    bool capturing_ = false; ///< true during stream capture (skip scalar fills)
    bool prefetch_ = false; ///< true during the dispatcher's prefetch sweep (see beginPrefetch): launch() emits + enqueues a missing kernel and returns instead of compiling it inline, so the whole step's first-use variants compile in parallel on the worker pool.

    std::vector<CapturedLaunch>* capture_sink_ = nullptr; ///< Non-null while a launch capture is armed; see beginLaunchCapture(). Not owned — the caller keeps the vector alive for the capture's duration.

    std::unique_ptr<DSL::JitCache> cache_; ///< the shared disk cache; null = --jit nocache
    std::vector<std::thread> workers_; ///< --jit workers <n>, at least one
    mutable std::mutex async_mutex_; ///< mutable: compileQueueIdle() is a const observer that must still lock.
    std::condition_variable async_cv_; ///< signals the workers when a request arrives
    std::deque<AsyncRequest> async_queue_; ///< queued compiles awaiting a worker
    std::map<std::string, Type::real> async_inflight_; ///< full_key -> the simulation time (ps) at which the compile was queued. The timestamp is what --jit stallfor <ps> measures its deadline against.
    std::map<std::string, AsyncResult> async_results_; ///< finished, awaiting install
    std::map<std::string, std::string> async_errors_; ///< full_key -> failure message
    bool async_stop_ = false; ///< set to tell the workers to exit
    std::map<std::string, std::string> variant_key_; ///< The installed variant key per family+geometry (the async fallback).
};

}
