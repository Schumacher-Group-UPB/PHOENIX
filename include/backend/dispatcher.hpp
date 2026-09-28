#pragma once

/**
 * @file dispatcher.hpp
 * @brief Backend-neutral execution dispatcher — the seam between the solver and
 *        whichever compute backend (CUDA / Vulkan) is active at runtime.
 *
 * @par HOST-COMPILER SAFE (a hard constraint, not a preference)
 * source/backend/kernel_runtime.cpp includes this header and is compiled by
 * cl.exe/g++, so nothing here may pull in thrust, cuda_fp16.h or
 * solver/solver.hpp. A Vulkan-only build must compile without the CUDA toolkit
 * at all. Practical consequences visible in this file: streams are passed as
 * StreamHandle rather than Type::stream_t, and launch geometry is phrased in
 * LaunchShape rather than dim3.
 *
 * @par Declared here, defined elsewhere
 * The templated RK step verbs (calculateK, intermediateSumK, finalSumK, errorK)
 * and synchronizeHalos need solver/solver.hpp + MatrixContainer, which are not
 * host-safe. They are therefore DECLARED here and DEFINED out-of-class in
 * include/backend/dispatcher_steps.hpp, which is included only by nvcc-side
 * translation units (the iterators under
 * source/solver/iterator/ and backend/cuda/dispatcher_cuda.hpp).
 * Adding a step verb means touching both headers.
 */

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/buffer.hpp"
#include "backend/device_arguments.hpp"
#include "backend/gather_types.hpp"
#include "backend/halo_types.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/kernel_timing.hpp"
#include "backend/launch_types.hpp"
#include "backend/reduce_plan.hpp"
#include "core/types.hpp"
#include "compute/device/fft.hpp"
#include "compute/device/rng.hpp"
#include "solver/state_components.hpp"

namespace PHOENIX {

class Autotuner;

class Solver;
template <typename T>
class DeviceMatrix;

/**
 * @brief Number of halo rings still valid at stage @p index, with the bound checked.
 *
 * The K stages consume one halo ring each: stage @p index computes on
 * `halo_size - index` rings, and the final sum lands on the bare interior.
 *
 * Computed signed and checked, because `p.halo_size` is Type::uint32. An
 * iterator whose `halo_size_` is smaller than the stage index it dispatches
 * would otherwise WRAP to 2^32-1 and hand a nonsense launch geometry to the
 * kernel with no diagnostic at all.
 *
 * @param halo_size  the iterator's declared `halo_size_` (Solver::halo_size()).
 * @param index      the stage index being dispatched, i.e. the step verb's
 *                   `Index` template argument.
 * @param verb       step-verb name, used only to build the error message.
 * @return           the remaining halo ring count, guaranteed to be a sane
 *                   (non-wrapped) value.
 * @throws std::runtime_error  when `index > halo_size`, i.e. when the
 *                   iterator's `k_max_`/`halo_size_` do not cover every stage it
 *                   dispatches. This is the enforcement point of that obligation.
 */
inline Type::uint32 currentHaloFor( Type::uint32 halo_size, Type::uint32 index, const char* verb ) {
    const long long ch = (long long)halo_size - (long long)index;
    if ( ch < 0 )
        throw std::runtime_error( std::string( "DispatcherCUDA::" ) + verb + ": stage index " + std::to_string( index ) +
                                  " exceeds the solver's halo_size " + std::to_string( halo_size ) +
                                  " — the iterator's k_max_/halo_size_ must cover every stage it dispatches." );
    return Type::uint32( ch );
}

/**
 * @brief Backend abstraction for the execution-plan submission primitive.
 *
 * The coarse verbs here are plan-level: record once, replay per iteration,
 * re-record on invalidation — so there is no per-kernel virtual dispatch in the
 * hot path. The per-kernel RK step verbs are templated (the Butcher weights are
 * compile-time template arguments) but backend-neutral: their bodies are pure
 * binding/geometry work that ends in kernels().launch().
 *
 * Concrete backends implement the six protected plan primitives plus the
 * factories (getBuffer, getFFT, getRNG, makeAutotuner) and supply a
 * KernelRuntime. CUDA records the per-iteration sequence into a CUDA graph via
 * stream capture; Vulkan records a command buffer.
 *
 * Non-copyable: it owns the backend device itself (on Vulkan the VkDevice and
 * the VMA allocator), and everything else in the Solver allocates from it.
 */
class Dispatcher {
   public:
    /**
     * @brief The per-iteration kernel sequence (the RK step content).
     *
     * Invoked once PER SUBGRID while the plan records; on replay it is not
     * invoked at all — the recorded plan runs instead. Anything a step must do
     * every iteration regardless of recording therefore cannot live in here.
     */
    using SequenceContent = std::function<void()>;

    /**
     * @param solver  the solver this dispatcher serves for its whole lifetime;
     *                the step verbs read its matrices, parameters and dirty flag.
     *                Stored by reference, so it must outlive the dispatcher — it
     *                does, since the Solver owns the dispatcher by unique_ptr.
     */
    explicit Dispatcher( Solver& solver ) : solver_( solver ) {}

    /**
     * @brief Virtual destructor; tears down the backend device and its resources.
     */
    virtual ~Dispatcher() = default;

    /**
     * @brief Non-copyable: the dispatcher owns the backend device itself.
     */
    Dispatcher( const Dispatcher& ) = delete;
    /**
     * @brief Non-copyable: the dispatcher owns the backend device itself.
     */
    Dispatcher& operator=( const Dispatcher& ) = delete;

    /**
     * @brief Record @p content as an execution plan and submit it, or replay the
     *        plan already recorded.
     *
     * Backend-neutral template method: the flow (install ready kernels ->
     * record/replay decision -> teardown on dirty -> prepare pass -> halo sync ->
     * per-subgrid content -> finish) lives on this class; the four plan
     * primitives (beginPlanRecord / endPlanRecord / replayPlan / teardownPlan)
     * are what a backend supplies. Defined in source/backend/dispatcher.cpp
     * (nvcc-side: the halo-sync block touches MatrixContainer).
     *
     * Re-records when the plan is invalidated (Solver::parameters_are_dirty) or
     * must be bypassed (benchmarking active). A re-record is not free: it tears
     * down the previous plan and re-runs @p content once per subgrid before the
     * step can proceed, so `parameters_are_dirty` should be set on real parameter
     * changes only — never once per iteration.
     *
     * Costs O(1) virtual dispatch per iteration; there is no per-kernel virtual
     * dispatch.
     *
     * @param with_graph  false forces direct submission without a recorded plan
     *                    (the path benchmarking uses, since a graph hides the
     *                    individual launches).
     * @param content     the step body; see SequenceContent for when it runs.
     */
    void solverSequence( bool with_graph, const SequenceContent& content );

    /**
     * @brief Set how many fixed steps the next recorded plan folds in.
     *
     * The Dispatcher runs @p content once per subgrid PER BATCHED STEP, with
     * `solver_.batch_index_` set to the step's slice so the envelope bindings
     * select that step's amplitudes. Replaying then advances the state @p k
     * steps under one GPU submission, amortizing per-submit latency. The solver
     * recomputes k each iterate and forces a re-record when it changes.
     */
    void setPlanBatchSteps( Type::uint32 k ) {
        plan_batch_steps_ = k < 1 ? 1 : k;
    }
    /** @brief The batch length the current plan was recorded with. */
    Type::uint32 planBatchSteps() const {
        return plan_batch_steps_;
    }

    /**
     * @brief Mark the recorded plan stale so the next solverSequence re-records.
     *
     * The seam used by live reconfiguration (Solver::migrateBackend, GUI
     * parameter edits that change launch geometry). Must be called on the solver
     * thread under ScopedSolverPause, like every other plan re-record.
     */
    virtual void invalidate() = 0;

    /**
     * @brief Create a backend memory handle. Matrices build their per-subgrid
     *        allocations on these Buffers, so their memory belongs to the active
     *        backend and dies with it.
     *
     * @param bytes  allocation size of the device region.
     * @param flags  persistence protocol: at least one of persistent_host /
     *               persistent_device must be set (the factory enforces this).
     *               A non-persistent side is freed after the corresponding
     *               transfer, which is how the headless run avoids host mirrors.
     * @param name   label used in diagnostics and memory accounting.
     * @return       an owning handle; freeing it releases the backend allocation.
     */
    virtual std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) = 0;

    /**
     * @brief Create a backend device-FFT handle.
     *
     * The concrete backend owns the plan cache — cuFFT on CUDA, VkFFT on Vulkan.
     * @return an owning handle; the Solver keeps exactly one for SSFM and the
     *         FFT filter.
     */
    virtual std::unique_ptr<Compute::Device::FFT> getFFT() = 0;

    /**
     * @brief Create the backend's launch-shape autotuner.
     *
     * The sweep itself is backend-neutral; the backend supplies its device
     * limit, its timer and its cache tag.
     *
     * Pure rather than defaulted-inline on purpose: a default body would need
     * `std::unique_ptr<Autotuner>` to destroy an incomplete type right here, and
     * every backend should state its answer explicitly anyway.
     *
     * @return the autotuner, or null meaning "this backend cannot tune yet" —
     *         callers must treat null as a skip, since tuning is best-effort
     *         throughout and never required for correctness.
     */
    virtual std::unique_ptr<Autotuner> makeAutotuner() = 0;

    /**
     * @brief Static `groupshared` bytes one fused-RK block may request on this
     *        backend (D1 subplan 09).
     *
     * A backend's static shared-memory-per-block limit is device-specific
     * (CUDA's `cudaDevAttrMaxSharedMemoryPerBlock`, Vulkan's
     * `maxComputeSharedMemorySize`), so the fused tile fit check must be per
     * backend rather than the emitter's built-in 48 KiB default. The default is
     * that conservative 48 KiB, which is also the CUDA static limit without the
     * dynamic-shared-memory opt-in.
     */
    virtual long long fusedSharedMemoryBudget() const {
        return 48ll * 1024;
    }

    /**
     * @brief Streaming-multiprocessor count of the running device, or 0 when
     *        unknown.
     *
     * Used by the fused tile probe to prefer a tile that yields enough blocks to
     * keep the device busy (a very large tile can leave most SMs idle). 0 means
     * "no occupancy constraint" and is a valid answer for a backend that cannot
     * report it.
     */
    virtual int deviceMultiprocessorCount() const {
        return 0;
    }

    /**
     * @brief Create a backend device-RNG handle for the stochastic noise.
     *
     * The default engine is counter-based Philox, which is a pure DSL kernel and
     * therefore produces the same stream for a given seed on every backend —
     * that cross-backend stream equality is what makes state migration and
     * backend comparison meaningful. A concrete backend may additionally expose a
     * native engine (cuRAND on CUDA) selected through `--rngEngine`.
     */
    virtual std::unique_ptr<Compute::Device::RNG> getRNG() = 0;

    /**
     * @brief The JIT kernel runtime: compiles/caches the DSL kernels and owns the
     *        per-(kernel, subgrid) launch argument lists.
     *
     * Owned by the Dispatcher (constructed by the concrete backend's
     * constructor) because every step verb launches through it.
     */
    KernelRuntime& kernels() {
        return *kernels_;
    }
    /**
     * @brief Alternate spelling of kernels(), returning the same object.
     *
     * Kept because the SSFM iterator, the autotuner and the FFT filter all say
     * `dispatcher().jit()`.
     */
    KernelRuntime& jit() {
        return *kernels_;
    }

    /**
     * @name Named-parameter model
     * Per-type device vectors plus a name map (DeviceArguments), backend-neutral.
     * Kernels read params as vector loads (`arguments.<type>[index]`); value
     * updates go host -> device via setParameter + parameters().syncToDevice().
     * Because kernels reach the values through pointer indirection, a value
     * change needs NO plan re-record — only changes to launch geometry do. The
     * param Buffers come from getBuffer (PersistentDevice). Implemented
     * non-virtual on the base, since DeviceArguments is backend-neutral.
     * @{
     */

    /**
     * @brief The parameter store, lazily created on first call.
     * @return a stable reference for the dispatcher's lifetime.
     */
    DeviceArguments& parameters();

    /**
     * @brief Register a named parameter before any kernel can bind it.
     * @param name   the name the DSL kernel metadata declares.
     * @param type   the device vector this parameter lives in; determines the
     *               precision the kernel sees.
     * @param value  initial host-side value (the host mirror is always double).
     * @return       the index within that type's vector, i.e. the `[index]` the
     *               emitted kernel loads from.
     */
    DeviceArguments::Index createParameter( const std::string& name, DSL::VectorType type, double value = 0.0 );

    /**
     * @brief Update a parameter's host value. Takes effect on the device only
     *        after parameters().syncToDevice().
     * @param name   must already have been created; unknown names are an error.
     * @param value  the new value, converted to the parameter's declared type.
     */
    void setParameter( const std::string& name, double value );

    /**
     * @brief Read back a parameter's authoritative host value (not the device copy).
     * @param name  must already have been created.
     */
    double getParameter( const std::string& name ) const;
    /** @} */

    /**
     * @name Reduction verbs
     * Deterministic two-pass block reductions, run on the backend's default
     * stream so they stay ordered with the recorded plan without extra sync.
     * @{
     */

    /**
     * @brief Sum of |element|^2 over @p count elements.
     *
     * NON-virtual: the two-pass structure, the kernel families, the launch
     * shapes and the partials layout are all backend-neutral (Reduce::makePlan),
     * and the readback goes through Buffer::copyOut. The scratch partials live
     * in a Buffer allocated through getBuffer(), so a backend supplies nothing
     * reduction-specific at all. Defined in source/backend/dispatcher.cpp.
     *
     * @param buffer  the device buffer to reduce.
     * @param count   number of ELEMENTS (not bytes) to reduce.
     * @param elem    the device element type. Authoritative: element size and
     *                the complex/real family are derived from it via
     *                DSL::vectorTypeSize / vectorRank. A bare byte size would be
     *                ambiguous — 8 bytes is both Complex32 and Float64.
     * @param offset  start this many ELEMENTS into the buffer's device side;
     *                how a matrix reduces one subgrid out of its packed buffer.
     * @param cols       interior width of the strided domain (0 = contiguous).
     * @param row_stride padded row stride of the strided domain (0 = contiguous).
     *                   Together they skip halo padding between interior rows,
     *                   so a subgrid reduction counts each cell exactly once.
     * @return        the norm, as a real.
     */
    Type::real reduceNorm( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0,
                           Type::uint32 cols = 0, Type::uint32 row_stride = 0 );

    /**
     * @brief Minimum and maximum of |element|^2.
     * @param buffer  the device buffer to reduce.
     * @param count   number of ELEMENTS to reduce.
     * @param elem    device element type; see reduceNorm for why the type rather
     *                than a byte size.
     * @param offset  start this many ELEMENTS into the buffer's device side.
     * @param cols / row_stride  interior strided domain (0/0 = contiguous).
     * @param map     the reduced scalar: Abs2 (default), Abs, Re or Im. Sum is
     *                not meaningful for min/max and falls back to Abs2.
     * @return        {min, max} of the mapped scalar, both real.
     */
    std::pair<Type::real, Type::real> reduceExtrema( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0,
                                                     Type::uint32 cols = 0, Type::uint32 row_stride = 0,
                                                     KernelRuntime::ReduceMap map = KernelRuntime::ReduceMap::Abs2 );

    /**
     * @brief Sum of |element| (mean magnitude numerator).
     * @param buffer  the device buffer to reduce.
     * @param count   number of ELEMENTS to reduce.
     * @param elem    device element type; see reduceNorm.
     * @param offset  start this many ELEMENTS into the buffer's device side.
     * @param cols / row_stride  interior strided domain (0/0 = contiguous).
     * @return        the sum of |x|, as a real.
     */
    Type::real reduceAbs( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0,
                          Type::uint32 cols = 0, Type::uint32 row_stride = 0 );

    /**
     * @brief The fused per-matrix stats set: {abs2 min/max, Re min/max,
     *        Im min/max, sum|z|} in ONE two-pass reduction + ONE readback
     *        (E1 D-E1-3).
     *
     * Backend-neutral exactly like the other reduce verbs (the plan, both
     * launches and the readback are shared), so both CUDA and Vulkan provide it.
     * Callers that cannot rely on it should gate on supportsFusedStats().
     *
     * @param buffer  the device buffer to reduce.
     * @param count   number of ELEMENTS to reduce.
     * @param elem    device element type; see reduceNorm.
     * @param offset  start this many ELEMENTS into the buffer's device side.
     * @param cols / row_stride  interior strided domain (0/0 = contiguous).
     * @return        the stats over this domain.
     */
    Reduce::Stats reduceStats( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0,
                               Type::uint32 cols = 0, Type::uint32 row_stride = 0 );

    /**
     * @brief Whether this backend implements the fused stats reduction
     *        (reduceStats). The default is true; a backend without the stats
     *        kernel family overrides it false so the caller falls back to the
     *        separate reductions.
     */
    virtual bool supportsFusedStats() const {
        return true;
    }

    /**
     * @brief Gather a compact region/point/line from a full-grid device buffer.
     *
     * A point is `out_w = out_h = 1`; a row/column cut is a 1-wide region with
     * stride 1; a window may decimate with `sx`/`sy`.
     *
     * @param src_full  device address of the full-grid source (full_w x full_h).
     * @param dst       device address of the compact output (out_w*out_h elems).
     * @param elem      device element type.
     * @param full_w/full_h  source full-grid dimensions (row stride = full_w).
     * @param out_w/out_h    compact output dimensions.
     * @param x0/y0     global origin of the region.
     * @param sx/sy     global sample strides (1 = every element).
     */
    void gatherRegion( void* src_full, void* dst, DSL::VectorType elem,
                       Type::uint32 full_w, Type::uint32 full_h,
                       Type::uint32 out_w, Type::uint32 out_h,
                       Type::uint32 x0, Type::uint32 y0,
                       Type::uint32 sx = 1, Type::uint32 sy = 1,
                       StreamHandle stream = nullptr );

    /**
     * @brief Gather a whole tick's sample requests into one staging buffer and
     *        read them back with ONE device->host transfer (D-E1-2).
     *
     * The requests may name different matrices: each carries its own full-grid
     * source, and packGatherRequests() lays their compact outputs out
     * back-to-back in the dispatcher-owned staging buffer. One launch per
     * request, then one readback of the used prefix — so a tick's cost is
     * O(requests) launches and O(1) syncs, independent of how many trackers
     * share a matrix.
     *
     * Backend-neutral: the gather kernel is a DSL kernel and the readback goes
     * through Buffer::copyOut, so CUDA and Vulkan share this body exactly.
     *
     * @param requests  the regions to gather. Offsets are assigned IN PLACE by
     *                  the planner, so callers need not pre-plan them and the
     *                  verb copies nothing; an invalid request (null source,
     *                  empty extent, out-of-bounds region) drops the WHOLE batch.
     * @param out_bytes receives the raw staging bytes, region by region in
     *                  request order at each request's dst_offset. Resized (not
     *                  appended) so a reused vector does not allocate per tick.
     */
    void gatherSamples( std::vector<GatherRequest>& requests, std::vector<std::uint8_t>& out_bytes );

    /**
     * @brief Plain element sum (no abs2 map), kept complex.
     * @param buffer  the device buffer to reduce.
     * @param count   number of ELEMENTS to reduce.
     * @param elem    device element type; see reduceNorm.
     * @param offset  start this many ELEMENTS into the buffer's device side.
     * @param cols / row_stride  interior strided domain (0/0 = contiguous).
     * @return        the sum of the elements.
     */
    Type::complex reduceSum( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0,
                             Type::uint32 cols = 0, Type::uint32 row_stride = 0 );
    /** @} */

    /**
     * @brief Gather the per-subgrid buffers into one contiguous full-grid buffer.
     *
     * @param full_grid     destination whole-grid buffer.
     * @param subgrid_ptrs  device array of per-subgrid base pointers (void**),
     *                      not a host array.
     * @param elem          device element type; selects the DSL kernel and the
     *                      element size.
     * @param geometry      the MATRIX's own layout, which may differ from the
     *                      solver's (e.g. the 1x1 / halo-0 fft display matrices)
     *                      — pass the matrix's geometry, never the solver's.
     * @param stream        the submission context: the default (none) for an
     *                      eager transfer, or the recorded-plan stream to make
     *                      the transfer part of the plan. A StreamHandle rather
     *                      than Type::stream_t so this header stays
     *                      host-compiler safe; a cudaStream_t converts to it
     *                      implicitly at the nvcc-side call sites.
     */
    virtual void haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                 const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) = 0;

    /**
     * @brief Scatter one contiguous full-grid buffer back into the per-subgrid
     *        buffers, filling their halo rings.
     *
     * The inverse of haloToFullGrid; every parameter carries the same meaning and
     * the same obligations (notably: @p geometry is the matrix's own layout).
     *
     * @param full_grid     source whole-grid buffer.
     * @param subgrid_ptrs  device array of per-subgrid base pointers (void**).
     * @param elem          device element type; selects the DSL kernel.
     * @param geometry      the MATRIX's layout, not the solver's.
     * @param stream        default (none) or the recorded-plan stream.
     */
    virtual void fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                  const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) = 0;

    /**
     * @name Templated RK step verbs
     * Called from the solverSequence content — i.e. while the plan records, once
     * per subgrid. Backend-neutral: the bodies build the matrix bindings and end
     * in kernels().launch(). DEFINED in include/backend/dispatcher_steps.hpp
     * (nvcc-only: they need solver/solver.hpp + MatrixContainer), so an iterator
     * that calls them must include that header.
     *
     * The Weights pack is a Butcher tableau ROW, positional from K1: weight `n`
     * multiplies `K[n+1]`. To apply a weight to a later stage, PAD WITH LEADING
     * ZEROS — `<3, 0.0, 0.0, 1.0>`, not `<3, 1.0>`. This costs nothing: zero
     * weights are dropped at codegen, so the emitted kernel loads exactly the
     * stages it needs. `sizeof...(Weights) <= Index` is static_asserted.
     * @{
     */

    /**
     * @brief Evaluate the right-hand side into the K stage matrix for stage
     *        @p Index, over every declared state component.
     *
     * The verb iterates the ordered declared state list
     * (`MatrixContainer::components()`) and binds each component's `in(<name>)`
     * to its current or buffer storage and `out(<name>)` to its k-stage.
     *
     * @tparam Index  the stage number. Must satisfy `Index <= halo_size_` —
     *                enforced by currentHaloFor(), which derives this stage's
     *                halo ring count from it.
     * @param w       the stage abscissa (the tableau's `c` entry): the time
     *                offset `t + w*dt` at which the derivative is evaluated. It
     *                is baked into the kernel per stage, so distinct `w` values
     *                mean distinct compiled kernels.
     * @param input_role  which side of every component's current<->buffer pair
     *                the stage reads: `Current` for the first stage, `Buffer`
     *                for the stages that read the accumulated RK buffer state.
     */
    template <Type::uint32 Index>
    void calculateK( Type::real w, BufferRole input_role );

    /**
     * @brief The `sum_to_input` stage update: write the weighted stage sum into
     *        the RK buffer state that the next calculateK reads.
     *
     * @tparam Index    the stage being prepared; bounds the weight pack and
     *                  selects the halo ring count.
     * @param weights   the tableau row, positional from K1 (see the group note
     *                  on zero-padding). Runtime data now: the coefficients are
     *                  owned once by the iterator's RKTableau and handed in.
     */
    template <Type::uint32 Index>
    void intermediateSumK( const std::vector<double>& weights );

    /**
     * @brief The `add_to_input` stage update: accumulate the weighted stage sum
     *        into the current state, completing the step.
     *
     * @tparam Index    the final stage index; bounds the weight pack and selects
     *                  the halo ring count. The result lands on the bare
     *                  interior, so `Index` is normally the full `halo_size_`.
     * @param weights   the tableau row, positional from K1 (see the group note).
     */
    template <Type::uint32 Index>
    void finalSumK( const std::vector<double>& weights );

    /**
     * @brief Accumulate the embedded-pair error estimate used by the adaptive
     *        step-size controller (Solver::adaptTimeStep).
     *
     * @param weights   the DIFFERENCE of the two tableau rows, positional from
     *                  K1 like the other verbs.
     */
    void errorK( const std::vector<double>& weights );

    /**
     * @brief Execute a fixed-step plan as ONE fused tiled kernel for the current
     *        subgrid (D1 subplan 08).
     *
     * Binds the component step buffers as the kernel's stable input snapshot and
     * the current state as its output, first capturing a per-component copy of
     * the state into those buffers (the emitted `in_<c>`/`out_<c>` pair must not
     * alias: tiled blocks overlap by the halo and would race). Everything lands
     * in the recorded plan in order, so replay stays correct.
     *
     * Fixed-step only: the fused emitter rejects an adaptive plan. The tile is
     * chosen once by KernelRuntime::chooseFusedTile() and cached.
     *
     * @param plan  the generated FIXED-step sequence to inline.
     * @return      false when no fused variant fits the shared-memory budget; the
     *              caller must fall back to the sequential path.
     */
    bool launchFusedRK( const StepPlan& plan );

    /**
     * @brief Record the fused-RK interior tile the launch-shape tuner chose
     *        (D1 subplan 09).
     *
     * Pre-seeds `fused_tile_c_/r_`, so launchFusedRK() skips its own fit probe
     * and uses the measured winner directly. A non-positive tile clears the
     * choice (the probe runs again).
     */
    void setFusedTile( int tile_c, int tile_r ) {
        fused_tile_c_ = tile_c;
        fused_tile_r_ = tile_r;
        if ( tile_c >= 1 && tile_r >= 1 ) fused_unavailable_ = false;
    }
    /** @return the current fused-RK interior tile width (`-1` = not probed, `0` = none fits). */
    int fusedTileC() const {
        return fused_tile_c_;
    }
    /** @return the current fused-RK interior tile height (`-1` = not probed, `0` = none fits). */
    int fusedTileR() const {
        return fused_tile_r_;
    }
    /** @} */

    /**
     * @brief Standalone halo synchronization on an explicit stream.
     *
     * Exchanges the halo rings between neighbouring subgrids. Unlike the step
     * verbs this is also used during initialization and after a host->device
     * restore, i.e. OUTSIDE any recorded plan — which is why the stream is an
     * explicit parameter here. Defined in dispatcher_steps.hpp.
     *
     * @param stream    the submission context; the default (none) for an eager
     *                  sync, or the recorded-plan stream to capture it into the
     *                  plan.
     * @param subgrids  device array of per-subgrid base pointers.
     * @param elem      the DEVICE element type of those subgrid buffers; its
     *                  family (real/complex) selects the DSL kernel source.
     */
    void synchronizeHalos( StreamHandle stream, void** subgrids, DSL::VectorType elem );

   protected:
    /**
     * @brief Shared implementation of haloToFullGrid / fullGridToHalos.
     *
     * Both directions are one DSL kernel launch whose geometry is the MATRIX's
     * own layout, with nothing backend-specific in it; the two public verbs are
     * thin wrappers that pick the family.
     *
     * @param family        which halo kernel family to launch — this is what
     *                      selects the direction.
     * @param full_grid     the whole-grid buffer (source or destination).
     * @param subgrid_ptrs  device array of per-subgrid base pointers.
     * @param elem          device element type.
     * @param geometry      the matrix's layout, not the solver's.
     * @param stream        default (none) or the recorded-plan stream.
     */
    void launchHaloGridTransfer( KernelRuntime::Family family, void* full_grid, void* subgrid_ptrs,
                                 DSL::VectorType elem, const HaloTransferGeometry& geometry, StreamHandle stream );

    /**
     * @brief Shared implementation of the three reduction verbs.
     *
     * Launches the plan's two passes on the default submission context (eager,
     * not recorded into the plan — reductions are host-serialized and their
     * results are read back immediately), leaving the partials in the reduce
     * scratch buffer for the caller to decode.
     *
     * @param plan   from Reduce::makePlan: families, launch shapes, block count.
     * @param base   device address of the first element to reduce.
     * @param count  number of elements to reduce.
     */
    void runReducePasses( const Reduce::Plan& plan, void* base, Type::uint32 count );

    /**
     * @brief Ensure the reduction scratch buffer is at least @p bytes large.
     *
     * Allocated through getBuffer(PersistentDevice), so the partials belong to
     * the active backend like every other buffer. Grown on demand, never
     * shrunk; one dispatcher per solver thread and reductions are
     * host-serialized, so no synchronization is needed here.
     */
    void ensureReduceScratch( size_t bytes );

    /**
     * @brief Ensure the batched-gather staging buffer is at least @p bytes large.
     *
     * Allocated through getBuffer(PersistentDevice), so the staging belongs to
     * the active backend like every other buffer. Grown on demand, never shrunk;
     * one dispatcher per solver thread and gathers are host-serialized, so no
     * synchronization is needed here.
     */
    void ensureGatherStaging( size_t bytes );

    /**
     * @name Plan primitives: the backend seam of solverSequence
     * Protected on purpose — the recording protocol is sealed. Callers get
     * solverSequence() and timeBatched(), not the individual steps, so no code
     * outside the Dispatcher can leave a half-recorded plan behind.
     * @{
     */

    /**
     * @brief Open a recording context and start capturing kernel submissions.
     *
     * CUDA: create the plan stream, kernels().beginCapture(),
     * cudaStreamBeginCapture, plus the "Capturing CUDA Graph" note (suppressed
     * when planRecordQuiet()).
     */
    virtual void beginPlanRecord() = 0;

    /**
     * @brief Close the recording, instantiate the executable plan and clear the
     *        dirty flag.
     *
     * CUDA: cudaStreamEndCapture, endCapture, cudaGraphInstantiate, node count
     * plus the "CUDA Graph created with N nodes" note (suppressed when
     * planRecordQuiet()).
     */
    virtual void endPlanRecord() = 0;

    /** @brief Submit the recorded plan. CUDA: cudaGraphLaunch. */
    virtual void replayPlan() = 0;

    /**
     * @brief Destroy the recorded plan and its resources.
     *
     * Always leaves a safe state: the next solverSequence simply records afresh.
     */
    virtual void teardownPlan() = 0;

    /**
     * @brief The submission context the recorded plan uses.
     *
     * Passed to the step verbs' launches so their kernels land in the plan.
     * @return null when nothing is being recorded.
     */
    virtual StreamHandle planStream() = 0;

    /** @return true once a plan has been recorded and is replayable. */
    virtual bool planRecorded() const = 0;
    /** @} */

    /**
     * @brief Whether to suppress the "Capturing CUDA Graph" / "CUDA Graph created
     *        with N nodes" notes around a recording.
     *
     * Those notes are worth printing once, when the solver records the plan it
     * will run for the rest of the simulation. They are noise when a recording is
     * an implementation detail of a measurement: timeBatched() records and tears
     * down one plan PER TIMED KERNEL, and the autotuner calls it three times per
     * candidate across a whole sweep, which without this would bury the tuning
     * report under a few hundred lines about graph capture.
     */
    bool planRecordQuiet() const {
        return plan_record_quiet_;
    }

   public:
    /**
     * @brief Block until every submission made so far has completed.
     *
     * PUBLIC, unlike the plan verbs above: it is not part of the recording
     * protocol but a general capability any caller that times a BATCH of launches
     * needs — the bandwidth probe submits many copies and takes one wall-clock
     * reading around them, which only means anything once the device is known to
     * be idle. On CUDA a device sync; on Vulkan a queue wait.
     */
    virtual void synchronizeDevice() = 0;

    /**
     * @brief Time one kernel launch by batching it.
     *
     * See backend/kernel_timing.hpp for the protocol and why it is the only
     * timing path in PHOENIX — the autotuner, the bandwidth probe and the
     * isolated kernel benchmark all come through here. Do not add a second one.
     *
     * A NON-VIRTUAL member rather than a free function because it drives the plan
     * verbs above, which are protected: the recording protocol stays sealed and
     * callers get the one capability they actually want. There is nothing
     * backend-specific left in the body — that is the point.
     *
     * Tears down any recorded plan on BOTH entry and exit, so it neither clobbers
     * a live plan nor leaves its own behind; the next solverSequence simply
     * records afresh. Always a safe state, and free at the points this runs today
     * (autotune and the bandwidth probe precede the solver's first recording; the
     * isolated kernel benchmark never runs the loop at all).
     *
     * @param record   performs a SINGLE launch onto the submission context it is
     *                 handed — which is planStream() while the batch records, and
     *                 nullptr during the prepare/warm-up passes. It must honour
     *                 that handle rather than capturing a stream of its own.
     * @param options  batch/warm-up/repetition counts and the cold-cache options;
     *                 see KernelTiming::Options.
     * @return         the timing sample derived from the batch.
     */
    KernelTiming::Sample timeBatched( const std::function<void( StreamHandle )>& record,
                                      const KernelTiming::Options& options );

    /**
     * @name Per-kernel timing
     * Timestamps are written INTO the execution plan, not around it. That is the
     * whole point: on CUDA a `cudaEventRecord` issued during stream capture
     * becomes an event-record node, so every graph replay re-timestamps itself for
     * free and benchmarking does not have to bypass the graph. Vulkan does the
     * same with `vkCmdWriteTimestamp2` into a query pool recorded in the plan
     * command buffer.
     *
     * Each replay OVERWRITES the timestamps, and reading them requires a device
     * sync, so the readback cadence is also the sampling rate (--benchmark every).
     * @{
     */

    /**
     * @brief Whether this backend can timestamp inside the plan.
     * @return false disables per-kernel timing entirely — deliberately, rather
     *         than reporting zeros that would read as real measurements.
     */
    virtual bool supportsTimestamps() const {
        return false;
    }

    /**
     * @brief Number of timestamp slots available.
     * @return the slot count. A kernel launch uses TWO (start and stop), so this
     *         bounds the launches per step that can be timed.
     */
    virtual unsigned timestampCapacity() const {
        return 0;
    }

    /**
     * @brief Write timestamp @p index into the plan's submission context.
     *
     * Called while the plan records. The stream is deliberately NOT a parameter:
     * it is planStream(), which belongs to the recording protocol and stays
     * protected — callers should not have to know the plan exists to ask for a
     * timing.
     *
     * @param index  the slot to write; must be below timestampCapacity().
     */
    virtual void recordTimestamp( unsigned index ) {
        (void)index;
    }

    /**
     * @brief Prepare the timestamp storage for a fresh recording.
     *
     * Vulkan needs its query pool reset from a command buffer; CUDA needs
     * nothing, hence the empty default.
     */
    virtual void resetTimestamps() {}

    /**
     * @brief Whether a recording is in progress (between beginPlanRecord() and
     *        endPlanRecord()).
     *
     * The timing needs this to keep two slot ranges apart: kernels captured into
     * the plan keep their slots for the plan's whole lifetime, while kernels
     * launched OUTSIDE it (the output path's halo gather, the FFT) are eager and
     * transient. Sharing one range let an eager launch overwrite the plan's slots,
     * which silently relabelled the plan's timings as the eager kernel's.
     */
    virtual bool planRecording() const {
        return false;
    }

    /**
     * @brief Read elapsed times for a range of timestamp pairs.
     *
     * @param first       index of the first PAIR to resolve. It exists so the
     *                    eager range can be read without walking the plan's 2048
     *                    reserved pairs, which would be thousands of failed
     *                    elapsed-time queries on every output step.
     * @param pair_count  how many pairs to resolve starting at @p first.
     * @param out_us      receives the microsecond values, indexed FROM 0 — not
     *                    from @p first.
     * @pre The caller must have synchronized the device; the values are otherwise
     *      not yet written.
     */
    virtual void resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) {
        (void)first;
        (void)pair_count;
        out_us.clear();
    }
    /** @} */

   protected:
    /** @brief Set only for the duration of timeBatched(); see planRecordQuiet(). */
    bool plan_record_quiet_ = false;

    /**
     * @brief The solver this dispatcher serves.
     *
     * Reachable directly from the nvcc-side
     * definitions (dispatcher_steps.hpp, source/backend/dispatcher.cpp); neutral
     * host-compiled code cannot include solver.hpp and goes through
     * solver/solver_access.hpp instead.
     */
    Solver& solver_;

    /**
     * @brief JIT kernel runtime: compiles + caches the DSL-generated
     *        physics/summation kernels and owns the per-(kernel, subgrid) launch
     *        argument lists.
     *
     * Constructed by the concrete backend's constructor.
     */
    std::unique_ptr<KernelRuntime> kernels_;

    /**
     * @brief The subgrid the sequence content is currently being recorded for.
     *
     * Valid only while that content runs; the step verbs read it to pick the
     * right per-subgrid argument list.
     */
    Type::uint32 current_subgrid_ = 0;

    /**
     * @brief How many fixed steps the recorded plan folds in (1 = un-batched).
     *
     * Set by the solver via setPlanBatchSteps() before solverSequence(); the
     * recording loops run the content once per subgrid per batched step so the
     * plan replays that many steps under one submission.
     */
    Type::uint32 plan_batch_steps_ = 1;

    /**
     * @brief The fused-RK interior tile chosen by the one-time fit probe.
     *
     * `-1` = not probed yet; `0` = no tile fits (fall back to sequential); `>0`
     * = the cached winner. Fixed for the run (the plan and geometry are), so it
     * is decided on the first launchFusedRK() and reused by every subgrid.
     */
    int fused_tile_c_ = -1;
    int fused_tile_r_ = -1;

    /**
     * @brief Set once the fused path is ruled out for this run (adaptive plan or
     * no tile fits). launchFusedRK() then returns false immediately, so the
     * caller's fallback (and its note) happens exactly once.
     */
    bool fused_unavailable_ = false;
    /** @brief Whether the no-fit note has been printed (guards the repeat). */
    bool fused_no_fit_noted_ = false;

    /**
     * @brief The named-parameter store.
     *
     * Lazily created by parameters(), with its Buffers
     * from getBuffer. Subclasses never touch it directly.
     */
    std::unique_ptr<DeviceArguments> params_;

    /**
     * @brief Reusable device scratch for the two-pass reduction partials.
     *
     * Grown on demand by ensureReduceScratch(). Owned by the base because the
     * reduction logic is neutral; a concrete backend only supplies the Buffer via
     * getBuffer(). On a backend whose Buffer holds a device reference (Vulkan),
     * a subclass destructor must reset this BEFORE tearing that device down.
     */
    std::unique_ptr<Buffer> reduce_scratch_;
    size_t reduce_scratch_bytes_ = 0; ///< size of reduce_scratch_ in bytes

    /**
     * @brief Reusable device scratch for the batched sample gather.
     *
     * Grown on demand by ensureGatherStaging(). Owned by the base because the
     * gather is neutral; a concrete backend only supplies the Buffer via
     * getBuffer(). As with reduce_scratch_, a subclass destructor must reset
     * this BEFORE tearing its device down.
     */
    std::unique_ptr<Buffer> gather_staging_;
    size_t gather_staging_bytes_ = 0; ///< size of gather_staging_ in bytes
    bool   gather_logged_        = false; ///< one-time "batched gather" note guard
};

} // namespace PHOENIX
