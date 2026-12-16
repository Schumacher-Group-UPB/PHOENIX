#pragma once

/**
 * @file dispatcher.hpp
 * @brief Backend-neutral execution dispatcher: the seam between the solver and CUDA or Vulkan.
 *
 * Host-compiler safe: nothing here may pull in thrust, cuda_fp16.h or solver/solver.hpp. The
 * RK step verbs and synchronizeHalos are declared here and defined out of class in
 * dispatcher_steps.hpp, so adding a step verb means touching both headers.
 */

#include <functional>
#include <map>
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
 * @param[in] halo_size [Type::uint32] Rings allocated around the interior.
 * @param[in] index [Type::uint32] Stage index, 1-based.
 * @param[in] verb [const char*] Name of the calling step verb, used in the error message.
 * @throws std::runtime_error when @p index exceeds @p halo_size.
 * @return [Type::uint32] `halo_size - index`, guaranteed not to have wrapped.
 * @note The K stages consume one ring each, so stage @p index computes on `halo_size - index`
 * rings and the final sum lands on the bare interior. Computed signed because `halo_size` is
 * unsigned: the subtraction would otherwise wrap to 2^32-1 and hand a nonsense launch geometry
 * to the kernel with no diagnostic.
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
 * @note The coarse verbs are plan-level, so there is no per-kernel virtual dispatch in the
 * hot path. Concrete backends implement the plan primitives and the factories and supply a
 * KernelRuntime; CUDA records a graph by stream capture, Vulkan records a command buffer.
 * Non-copyable: it owns the backend device, and everything in the Solver allocates from it.
 */
class Dispatcher {
   public:
    /**
     * @brief The per-iteration kernel sequence (the RK step content).
     * @note Invoked once per subgrid while the plan records and never on replay, so a step
     * action that must run every iteration cannot live here.
     */
    using SequenceContent = std::function<void()>;

    /**
     * @brief Constructs the dispatcher for @p solver, which must outlive it.
     * @param[in,out] solver [Solver&] Solver the dispatcher serves; stored by reference.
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
     * @return [Dispatcher&] Never returns; the operator is deleted.
     */
    Dispatcher& operator=( const Dispatcher& ) = delete;

    /**
     * @brief Records @p content as an execution plan and submits it, or replays the plan.
     * Async JIT results are installed before the record/replay decision and outside any capture, so
     * the argument-list purge they perform is legal. A re-record walks the verb sequence three times:
     * a prefetch sweep that enqueues every first-use variant, a blocking wait on the compile pool,
     * then a prepare pass that allocates outside the capture. Recording does not execute, so a freshly
     * recorded plan is replayed at the end; that also means the plan kernels' scalars must be synced
     * first, since a replay skips launch() and a per-step change would otherwise never arrive.
     * @param[in] content [const SequenceContent&] The step body; see SequenceContent for when it runs.
     * @note A re-record tears down the previous plan and re-runs @p content once per subgrid,
     * so raise the dirty flag on real parameter changes only, never once per iteration.
     * Costs O(1) virtual dispatch per iteration.
     * @note A static halo (single subgrid with `zero` on both axes) is filled once during
     * initialization and is skipped here on purpose — re-exchanging it was the most expensive kernel
     * of such a step.
     */
    void solverSequence( const SequenceContent& content );

    /**
     * @brief Sets how many fixed steps the next recorded plan folds in.
     * @param[in] k [Type::uint32] Number of fixed steps folded into one recorded plan; must be at least 1.
     * @note @p content then runs once per subgrid per batched step, with
     * `solver_.batch_index_` set so the envelope bindings select that step's amplitudes, and
     * one submission advances @p k steps. The solver forces a re-record when k changes.
     */
    void setPlanBatchSteps( Type::uint32 k ) {
        plan_batch_steps_ = k < 1 ? 1 : k;
    }
    /**
     * @brief Selects the refinement level and substep the following step verbs record for.
     * @param[in] level [int] Refinement level; 0 is the base grid.
     * @param[in] substep [Type::uint32] Index of the step among the level's steps of the superstep; it selects the scalar slot of every launch.
     * @note Called by Solver::recordSuperstep() and by setup code that launches level kernels eagerly; the
     * default arguments restore the base level.
     */
    void setRecordingLevel( int level, Type::uint32 substep = 0 ) {
        current_level_ = level;
        current_substep_ = substep;
    }
    /**
     * @brief The refinement level the step verbs currently record for.
     * @return [int] The level; 0 is the base grid.
     */
    int currentLevel() const {
        return current_level_;
    }

    /**
     * @brief The batch length the current plan was recorded with.
     * @return [Type::uint32] Batch length, 1 when un-batched.
     */
    Type::uint32 planBatchSteps() const {
        return plan_batch_steps_;
    }

    /**
     * @brief Whether the newest state of a level's components is in their step buffer rather than in `current`, at this point of the plan being recorded.
     * @param[in] level [int] Refinement level; 0 is the base grid.
     * @return [bool] true after a fused step that wrote the step buffer (the ping-pong of launchFusedRK()); false before the first step, after a snapshot step, after an even run of steps, and for a level that never ran fused.
     * @note The transfers of the refinement zones read and write the level states in the middle of a superstep, so they ask this to pick the buffer.
     */
    bool newestStateInBuffer( int level ) const {
        return std::size_t( level ) < fused_levels_.size() && fused_levels_[std::size_t( level )].state_in_buffer;
    }

    /**
     * @brief Forgets the fused-path state of every refined level: tile choice, availability and ping-pong position.
     * @note Called when the refined levels are replaced (Solver::setZones()), because the new atlases have their own geometry; the new levels probe their tile again on their first fused step.
     * The base level keeps its tile and availability, and its ping-pong position is cleared (outside a plan every state is in `current`).
     */
    void resetRefinedLevels() {
        fused_levels_.resize( 1 );
        fused_levels_[0].state_in_buffer = false;
    }

    /**
     * @brief Marks the recorded plan stale so the next solverSequence re-records.
     * @note Used by live reconfiguration (backend migration, GUI edits that change launch
     * geometry). Must be called on the solver thread under ScopedSolverPause, like every other
     * plan re-record.
     */
    virtual void invalidate() = 0;

    /**
     * @brief Creates a backend memory handle for the matrices' per-subgrid allocations.
     * @param[in] bytes [size_t] Size of the allocation in bytes.
     * @param[in] flags [BufferPersistence] Which sides (host, device) keep their contents across syncs.
     * @param[in] name [const std::string&] Label used in diagnostics.
     * @return [std::unique_ptr<Buffer>] Backend buffer, owned by the caller.
     * @note At least one persistence flag must be set, which the factory enforces; a
     * non-persistent side is freed after the corresponding transfer, which is how a headless
     * run avoids host mirrors.
     */
    virtual std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) = 0;

    /**
     * @brief Creates a backend device-FFT handle.
     * @return [std::unique_ptr<Compute::Device::FFT>] An owning handle; the backend owns the plan cache (cuFFT or VkFFT) and the Solver
     * keeps exactly one for SSFM and the FFT filter.
     */
    virtual std::unique_ptr<Compute::Device::FFT> getFFT() = 0;

    /**
     * @brief Launches one kernel as an action of the step sequence.
     * For iterators whose body is not a Runge-Kutta stage, so they have no step verb of their own: the
     * launch lands in the recording plan while one records, and runs eagerly otherwise.
     * @param[in] key [const KernelRuntime::Key&] Kernel variant to launch.
     * @param[in] matrices [const KernelRuntime::MatrixBindings&] Matrix bindings of the launch.
     * @param[in] subgrid [Type::uint32] Subgrid whose argument list is used.
     * @param[in] shape [LaunchShape] Launch geometry.
     * @param[in] label [const char*] Name under which the launch is timed and costed.
     */
    void launchInPlan( const KernelRuntime::Key& key, const KernelRuntime::MatrixBindings& matrices, Type::uint32 subgrid,
                       LaunchShape shape, const char* label );

    /**
     * @brief Runs a 2-D device FFT as one action of the step sequence.
     * Takes the same three-pass path as a kernel launch: the prefetch sweep skips it, the prepare pass
     * only builds the plan (allocation is illegal inside a recording), and the recording or an eager
     * call transforms, enqueued into the plan stream when one is recording.
     * @param[in,out] fft [Compute::Device::FFT&] The backend FFT, normally Solver's.
     * @param[in,out] in [void*] Device input buffer of `n0 * n1` complex samples.
     * @param[in,out] out [void*] Device output buffer of the same size; may equal @p in.
     * @param[in] n0 [Type::uint32] Extent of the slow (row) dimension.
     * @param[in] n1 [Type::uint32] Extent of the fast (column) dimension.
     * @param[in] dir [Compute::Device::FFT::Direction] Transform direction.
     */
    void transformFFT( Compute::Device::FFT& fft, void* in, void* out, Type::uint32 n0, Type::uint32 n1,
                       Compute::Device::FFT::Direction dir );

    /**
     * @brief Creates the backend's launch-shape autotuner.
     * @return [std::unique_ptr<Autotuner>] The autotuner, or null meaning this backend cannot tune yet — callers must treat
     * null as a skip, since tuning is best-effort and never needed for correctness.
     * @note Pure because a default body would need `std::unique_ptr<Autotuner>` to destroy an
     * incomplete type here.
     */
    virtual std::unique_ptr<Autotuner> makeAutotuner() = 0;

    /**
     * @brief Static `groupshared` bytes one fused-RK block may request on this backend.
     * @return [long long] Budget in bytes.
     * @note The limit is device-specific, so the tile fit check is per backend rather than the
     * emitter's 48 KiB default, which is also CUDA's static limit without the dynamic opt-in.
     */
    virtual long long fusedSharedMemoryBudget() const {
        return 48ll * 1024;
    }

    /**
     * @brief Streaming-multiprocessor count of the running device, or 0 when unknown.
     * @return [int] Multiprocessor count, or 0 when unknown.
     * @note Used by the fused tile probe to avoid a tile so large that most SMs idle; 0 means
     * "no occupancy constraint" and is a valid answer.
     */
    virtual int deviceMultiprocessorCount() const {
        return 0;
    }

    /**
     * @brief Creates a backend device-RNG handle for the stochastic noise.
     * @return [std::unique_ptr<Compute::Device::RNG>] Owning pointer to the RNG.
     * @note The default engine is counter-based Philox, a pure DSL kernel, so a given seed
     * yields the same stream on every backend; a backend may also expose a native engine
     * (cuRAND) selected through `--rngEngine`.
     */
    virtual std::unique_ptr<Compute::Device::RNG> getRNG() = 0;

    /**
     * @brief The JIT kernel runtime every step verb launches through.
     * @return [KernelRuntime&] The dispatcher's kernel runtime.
     */
    KernelRuntime& kernels() {
        return *kernels_;
    }
    /**
     * @brief Alternate spelling of kernels(), for callers that say `dispatcher().jit()`.
     * @return [KernelRuntime&] The same runtime as kernels().
     */
    KernelRuntime& jit() {
        return *kernels_;
    }

    /**
     * @name Named-parameter model
     * DeviceArguments: per-type device vectors plus a name map, backend-neutral. Kernels read
     * values through pointer indirection, so a value change needs no plan re-record — only a
     * launch-geometry change does.
     * @{
     */

    /**
     * @brief The parameter store, lazily created; the reference is stable for the dispatcher's life.
     * Creation allocates Buffers, so it must happen outside a CUDA-graph capture; a per-step change
     * reaches the device only at the next syncToDevice().
     * @return [DeviceArguments&] The parameter store.
     */
    DeviceArguments& parameters();

    /**
     * @brief Registers a parameter and returns its index within the element type's vector.
     * @param[in] name [const std::string&] Unique parameter name.
     * @param[in] type [DSL::VectorType] DSL vector type the parameter lives in.
     * @param[in] value [double] Initial real value; defaults to 0.
     * @return [DeviceArguments::Index] The index within @p type's vector, i.e. the `[index]` the emitted kernel loads.
     */
    DeviceArguments::Index createParameter( const std::string& name, DSL::VectorType type, double value = 0.0 );

    /**
     * @brief Updates a parameter's host value; the device copy follows at the next sync.
     * @param[in] name [const std::string&] Existing parameter name.
     * @param[in] value [double] New real value; the imaginary part of a complex parameter is zeroed.
     * @throws std::out_of_range when @p name was never created.
     */
    void setParameter( const std::string& name, double value );

    /**
     * @brief Reads a parameter's host value, throwing when the store is still empty.
     * @param[in] name [const std::string&] Existing parameter name.
     * @throws std::out_of_range when the store is empty or @p name was never created.
     * @return [double] Host value; the real part for a complex parameter.
     */
    double getParameter( const std::string& name ) const;
    /**
     * @}
     */

    /**
     * @name Reduction verbs
     * Deterministic two-pass block reductions, run on the backend's default stream so they
     * stay ordered with the recorded plan without an extra sync.
     * @{
     */

    /**
     * @brief Norm of a strided range as a real, decoded from the real partials.
     * @param[in,out] buffer [Buffer&] Device buffer holding the data; may be larger than the reduced range.
     * @param[in] count [Type::uint32] Number of elements to reduce.
     * @param[in] elem [DSL::VectorType] Element type stored in @p buffer.
     * @param[in] offset [Type::uint32] Start this many elements into the device side, which is how a matrix
     * reduces one subgrid out of its packed buffer.
     * @param[in] cols [Type::uint32] Interior of a strided domain (0/0 = contiguous); together they
     * skip halo padding, so each cell is counted exactly once.
     * @param[in] row_stride [Type::uint32] Interior of a strided domain (0/0 = contiguous); together they
     * skip halo padding, so each cell is counted exactly once.
     * @param[in] regions [Type::uint32] Number of equally sized regions to reduce; each is reduced by its own
     * two-pass launch pair and all are read back together, so a matrix with several subgrids pays one
     * device sync, not one per subgrid. The per-region results are combined on the host in region order.
     * @param[in] region_stride [Type::uint32] Element distance between the starts of consecutive regions.
     * @return [Type::real] The norm as a real, summed over the regions in order.
     * @note Non-virtual: the plan, both launches and the readback are backend-neutral, and the
     * scratch partials come from getBuffer(), so a backend supplies nothing reduction-specific.
     */
    Type::real reduceNorm( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0,
                           Type::uint32 cols = 0, Type::uint32 row_stride = 0,
                           Type::uint32 regions = 1, Type::uint32 region_stride = 0 );

    /**
     * @brief Minimum and maximum of the selected map over @p count elements.
     * @param[in,out] buffer [Buffer&] Device buffer holding the data.
     * @param[in] count [Type::uint32] Number of elements to reduce.
     * @param[in] elem [DSL::VectorType] Element type stored in @p buffer.
     * @param[in] offset [Type::uint32] Element offset into the device side.
     * @param[in] cols [Type::uint32] Interior width of a strided domain; 0 for contiguous.
     * @param[in] row_stride [Type::uint32] Padded row length of a strided domain; 0 for contiguous.
     * @param[in] map [KernelRuntime::ReduceMap] Abs2 (default), Abs, Re or Im; Sum is not meaningful here and falls back to Abs2.
     * @param[in] regions [Type::uint32] Number of equally sized regions to reduce; each is reduced by its own
     * two-pass launch pair and all are read back together, so a matrix with several subgrids pays one
     * device sync, not one per subgrid. The per-region results are combined on the host in region order.
     * @param[in] region_stride [Type::uint32] Element distance between the starts of consecutive regions.
     * @return [std::pair<Type::real, Type::real>] {min, max} of the mapped scalar, both real. The other parameters match reduceNorm().
     */
    std::pair<Type::real, Type::real> reduceExtrema( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0,
                                                     Type::uint32 cols = 0, Type::uint32 row_stride = 0,
                                                     KernelRuntime::ReduceMap map = KernelRuntime::ReduceMap::Abs2,
                                                     Type::uint32 regions = 1, Type::uint32 region_stride = 0 );

    /**
     * @brief Absolute sum of a strided range as a real.
     * @param[in,out] buffer [Buffer&] Device buffer holding the data.
     * @param[in] count [Type::uint32] Number of elements to reduce.
     * @param[in] elem [DSL::VectorType] Element type stored in @p buffer.
     * @param[in] offset [Type::uint32] Element offset into the device side.
     * @param[in] cols [Type::uint32] Interior width of a strided domain; 0 for contiguous.
     * @param[in] row_stride [Type::uint32] Padded row length of a strided domain; 0 for contiguous.
     * @param[in] regions [Type::uint32] Number of equally sized regions to reduce; each is reduced by its own
     * two-pass launch pair and all are read back together, so a matrix with several subgrids pays one
     * device sync, not one per subgrid. The per-region results are combined on the host in region order.
     * @param[in] region_stride [Type::uint32] Element distance between the starts of consecutive regions.
     * @return [Type::real] The sum as a real; the parameters match reduceNorm().
     */
    Type::real reduceAbs( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0,
                          Type::uint32 cols = 0, Type::uint32 row_stride = 0,
                          Type::uint32 regions = 1, Type::uint32 region_stride = 0 );

    /**
     * @brief The fused per-matrix stats set in one reduction and one readback.
     * The pass-2 outputs are consecutive reals in Reduce::kStatsChannelCount order, so the decode is a
     * fixed offset per channel and never a second device sync.
     * @param[in,out] buffer [Buffer&] Device buffer holding the data.
     * @param[in] count [Type::uint32] Number of elements to reduce.
     * @param[in] elem [DSL::VectorType] Element type stored in @p buffer.
     * @param[in] offset [Type::uint32] Element offset into the device side.
     * @param[in] cols [Type::uint32] Interior width of a strided domain; 0 for contiguous.
     * @param[in] row_stride [Type::uint32] Padded row length of a strided domain; 0 for contiguous.
     * @param[in] regions [Type::uint32] Number of equally sized regions to reduce; each is reduced by its own
     * two-pass launch pair and all are read back together, so a matrix with several subgrids pays one
     * device sync, not one per subgrid. The per-region results are combined on the host in region order.
     * @param[in] region_stride [Type::uint32] Element distance between the starts of consecutive regions.
     * @return [Reduce::Stats] {abs2 min/max, Re min/max, Im min/max, sum|z|}; the parameters match reduceNorm().
     * @note Callers that cannot rely on the fused family should gate on supportsFusedStats().
     */
    Reduce::Stats reduceStats( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0,
                               Type::uint32 cols = 0, Type::uint32 row_stride = 0,
                               Type::uint32 regions = 1, Type::uint32 region_stride = 0 );

    /**
     * @brief Whether this backend implements the fused stats reduction.
     * @return [bool] true when reduceStats() is available.
     * @note A backend without the stats kernel family overrides it false so the caller falls
     * back to the separate reductions.
     */
    virtual bool supportsFusedStats() const {
        return true;
    }

    /**
     * @name Adaptive error estimate
     * The step-size controller needs the relative RMS error `sqrt(sum|e|^2 / sum|psi|^2)`. Both sums are
     * reduced on the device inside the recorded attempt, so one replay plus one readback replaces a
     * reduction and a device sync per sum, and the accept/reject decision itself stays on the host.
     * @{
     */

    /**
     * @brief Records the two squared sums into the plan: |candidate|^2 for every component that counts toward
     * the error, and the accumulated `rk_error`.
     * @note A step verb: call it from the sequence content after the plan's stages. Only the last
     * subgrid's call records anything, because each reduction spans every subgrid of its matrix.
     * The results land in a scratch buffer of their own, never the shared reduction scratch, so a
     * later reduction that grows that one cannot free memory the recorded plan still addresses.
     * Defined in dispatcher_steps.hpp.
     */
    void reduceErrorNorms();

    /**
     * @brief Reads back the sums recorded by reduceErrorNorms() with one device sync.
     * @return [std::pair<Type::real, Type::real>] {sum over components of |candidate|^2, sum of rk_error}; each is
     * summed over subgrids and then over components in order, exactly as the separate reductions did.
     * @pre The plan that recorded reduceErrorNorms() has run.
     */
    std::pair<Type::real, Type::real> fetchErrorNorms();

    /**
     * @brief Makes the accepted candidate the current state, with the same result as swapping each component's `current` and `buffer`.
     * @note Copies rather than swaps pointers: a recorded plan addresses its buffers by device
     * address, so the two roles must keep their storage. Where the ghost ring of a single subgrid
     * is derived from the interior at the head of each attempt (an absorbing boundary), the step
     * buffer's ring depends on what the buffer holds, so the previous state is moved into it through
     * the K stage storage; elsewhere the buffer is overwritten at once and one copy suffices.
     * Launched eagerly, after the replay. Defined in dispatcher_steps.hpp.
     */
    void commitCandidate();
    /**
     * @}
     */

    /**
     * @brief Gathers a compact region, point or line out of a full-grid device buffer.
     * @param[in,out] src_full [void*] Device address of the full-grid source.
     * @param[in,out] dst [void*] Device address of the compact output, laid out out_w by out_h.
     * @param[in] elem [DSL::VectorType] Element type of both buffers.
     * @param[in] full_w [Type::uint32] Source full-grid width in elements (row stride).
     * @param[in] full_h [Type::uint32] Source full-grid height in elements.
     * @param[in] out_w [Type::uint32] Output width in samples.
     * @param[in] out_h [Type::uint32] Output height in samples.
     * @param[in] x0 [Type::uint32] Global source x index of the first sample.
     * @param[in] y0 [Type::uint32] Global source y index of the first sample.
     * @param[in] sx [Type::uint32] Sample stride along x; 1 for contiguous.
     * @param[in] sy [Type::uint32] Sample stride along y; 1 for contiguous.
     * @param[in] stream [StreamHandle] Stream the gather is enqueued on.
     * @note A point is `out_w = out_h = 1`; a row or column cut is a 1-wide region with
     * stride 1; a window may decimate with @p sx / @p sy. @p sx / @p sy are global sample
     * strides and the coordinates are global source indices.
     */
    void gatherRegion( void* src_full, void* dst, DSL::VectorType elem,
                       Type::uint32 full_w, Type::uint32 full_h,
                       Type::uint32 out_w, Type::uint32 out_h,
                       Type::uint32 x0, Type::uint32 y0,
                       Type::uint32 sx = 1, Type::uint32 sy = 1,
                       StreamHandle stream = nullptr );

    /**
     * @brief Gathers a whole tick's sample requests into one staging buffer with one readback.
     * Offsets are re-planned rather than trusted: a batch is only meaningful when every region is
     * valid, so a bad GUI coordinate drops it whole instead of reading out of bounds. The single
     * blocking copyOut is ordered after every gather because both use the backend's default context,
     * which is what makes a batch cost one wait rather than one per region.
     * @param[in,out] requests [std::vector<GatherRequest>&] The regions; offsets are assigned in place by packGatherRequests(), and an
     * invalid request drops the whole batch.
     * @param[in,out] out_bytes [std::vector<std::uint8_t>&] Receives the raw staging bytes, region by region in request order. Resized
     * rather than appended, so a reused vector does not allocate per tick.
     * @note Requests may name different matrices, so a tick costs O(requests) launches and one
     * sync however many trackers share a matrix.
     */
    void gatherSamples( std::vector<GatherRequest>& requests, std::vector<std::uint8_t>& out_bytes );

    /**
     * @brief Plain element sum, with no abs2 map and the complex value kept.
     * @param[in,out] buffer [Buffer&] Device buffer holding the data.
     * @param[in] count [Type::uint32] Number of elements to sum.
     * @param[in] elem [DSL::VectorType] Element type stored in @p buffer.
     * @param[in] offset [Type::uint32] Element offset into the device side.
     * @param[in] cols [Type::uint32] Interior width of a strided domain; 0 for contiguous.
     * @param[in] row_stride [Type::uint32] Padded row length of a strided domain; 0 for contiguous.
     * @param[in] regions [Type::uint32] Number of equally sized regions to reduce; each is reduced by its own
     * two-pass launch pair and all are read back together, so a matrix with several subgrids pays one
     * device sync, not one per subgrid. The per-region results are combined on the host in region order.
     * @param[in] region_stride [Type::uint32] Element distance between the starts of consecutive regions.
     * @return [Type::complex] The sum of the elements; the parameters match reduceNorm().
     */
    Type::complex reduceSum( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0,
                             Type::uint32 cols = 0, Type::uint32 row_stride = 0,
                             Type::uint32 regions = 1, Type::uint32 region_stride = 0 );
    /**
     * @}
     */

    /**
     * @brief Gathers the per-subgrid buffers into one contiguous full-grid buffer.
     * @param[in,out] full_grid [void*] Device address of the full-grid destination.
     * @param[in,out] subgrid_ptrs [void*] A device array of per-subgrid base pointers, not a host array.
     * @param[in] elem [DSL::VectorType] Element type of the matrix.
     * @param[in] geometry [const HaloTransferGeometry&] The matrix's own layout, which may differ from the solver's (the 1x1
     * halo-0 FFT display matrices); pass the matrix's geometry, never the solver's.
     * @param[in] stream [StreamHandle] None for an eager transfer, or the recorded-plan stream to make the
     * transfer part of the plan.
     */
    virtual void haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                 const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) = 0;

    /**
     * @brief Scatters one contiguous full-grid buffer back into the per-subgrid buffers, filling
     * their halo rings.
     * @param[in,out] full_grid [void*] Device address of the full-grid source.
     * @param[in,out] subgrid_ptrs [void*] Device array of per-subgrid base pointers that receive the data.
     * @param[in] elem [DSL::VectorType] Element type of the matrix.
     * @param[in] geometry [const HaloTransferGeometry&] The matrix's own layout, which may differ from the solver's.
     * @param[in] stream [StreamHandle] Stream the transfer is enqueued on, or none for an eager transfer.
     * @note The inverse of haloToFullGrid; @p geometry is again the matrix's own layout.
     */
    virtual void fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                  const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) = 0;

    /**
     * @name Templated RK step verbs
     * Called from the solverSequence content while the plan records, once per subgrid.
     * Defined in dispatcher_steps.hpp, so an iterator that calls them must include that header.
     *
     * The weights pack is a Butcher tableau ROW, positional from K1: weight `n` multiplies
     * `K[n+1]`. To apply a weight to a later stage, pad with leading zeros — `<3, 0.0, 0.0, 1.0>`,
     * not `<3, 1.0>`. Zero weights are dropped at codegen, so this costs nothing.
     * @{
     */

    /**
     * @brief Evaluates the right-hand side into the K stage matrix for stage @p Index.
     * @tparam Index Compile-time stage index, 1-based.
     * @param[in] w [Type::real] Stage abscissa: the time offset `t + w*dt` at which the derivative is evaluated.
     * It is baked into the kernel, so distinct values mean distinct compiled kernels.
     * @param[in] input_role [BufferRole] Which side of each component's current<->buffer pair the stage reads:
     * Current for the first stage, Buffer for the stages that read the accumulated RK state.
     * @note Requires `Index <= halo_size`, which currentHaloFor() enforces.
     */
    template <Type::uint32 Index>
    void calculateK( Type::real w, BufferRole input_role );

    /**
     * @brief The `sum_to_input` stage update: writes the weighted stage sum into the RK buffer
     * that the next calculateK reads.
     * @tparam Index Compile-time stage index, 1-based.
     * @param[in] weights [const std::vector<double>&] The tableau row, following the zero-padding contract in the group note.
     */
    template <Type::uint32 Index>
    void intermediateSumK( const std::vector<double>& weights );

    /**
     * @brief The `add_to_input` stage update: accumulates the weighted stage sum into the
     * current state, completing the step.
     * @tparam Index Compile-time stage index, 1-based.
     * @param[in] weights [const std::vector<double>&] The tableau row, following the zero-padding contract in the group note.
     * @note @p Index is normally the full `halo_size`, so the result lands on the bare interior.
     */
    template <Type::uint32 Index>
    void finalSumK( const std::vector<double>& weights );

    /**
     * @brief Accumulates the embedded-pair error estimate used by the adaptive step-size
     * controller.
     * @param[in] weights [const std::vector<double>&] The difference of the two tableau rows, positional from K1.
     */
    void errorK( const std::vector<double>& weights );

    /**
     * @brief Executes a fixed-step plan as one fused tiled kernel for the current subgrid.
     * @param[in] plan [const StepPlan&] The generated fixed-step sequence to inline.
     * @return [bool] false when no fused variant fits the shared-memory budget, so the caller falls
     * back to the sequential path.
     * @note Runs on the level being recorded (`current_level_`): tile, tile guards and availability are
     * that level's own (see FusedLevelState).
     * @note The emitted `in_<c>`/`out_<c>` pair must not alias, because tiled blocks overlap by the
     * halo: after a snapshot of `current` into the step buffer the kernel reads the step buffer and
     * writes `current`; the steps of a batched plan and of a refined level instead ping-pong between
     * the two buffers (see the definition). The tile is chosen once and cached, and re-chosen with a
     * warning when a guard change makes it exceed the shared-memory budget; an adaptive plan is
     * rejected.
     */
    bool launchFusedRK( const StepPlan& plan );

    /**
     * @brief Pre-seeds the fused-RK interior tile of one level, so launchFusedRK skips its own fit probe.
     * @param[in] tile_c [int] Interior tile width in cells.
     * @param[in] tile_r [int] Interior tile height in cells.
     * @param[in] level [int] Refinement level the tile is for; 0 is the base grid.
     * @note A non-positive tile clears the choice, and the probe runs again.
     */
    void setFusedTile( int tile_c, int tile_r, int level = 0 ) {
        FusedLevelState& fs = fusedState( level );
        fs.tile_c = tile_c;
        fs.tile_r = tile_r;
        if ( tile_c >= 1 && tile_r >= 1 ) fs.unavailable = false;
    }
    /**
     * @brief Width of the fused-RK interior tile of one level.
     * @param[in] level [int] Refinement level; 0 is the base grid.
     * @return [int] the current fused-RK interior tile width (`-1` = not probed, `0` = none fits).
     */
    int fusedTileC( int level = 0 ) const {
        return level < int( fused_levels_.size() ) ? fused_levels_[std::size_t( level )].tile_c : -1;
    }
    /**
     * @brief Height of the fused-RK interior tile of one level.
     * @param[in] level [int] Refinement level; 0 is the base grid.
     * @return [int] the current fused-RK interior tile height (`-1` = not probed, `0` = none fits).
     */
    int fusedTileR( int level = 0 ) const {
        return level < int( fused_levels_.size() ) ? fused_levels_[std::size_t( level )].tile_r : -1;
    }
    /**
     * @}
     */

    /**
     * @brief Standalone halo synchronization on an explicit stream.
     * @param[in] stream [StreamHandle] None for an eager sync, or the recorded-plan stream to capture it into the plan.
     * @param[in,out] subgrids [void**] A device array of per-subgrid base pointers.
     * @param[in] elem [DSL::VectorType] The device element type; its real/complex family selects the kernel source.
     * @param[in] walls_only [bool] Rewrite only the ghosts of a physical wall edge; copied ghosts (periodic wrap, subgrid seams) keep their values, and a wall corner next to a copied edge reads its own subgrid's ghost row or column. Used between the stages of a step, where the other subgrids are not at the same stage.
     * @note Also used during initialization and after a host->device restore, outside any
     * recorded plan, which is why the stream is an explicit parameter here.
     */
    void synchronizeHalos( StreamHandle stream, void** subgrids, DSL::VectorType elem, bool walls_only = false );

   protected:
    /**
     * @brief Launches the halo<->full-grid transfer in one direction.
     * The matrix's own geometry is part of the cache key, so a differently shaped matrix compiles its
     * own kernel rather than reusing a stale launch shape.
     * @param[in] family [KernelRuntime::Family] Selects the direction: one DSL kernel launch, nothing backend-specific.
     * @param[in,out] full_grid [void*] Device address of the full-grid buffer.
     * @param[in,out] subgrid_ptrs [void*] Device array of per-subgrid base pointers.
     * @param[in] elem [DSL::VectorType] Element type of the matrix.
     * @param[in] geometry [const HaloTransferGeometry&] The matrix's layout, not the solver's.
     * @param[in] stream [StreamHandle] Stream the transfer is enqueued on, or none for an eager transfer.
     */
    void launchHaloGridTransfer( KernelRuntime::Family family, void* full_grid, void* subgrid_ptrs,
                                 DSL::VectorType elem, const HaloTransferGeometry& geometry, StreamHandle stream );

    /**
     * @brief Launches a reduction plan's two passes on the default submission context.
     * Pass 2 folds the partials in place — its `out` binding aliases the `partials` buffer — so the
     * decoded result always starts at offset 0 of the scratch, whatever the partial count.
     * @param[in] plan [const Reduce::Plan&] From Reduce::makePlan: families, launch shapes, block count.
     * @param[in,out] base [void*] Device base address of the reduced data.
     * @param[in] count [Type::uint32] Number of elements pass 1 reduces per region.
     * @param[in] regions [Type::uint32] Number of regions; region r reduces @p count elements starting
     * `r * region_bytes` past @p base and folds into its own slice of the scratch.
     * @param[in] region_bytes [std::uint64_t] Byte distance between the starts of consecutive regions.
     * @note Eager rather than recorded: reductions are host-serialized and read back
     * immediately. Region r's result sits at byte `r * Reduce::scratchBytes( count )` of the scratch.
     */
    void runReducePasses( const Reduce::Plan& plan, void* base, Type::uint32 count,
                          Type::uint32 regions = 1, std::uint64_t region_bytes = 0 );

    /**
     * @brief Launches a reduction plan's two passes into a caller-chosen scratch, optionally recording them.
     * @param[in] plan [const Reduce::Plan&] From Reduce::makePlan.
     * @param[in,out] base [void*] Device base address of the reduced data.
     * @param[in] count [Type::uint32] Number of elements pass 1 reduces per region.
     * @param[in] regions [Type::uint32] Number of regions.
     * @param[in] region_bytes [std::uint64_t] Byte distance between the starts of consecutive regions.
     * @param[in] scratch [std::uint64_t] Device address of region 0's partials; the caller sized the scratch.
     * @param[in] slice_bytes [std::uint64_t] Byte distance between the partials of consecutive regions.
     * @param[in] stream [StreamHandle] The recorded-plan stream to enqueue into the plan, or null for eager launches.
     */
    void runReducePasses( const Reduce::Plan& plan, void* base, Type::uint32 count, Type::uint32 regions,
                          std::uint64_t region_bytes, std::uint64_t scratch, std::uint64_t slice_bytes, StreamHandle stream );

    /**
     * @brief Enqueues every job of error_jobs_ into the recording plan, each into its own slices of error_scratch_.
     * @note Grows error_scratch_ first, which allocates, so it must run in the prepare pass as well as the
     * recording; the launches then reuse the arguments the prepare pass built. The jobs are real-valued
     * (a norm, or the sum of a real matrix), so a slice holds the real partials of one region.
     */
    void recordErrorJobs();

    /**
     * @brief Reads back the per-region results that runReducePasses() left in the scratch.
     * @param[in] count [Type::uint32] Element count per region the passes were run with.
     * @param[in] regions [Type::uint32] Number of regions.
     * @param[in] result_bytes [size_t] Bytes of one region's result.
     * @return [std::vector<std::uint8_t>] Raw scratch bytes covering all regions; region r's result starts
     * at offset `r * Reduce::scratchBytes( count )`.
     */
    std::vector<std::uint8_t> readReduceRegions( Type::uint32 count, Type::uint32 regions, size_t result_bytes );

    /**
     * @brief Grows the reduction scratch buffer, reallocating only when it is too small.
     * @param[in] bytes [size_t] Required scratch size in bytes.
     * @note Allocated through getBuffer(PersistentDevice) and never shrunk. One dispatcher
     * per solver thread, and reductions are host-serialized, so no lock is needed.
     */
    void ensureReduceScratch( size_t bytes );

    /**
     * @brief Grows the batched-gather staging buffer, reallocating only when it is too small.
     * @param[in] bytes [size_t] Required staging size in bytes.
     * @note As ensureReduceScratch(): an eagerly grown, never-shrunk backend buffer.
     */
    void ensureGatherStaging( size_t bytes );

    /**
     * @name Plan primitives: the backend seam of solverSequence
     * Protected on purpose: the recording protocol is sealed, so no code outside the
     * Dispatcher can leave a half-recorded plan behind.
     * @{
     */

    /**
     * @brief Opens a recording context and starts capturing kernel submissions.
     */
    virtual void beginPlanRecord() = 0;

    /**
     * @brief Closes the recording, instantiates the executable plan and clears the dirty flag.
     */
    virtual void endPlanRecord() = 0;

    /**
     * @brief Submits the recorded plan.
     */
    virtual void replayPlan() = 0;

    /**
     * @brief Destroys the recorded plan and its resources, always leaving a safe state: the
     * next solverSequence records afresh.
     */
    virtual void teardownPlan() = 0;

    /**
     * @brief The submission context the recorded plan uses, so the step verbs' launches land
     * in the plan.
     * @return [StreamHandle] null when nothing is being recorded.
     */
    virtual StreamHandle planStream() = 0;

    /**
     * @brief Whether a plan has been recorded.
     * @return [bool] true once a plan has been recorded and is replayable.
     */
    virtual bool planRecorded() const = 0;
    /**
     * @}
     */

    /**
     * @brief Whether to suppress the graph-capture notes around a recording.
     * @return [bool] true when recording notes are suppressed.
     * @note They are worth printing once for the solver's long-lived plan, but timeBatched()
     * records one per timed kernel, so a sweep would otherwise bury the report.
     */
    bool planRecordQuiet() const {
        return plan_record_quiet_;
    }

   public:
    /**
     * @brief Blocks until every submission made so far has completed.
     * @note Public, unlike the plan verbs: any caller timing a batch needs it, since a
     * wall-clock reading around many launches only means something once the device is idle.
     */
    virtual void synchronizeDevice() = 0;

    /**
     * @brief Times one kernel launch by batching it.
     * Five ordered stages: drop any live plan, because beginPlanRecord() allocates the recording's
     * stream and graph handles unconditionally and would leak the solver's; prepare outside any
     * capture, since compilation, scalar fills and argument builds all allocate; warm up; record one
     * plan holding `options.batch` launches; replay it `options.reps` times. Device synchronisation
     * sits inside the timed region because a graph launch is asynchronous, and the batch is dropped
     * again on exit, so the next solverSequence records afresh.
     * @param[in] record [const std::function<void( StreamHandle )>&] Performs a single launch onto the context it is handed — planStream()
     * while the batch records, null during the prepare and warm-up passes. It must honour
     * that handle rather than capturing a stream of its own.
     * @param[in] options [const KernelTiming::Options&] Batch, warm-up and repetition counts; see KernelTiming::Options.
     * @return [KernelTiming::Sample] The timing sample derived from the batch.
     * @note The only timing path in PHOENIX; the autotuner, the bandwidth probe and the
     * isolated kernel benchmark all come through here. It tears down any recorded plan on both
     * entry and exit, so it never clobbers a live plan nor leaves its own behind.
     */
    KernelTiming::Sample timeBatched( const std::function<void( StreamHandle )>& record,
                                      const KernelTiming::Options& options );

    /**
     * @name Per-kernel timing
     * Timestamps are written into the execution plan, not around it, so every replay
     * re-timestamps itself for free and benchmarking need not bypass the plan. Each replay
     * overwrites them and reading requires a device sync, so the readback cadence is also the
     * sampling rate (`--benchmark every`).
     * @{
     */

    /**
     * @brief Whether this backend can timestamp inside the plan.
     * @return [bool] false disables per-kernel timing entirely, rather than reporting zeros that
     * would read as real measurements.
     */
    virtual bool supportsTimestamps() const {
        return false;
    }

    /**
     * @brief Number of timestamp slots available; a launch uses two (start and stop).
     * @return [unsigned] Slot count; 0 when the backend has no timestamps.
     */
    virtual unsigned timestampCapacity() const {
        return 0;
    }

    /**
     * @brief Writes timestamp @p index into the plan's submission context while it records.
     * @param[in] index [unsigned] Timestamp slot to write; below timestampCapacity().
     * @note The stream is not a parameter: it is the protected planStream(), so a caller need
     * not know the plan exists to ask for a timing.
     */
    virtual void recordTimestamp( unsigned index ) {
        (void)index;
    }

    /**
     * @brief Prepares the timestamp storage for a fresh recording.
     * @note Vulkan resets its query pool from a command buffer; CUDA needs nothing.
     */
    virtual void resetTimestamps() {}

    /**
     * @brief Whether a recording is in progress.
     * @return [bool] true between plan begin and end.
     * @note Timing needs this to keep two slot ranges apart: plan kernels keep their slots for
     * the plan's lifetime, while eager launches outside it are transient and would otherwise
     * overwrite them, silently relabelling the plan's timings.
     */
    virtual bool planRecording() const {
        return false;
    }

    /**
     * @brief Reads elapsed times for a range of timestamp pairs.
     * @param[in] first [unsigned] Index of the first PAIR to resolve, so the eager range can be read without
     * walking the plan's reserved pairs.
     * @param[in] pair_count [unsigned] How many pairs to resolve starting at @p first.
     * @param[in,out] out_us [std::vector<double>&] Receives the values indexed from 0, not from @p first.
     * @pre The caller must have synchronized the device; the values are otherwise not written.
     */
    virtual void resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) {
        (void)first;
        (void)pair_count;
        out_us.clear();
    }
    /**
     * @}
     */

   protected:
    bool plan_record_quiet_ = false; ///< Set only for the duration of timeBatched(); see planRecordQuiet().

    Solver& solver_; ///< The solver this dispatcher serves. @note Neutral host-compiled code cannot include solver.hpp and goes through solver/solver_access.hpp instead.

    std::unique_ptr<KernelRuntime> kernels_; ///< The JIT kernel runtime, constructed by the concrete backend's constructor.

    Type::uint32 current_subgrid_ = 0; ///< The subgrid the sequence content is currently being recorded for. @note Valid only while that content runs; the step verbs read it to pick the per-subgrid argument list.

    int current_level_ = 0; ///< The refinement level the sequence content is currently being recorded for (0 = the base grid). @note Valid only while that content runs; the step verbs read the level's geometry from it and stamp it into their kernel keys.

    Type::uint32 current_substep_ = 0; ///< The substep within the superstep the content is currently being recorded for; selects the scalar slot of every launch. @note 0 for the base level, which steps once per superstep.

    Type::uint32 plan_batch_steps_ = 1; ///< How many fixed steps the recorded plan folds in (1 = un-batched).

    /**
     * @brief The state of the fused path of one refinement level.
     * @note Each level has its own subgrid size and therefore its own tile, tile fit and availability.
     */
    struct FusedLevelState {
        int tile_c = -1; ///< The fused-RK interior tile chosen by the fit probe (or preset by setFusedTile()). @note `-1` = not probed, `0` = no tile fits, `>0` = the cached winner. Decided on the first launchFusedRK() and reused by every subgrid; re-chosen only when a guard change makes it stop fitting.
        int tile_r = -1; ///< The fused-RK interior tile height; same encoding as tile_c.
        std::map<std::string, int> tile_guards; ///< The guard state (`SystemParameters::guard_defines`) the cached fused tile was last chosen or checked under. @note A different guard state changes which state components the fused kernel holds in groupshared tiles, so launchFusedRK() re-checks the tile against it.
        bool unavailable = false; ///< Set once the fused path is ruled out for this level, so launchFusedRK returns false immediately and the caller's fallback happens exactly once.
        bool no_fit_noted = false; ///< Whether the no-fit note has been printed (guards the repeat).
        bool state_in_buffer = false; ///< Recording state: the last fused step of the level wrote its step buffer, so that buffer holds the newest state (see newestStateInBuffer()).
    };

    /**
     * @brief The fused-path state of a level, created on first use.
     * @param[in] level [int] Refinement level; 0 is the base grid.
     * @return [FusedLevelState&] The level's state; the reference is valid until a higher level is first requested.
     */
    FusedLevelState& fusedState( int level ) {
        if ( level >= int( fused_levels_.size() ) ) fused_levels_.resize( std::size_t( level ) + 1 );
        return fused_levels_[std::size_t( level )];
    }

    std::vector<FusedLevelState> fused_levels_ = std::vector<FusedLevelState>( 1 ); ///< Fused-path state per refinement level, indexed by level; level 0 always exists.

    std::unique_ptr<DeviceArguments> params_; ///< The named-parameter store, lazily created by parameters(); subclasses never touch it.

    std::unique_ptr<Buffer> reduce_scratch_; ///< Reusable device scratch for the two-pass reduction partials. @warning On a backend whose Buffer holds a device reference (Vulkan), a subclass destructor must reset this before tearing that device down.
    size_t reduce_scratch_bytes_ = 0; ///< size of reduce_scratch_ in bytes

    std::vector<Reduce::Job> error_jobs_; ///< The reductions reduceErrorNorms() recorded: the counted components' norms, then `rk_error`'s sum. @note Only the sizes are read after the replay.
    std::unique_ptr<Buffer> error_scratch_; ///< Partials and results of error_jobs_, one aligned slice run per job. @note Separate from reduce_scratch_ because the recorded plan addresses it. @warning As with reduce_scratch_: reset it before tearing the device down.
    size_t error_scratch_bytes_ = 0; ///< size of error_scratch_ in bytes

    std::unique_ptr<Buffer> gather_staging_; ///< Reusable device scratch for the batched sample gather. @warning As with reduce_scratch_: reset it before tearing the device down.
    size_t gather_staging_bytes_ = 0; ///< size of gather_staging_ in bytes
    bool   gather_logged_        = false; ///< one-time "batched gather" note guard
};

}
