#pragma once

// Backend-neutral execution dispatcher.
//
// HOST-COMPILER SAFE. source/backend/kernel_runtime.cpp includes this header and
// is compiled by cl.exe/g++, so nothing here may pull in thrust, cuda_fp16.h or
// solver/solver.hpp. The templated RK step verbs are therefore DECLARED here and
// DEFINED out-of-class in include/backend/dispatcher_steps.hpp, which is
// included only by nvcc-side translation units (the iterators and
// backend/cuda/dispatcher_cuda.hpp).

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/buffer.hpp"
#include "backend/device_arguments.hpp"
#include "backend/halo_types.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/kernel_timing.hpp"
#include "backend/launch_types.hpp"
#include "core/types.hpp"
#include "compute/device/fft.hpp"
#include "compute/device/rng.hpp"

namespace PHOENIX {

class Autotuner;

class Solver;
template <typename T>
class DeviceMatrix;

// Selects the input matrix set for the calculateK step (current state vs the
// buffer state, wavefunction vs reservoir) without the old token-pasting macro.
enum class KInput : int { Wavefunction, BufferWavefunction, Reservoir, BufferReservoir };

// Current halo for stage `Index`: the K stages consume one halo ring each, so
// stage Index computes on `halo_size - Index` rings and the final sum lands on
// the bare interior.
//
// Computed signed and checked, because `p.halo_size` is Type::uint32: an
// iterator whose halo_size_ is smaller than the stage index it dispatches used
// to wrap to 2^32-1 and hand a nonsense launch geometry to the kernel with no
// diagnostic at all. Ralston4 (halo 3, calculateK<4>) and Heun2 (halo 2,
// finalSumK<3>) both did exactly that.
inline Type::uint32 currentHaloFor( Type::uint32 halo_size, Type::uint32 index, const char* verb ) {
    const long long ch = (long long)halo_size - (long long)index;
    if ( ch < 0 )
        throw std::runtime_error( std::string( "DispatcherCUDA::" ) + verb + ": stage index " + std::to_string( index ) +
                                  " exceeds the solver's halo_size " + std::to_string( halo_size ) +
                                  " — the iterator's k_max_/halo_size_ must cover every stage it dispatches." );
    return Type::uint32( ch );
}

// Backend abstraction for the execution-plan submission primitive.
// The coarse verbs here are plan-level: record once, replay per iteration,
// re-record on invalidation. The per-kernel RK step verbs are templated (the
// Butcher weights are compile-time template arguments) but backend-neutral:
// their bodies are pure binding/geometry work that ends in kernels().launch().
class Dispatcher {
   public:
    // Submits the per-iteration kernel sequence (the RK step content). Executed
    // once per subgrid during recording; on replay the recorded plan runs.
    using SequenceContent = std::function<void()>;

    explicit Dispatcher( Solver& solver ) : solver_( solver ) {}

    virtual ~Dispatcher() = default;

    Dispatcher( const Dispatcher& ) = delete;
    Dispatcher& operator=( const Dispatcher& ) = delete;

    // Record `content` as an execution plan and submit it. Re-records when the
    // plan is invalidated (parameters_are_dirty) or must be bypassed
    // (benchmarking active). O(1) virtual dispatch per iteration; no per-kernel
    // virtual dispatch.
    //
    // Backend-neutral template method: the flow (install ready kernels ->
    // record/replay decision -> teardown on dirty -> prepare pass -> halo sync
    // -> per-subgrid content -> finish) lives on this class; the four plan
    // primitives below are what a backend supplies. Defined in
    // source/backend/dispatcher.cu (nvcc-side: the halo-sync block touches
    // MatrixContainer).
    void solverSequence( bool with_graph, const SequenceContent& content );

    // Invalidate the recorded plan; the next solverSequence re-records.
    virtual void invalidate() = 0;

    // Create a backend memory handle. `flags` follows the persistence protocol
    // (at least one of persistent_host / persistent_device must be set).
    // Matrices build their per-subgrid allocations on these Buffers.
    virtual std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) = 0;

    // Create a backend device-FFT handle. The concrete backend owns the plan
    // cache; cuFFT today, VkFFT with the Vulkan backend.
    virtual std::unique_ptr<Compute::Device::FFT> getFFT() = 0;

    // Create the backend's launch-shape autotuner (subplan 19/21). The sweep is
    // backend-neutral; the backend supplies its device limit, its timer and its
    // cache tag. May return null ("this backend cannot tune yet"), which the
    // caller treats as a skip — tuning is best-effort throughout.
    //
    // Pure rather than defaulted-inline on purpose: a default body would need
    // `std::unique_ptr<Autotuner>` to destroy an incomplete type right here, and
    // every backend should state its answer explicitly anyway.
    virtual std::unique_ptr<Autotuner> makeAutotuner() = 0;

    // Create a backend device-RNG handle. The default engine is counter-based
    // Philox (cross-backend reproducible); the concrete backend may additionally
    // expose a native engine (cuRAND) via its own factory.
    virtual std::unique_ptr<Compute::Device::RNG> getRNG() = 0;

    // The JIT kernel runtime: compiles/caches the DSL kernels and owns the
    // launch argument lists. Owned here (constructed by the concrete backend's
    // constructor) because every step verb launches through it.
    KernelRuntime& kernels() {
        return *kernels_;
    }
    // Legacy spelling, kept because the SSFM iterator, the autotuner and the
    // FFT filter all say `dispatcher().jit()`.
    KernelRuntime& jit() {
        return *kernels_;
    }

    // Named-parameter model: per-type device vectors + name map
    // (DeviceArguments), backend-neutral. Params are read by kernels as vector
    // loads (`arguments.<type>[index]`); value updates go host -> device via
    // setParameter + parameters().syncToDevice() — pointer indirection, so no
    // plan re-record is required. The param Buffers come from getBuffer
    // (PersistentDevice). Implemented non-virtual on the base (DeviceArguments
    // is backend-neutral).
    DeviceArguments& parameters();
    DeviceArguments::Index createParameter( const std::string& name, DSL::VectorType type, double value = 0.0 );
    void setParameter( const std::string& name, double value );
    double getParameter( const std::string& name ) const;

    // Reduction verbs. Reduce `count` elements of the given device element type
    // `elem`, starting `offset` elements into the buffer's device side. The type
    // is authoritative (the size and complex/real family are derived from it via
    // DSL::vectorTypeSize / vectorRank) — a bare byte size would be ambiguous
    // (8 bytes is both Complex32 and Float64). Runs on the backend's default
    // stream; deterministic (two-pass block reduction).
    // Semantics: norm = sum of |element|^2 (real), extrema = min/max of
    // |element|^2 (real pair), sum = plain element sum (complex).
    virtual Type::real reduceNorm( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) = 0;
    virtual std::pair<Type::real, Type::real> reduceExtrema( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) = 0;
    virtual Type::complex reduceSum( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) = 0;

    // Full-grid <-> subgrid halo gather/scatter. `full_grid` is the whole-grid
    // buffer, `subgrid_ptrs` the device array of per-subgrid base pointers
    // (void**); the element type `elem` selects the kernel and element size.
    // The geometry is the MATRIX's own layout (HaloTransferGeometry) — it may
    // differ from the solver's (e.g. the 1x1 / halo-0 fft display matrices) —
    // and must match the retired AOT kernels' per-matrix behavior exactly.
    // `stream` may be the default (none) or the recorded-plan stream. It is a
    // StreamHandle rather than Type::stream_t so this header stays host-compiler
    // safe (cudaStream_t only exists on the nvcc path); a cudaStream_t converts
    // to it implicitly at the call sites.
    virtual void haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                 const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) = 0;
    virtual void fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                  const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) = 0;

    // ---- Templated RK step verbs ----------------------------------------- //
    // Called from the solverSequence content. Index carries the stage number,
    // Weights... the compile-time Butcher weights. Backend-neutral: the bodies
    // build the matrix bindings and end in kernels().launch(). DEFINED in
    // include/backend/dispatcher_steps.hpp (nvcc-only: they need
    // solver/solver.hpp + MatrixContainer).

    template <Type::uint32 Index>
    void calculateK( Type::real w, KInput wf_input, KInput rv_input );

    template <Type::uint32 Index, Type::real... Weights>
    void intermediateSumK();

    template <Type::uint32 Index, Type::real... Weights>
    void finalSumK();

    template <Type::real... Weights>
    void errorK();

    // Standalone halo synchronization on an explicit stream (also used during
    // initialization, outside any recorded plan). `elem` is the DEVICE element
    // type of the subgrid buffers (family selects the DSL kernel source).
    // Defined in dispatcher_steps.hpp.
    void synchronizeHalos( StreamHandle stream, void** subgrids, DSL::VectorType elem );

   protected:
    // Full-grid <-> subgrid transfer, shared by both backends: it is one DSL
    // kernel launch whose geometry is the MATRIX's own layout, with nothing
    // backend-specific in it. haloToFullGrid / fullGridToHalos are thin wrappers
    // that pick the family.
    void launchHaloGridTransfer( KernelRuntime::Family family, void* full_grid, void* subgrid_ptrs,
                                 DSL::VectorType elem, const HaloTransferGeometry& geometry, StreamHandle stream );

    // ---- Plan primitives: the backend seam of solverSequence -------------- //

    // Open a recording context and start capturing kernel submissions into it.
    // CUDA: create the plan stream, kernels().beginCapture(),
    // cudaStreamBeginCapture + the "Capturing CUDA Graph" note.
    virtual void beginPlanRecord() = 0;

    // Close the recording, instantiate the executable plan and clear the dirty
    // flag. CUDA: cudaStreamEndCapture, endCapture, cudaGraphInstantiate, node
    // count + the "CUDA Graph created with N nodes" note.
    virtual void endPlanRecord() = 0;

    // Submit the previously recorded plan. CUDA: cudaGraphLaunch.
    virtual void replayPlan() = 0;

    // Destroy the recorded plan and its resources; the next solverSequence
    // records afresh.
    virtual void teardownPlan() = 0;

    // The submission context the recorded plan uses; null when nothing is being
    // recorded. Passed to the step verbs' launches.
    virtual StreamHandle planStream() = 0;

    // True once a plan has been recorded and is replayable.
    virtual bool planRecorded() const = 0;

    // Suppresses the "Capturing CUDA Graph" / "CUDA Graph created with N nodes"
    // notes around a recording.
    //
    // Those notes are worth printing once, when the solver records the plan it
    // will run for the rest of the simulation. They are noise when a recording
    // is an implementation detail of a measurement: timeBatched() records and
    // tears down one plan PER TIMED KERNEL, and the autotuner calls it three
    // times per candidate across a whole sweep, which without this would bury
    // the tuning report under a few hundred lines about graph capture.
    bool planRecordQuiet() const {
        return plan_record_quiet_;
    }

   public:
    // Block until every submission made so far has completed.
    //
    // PUBLIC, unlike the plan verbs above: it is not part of the recording
    // protocol but a general capability any caller that times a BATCH of
    // launches needs — the bandwidth probe submits many copies and takes one
    // wall-clock reading around them, which only means anything once the device
    // is known to be idle. On CUDA a device sync; on Vulkan a queue wait.
    virtual void synchronizeDevice() = 0;

    // Time one kernel launch by batching (see backend/kernel_timing.hpp for the
    // protocol and why it is the only one). `record` performs a single launch
    // onto the submission context it is handed — which is planStream() while the
    // batch records, and nullptr during the prepare/warm-up passes.
    //
    // A NON-VIRTUAL member rather than a free function because it drives the
    // plan verbs above, which are protected: the recording protocol stays sealed
    // and callers get the one capability they actually want. There is nothing
    // backend-specific left in the body — that is the point.
    //
    // Tears down any recorded plan on BOTH entry and exit, so it neither
    // clobbers a live plan nor leaves its own behind; the next solverSequence
    // simply records afresh. Always a safe state, and free at the points this
    // runs today (autotune and the bandwidth probe precede the solver's first
    // recording; the isolated kernel benchmark never runs the loop at all).
    KernelTiming::Sample timeBatched( const std::function<void( StreamHandle )>& record,
                                      const KernelTiming::Options& options );

    // ---- per-kernel timing ------------------------------------------------ //
    //
    // Timestamps are written INTO the execution plan, not around it. That is the
    // whole point: on CUDA a `cudaEventRecord` issued during stream capture
    // becomes an event-record node, so every graph replay re-timestamps itself
    // for free and benchmarking no longer has to bypass the graph. Vulkan does
    // the same with `vkCmdWriteTimestamp2` into a query pool recorded in the
    // plan command buffer.
    //
    // Each replay OVERWRITES the timestamps, and reading them requires a device
    // sync, so the readback cadence is also the sampling rate (--benchmark every).

    // Whether this backend can timestamp inside the plan. False disables
    // per-kernel timing entirely rather than reporting zeros.
    virtual bool supportsTimestamps() const {
        return false;
    }

    // Slots available. A kernel launch uses two (start and stop), so this bounds
    // the launches per step that can be timed.
    virtual unsigned timestampCapacity() const {
        return 0;
    }

    // Write timestamp `index` into the plan's submission context. Called while
    // the plan records. The stream is deliberately NOT a parameter: it is
    // planStream(), which belongs to the recording protocol and stays protected
    // — callers should not have to know the plan exists to ask for a timing.
    virtual void recordTimestamp( unsigned index ) {
        (void)index;
    }

    // Prepare the timestamp storage for a fresh recording. Vulkan needs its
    // query pool reset from a command buffer; CUDA needs nothing.
    virtual void resetTimestamps() {}

    // True between beginPlanRecord() and endPlanRecord().
    //
    // The timing needs this to keep two slot ranges apart: kernels captured into
    // the plan keep their slots for the plan's whole lifetime, while kernels
    // launched OUTSIDE it (the output path's halo gather, the FFT) are eager and
    // transient. Sharing one range let an eager launch overwrite the plan's
    // slots, which silently relabelled the plan's timings as the eager kernel's.
    virtual bool planRecording() const {
        return false;
    }

    // Microseconds for `pair_count` pairs starting at pair `first`; out_us is
    // indexed from 0, not from `first`. The caller must have synchronized.
    //
    // `first` exists so the eager range can be read without walking the plan's
    // 2048 reserved pairs, which would be thousands of failed elapsed-time
    // queries on every output step.
    virtual void resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) {
        (void)first;
        (void)pair_count;
        out_us.clear();
    }

   protected:
    // Set only for the duration of timeBatched(); see planRecordQuiet().
    bool plan_record_quiet_ = false;

    // The solver this dispatcher serves. Reachable directly from the nvcc-side
    // definitions (dispatcher_steps.hpp, source/backend/dispatcher.cu); neutral
    // host-compiled code goes through solver/solver_access.hpp instead.
    Solver& solver_;

    // JIT kernel runtime: compiles + caches the DSL-generated physics/summation
    // kernels and owns the per-(kernel, subgrid) launch argument lists.
    // Constructed by the concrete backend's constructor.
    std::unique_ptr<KernelRuntime> kernels_;

    // Per-subgrid context, valid only while the sequence content runs.
    Type::uint32 current_subgrid_ = 0;

    // Lazily created by parameters(); Buffers via getBuffer. Subclasses never
    // touch it directly.
    std::unique_ptr<DeviceArguments> params_;

   private:
    // Selects the wavefunction/reservoir matrix a KInput names. Defined in
    // dispatcher_steps.hpp (needs MatrixContainer).
    DeviceMatrix<Type::complex>& select( KInput in, bool minus );
};

} // namespace PHOENIX
