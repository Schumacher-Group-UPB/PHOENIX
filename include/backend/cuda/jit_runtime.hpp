#pragma once

// B234 subplan 15: the solver's JIT kernel runtime (include/backend/cuda/
// jit_runtime.hpp + source/backend/cuda/solver/jit_runtime.cu).
//
// Owns the DSL kernel lifecycle for the RK physics + summation + SSFM kernels:
//   - emit + compile on cache miss (JitCompiler: slangc -> CUDA C++ -> NVRTC)
//   - per-kernel scalar buffers: the unbaked scalars each kernel declares are
//     materialized into per-kernel device vectors (vector-loads, D-28) in the
//     kernel's own declaration order. Values come from a single name -> value
//     provider over KernelParameters + time + envelope counts, so kernels stay
//     independent of any shared param-vector layout.
//   - per-(kernel, subgrid) KernelArgList storage: the void** arrays a recorded
//     CUDA graph re-reads on replay must outlive the capture.
//   - benchmark-aware launches (Bench sink), matching the AOT launcher names.
//
// Capture discipline (a cudaMalloc/memcpy inside stream capture is illegal):
// the dispatcher runs a PREPARE pass (compile + allocate + fill + arglist) with
// `preparing_` set before cudaStreamBeginCapture, then the recorded content
// only LAUNCHES (no allocation, no memcpy) because `capturing_` is set. In
// non-graph (adaptive/benchmark/SSFM) mode both flags are false and the first
// launch compiles + fills on the fly.

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "backend/halo_types.hpp"
#include "cuda/typedef.cuh"
#include "backend/buffer.hpp"
#include "dsl/jit_compiler.hpp"
#include "dsl/kernel_args.hpp"
#include "dsl/kernel_format.hpp"
#include "dsl/nvrtc/nvrtc.hpp"

namespace PHOENIX {

class Solver;
class DispatcherCUDA;

class JitRuntime {
   public:
    enum class Family {
        Physics,        // gp_scalar (RK RHS, scalar + TE/TM, all features)
        SumToInput,     // intermediate K sums (out = in + dt * sum)
        AddToInput,     // final K sums (io += dt * sum)
        Error,          // adaptive error sums (rk_error += |dt * sum|^2)
        LinearFourier,  // SSFM linear half-step
        Nonlinear,      // SSFM nonlinear full-step
        Independent,    // SSFM pulse/stochastic/swap step
        // ---- subplan 16 utility families (AOT kernels re-expressed) ----
        FftMask,        // spectral-analysis mask: data/N * mask
        FftShift,       // 2-D quadrant swap of a real filter mask
        HaloSync,       // cross-subgrid halo copy via the halo map
        HaloToSubgrid,  // full grid -> halo-padded subgrids
        HaloToFull,     // halo-padded subgrids -> full grid
        ReduceBlocks,   // pass 1: per-block partials
        ReduceFinish,   // pass 2: single-block finish
        ReduceExtremaBlocks,
        ReduceExtremaFinish,
        RngGaussian,    // Philox Gaussian noise fill
        RngUniform,     // Philox uniform noise fill
        NoiseConvolve,  // separable Gaussian convolution pass
        NoiseScale,     // in-place per-channel rescale
    };

    // Element type of the buffer a subplan-16 family operates on (the concrete
    // DSL source differs per element type; the host knows it via sizeof).
    enum class Elem { Complex, Real };

    // Pre-reduction map for the sum-family pass-1 kernels.
    enum class ReduceMap { Sum, Abs2 };

    struct Key {
        Family family = Family::Physics;
        int stage = 0;              // 1..k_max for physics/summation
        int ch = 0;                 // baked current halo (0 for full-grid kernels)
        double w = 0.0;             // baked RK stage abscissa (physics)
        bool tetm = false, reservoir = false, pulse = false, pump = false,
             potential = false, stochastic = false;
        bool complex_dt = false;    // summation: -i*dt update
        bool reset = true;          // error only: overwrite (true) vs accumulate
        std::vector<double> weights;// summation: Butcher coefficients
        // ---- subplan 16 ----
        Elem elem = Elem::Complex;  // halo / reduce element type
        ReduceMap map = ReduceMap::Sum; // reduce pass-1 map
        int axis = 0;               // noise_convolve: 0=horizontal, 1=vertical
        int n = 0;                  // linear domain (reduce count / RNG count /
                                    // convolve area) — part of the cache identity
        HaloTransferGeometry grid;  // halo scatter/gather: the MATRIX's own layout
                                    // (may differ from the solver's, e.g. the 1x1
                                    // halo-0 fft display matrices)

        // Deterministic, unique cache key (family + baked params + flags +
        // precision). Also used to key the arglist storage. The full compiled
        // kernel identity additionally folds in the baked geometry (see
        // kernel()): the Key is the codegen input minus the geometry defines.
        std::string cacheKey() const;
    };

    // Logical matrix name -> device buffer, per launch (built by the dispatcher
    // verbs from the current subgrid's MatrixContainer::Pointers + temporal
    // oscillation vectors + k-slot offsets).
    using MatrixBindings = std::map<std::string, DSL::SlangBuffer>;

    JitRuntime( Solver& solver, DispatcherCUDA& dispatcher );
    ~JitRuntime();

    JitRuntime( const JitRuntime& ) = delete;
    JitRuntime& operator=( const JitRuntime& ) = delete;

    // Drop the cached arglists (per-subgrid pointer layouts change on geometry
    // changes). Compiled kernels are keyed by geometry/feature flags and stay;
    // a changed key simply compiles a fresh kernel. When parameter baking is
    // active (system.bake_parameters, `-bake`) any invalidation also drops the
    // compiled kernels so a baked-value edit recompiles (I2). Called from
    // dispatcher teardown.
    void invalidate();

    // Prepare pass brackets: with `preparing_` set, launch() compiles, fills
    // scalar buffers and builds arglists WITHOUT launching. The dispatcher runs
    // one such pass before cudaStreamBeginCapture so no device allocation or
    // copy happens inside the capture.
    void beginPrepare();
    void endPrepare();

    // Capture brackets: with `capturing_` set, launch() skips the scalar-buffer
    // fill (already done by the prepare pass) — a synchronous H2D copy is
    // illegal inside stream capture. Set around cudaStreamBeginCapture /
    // cudaStreamEndCapture.
    void beginCapture();
    void endCapture();

    // One scalar parameter value as (re, im) doubles (int/real use re only).
    // Declared before launch() because its signature references it.
    struct ScalarValue {
        double re = 0.0;
        double im = 0.0;
    };

    // Compile (on first use) and launch one kernel. In prepare mode only the
    // compile/allocate/arglist work runs. `matrices` binds the kernel's declared
    // matrix names for the current subgrid.
    //
    // Two distinct cache identities are in play, and conflating them is a
    // correctness bug: the Key identifies the COMPILED KERNEL (codegen inputs
    // only), while (Key, bindings, subgrid) identifies the ARGUMENT LIST, which
    // holds the device pointers. The same generated kernel is deliberately
    // shared across buffer sets — e.g. the plus and minus wavefunction sums in
    // twin mode — so the arglist must not be keyed on the Key alone.
    //
    // `overrides` supplies per-launch scalar values that are not solver params
    // (RNG seed/step/amplitudes, convolve width/height/sigma): names that would
    // otherwise be unknown to scalarValue(). nullptr keeps the kernel's declared
    // scalars reading their solver values. Values only refresh the device
    // scalar buffers when they actually change (the last_scalar_bytes cache).
    void launch( const Key& key, const MatrixBindings& matrices, Type::uint32 subgrid,
                 dim3 grid, dim3 block, const char* prefix, Type::uint32 label_index, CUstream stream,
                 const std::map<std::string, ScalarValue>* overrides = nullptr );

   private:
    struct CompiledKernel {
        CompiledKernel( DSL::DslKernel m, DSL::NVRTC::CudaModule mod, CUfunction f )
            : meta( std::move( m ) ), module( std::move( mod ) ), fn( f ) {}
        DSL::DslKernel meta;
        DSL::NVRTC::CudaModule module;
        CUfunction fn = nullptr;
        // Per-vector device buffers holding the kernel's unbaked scalars in
        // declaration order (PersistentDevice, H6).
        std::map<DSL::VectorType, std::unique_ptr<Buffer>> scalar_buffers;
        // Per-vector scalar slot layout: for each type, the declared scalar
        // names in index order.
        std::map<DSL::VectorType, std::vector<std::string>> scalar_slots;
        // Last packed scalar bytes per vector — the device side is only
        // refreshed when the values actually changed (dt moves every adaptive
        // step; the physics constants do not).
        std::map<DSL::VectorType, std::vector<std::uint8_t>> last_scalar_bytes;
        bool scalars_dirty = true;
    };

    struct ArgSlot {
        std::map<Type::uint32, std::unique_ptr<DSL::KernelArgList>> by_subgrid;
    };

    // Both take the caller's prebuilt key.cacheKey() so launch() formats it once
    // instead of once per lookup (it renders a dozen doubles).
    CompiledKernel& kernel( const Key& key, const std::string& key_str );
    void syncKernelScalars( CompiledKernel& ck, const std::map<std::string, ScalarValue>* overrides );
    void bakeScalars( const std::string& source, DSL::EmitConfig& cfg ) const;
    DSL::KernelArgList& arglist( CompiledKernel& ck, const std::string& key_str,
                                 const MatrixBindings& matrices, Type::uint32 subgrid );
    ScalarValue scalarValue( const std::string& name ) const;
    DSL::PrecisionCeiling ceiling() const;

    // --debug kernels (SystemParameters::DebugConfig): dump each generated
    // kernel as it is handed to the JIT compiler. Called on the compile path
    // only, so at most once per distinct kernel.
    std::string debugDumpDir() const;
    bool debugSelects( const Key& key, const DSL::DslKernel& meta ) const;
    void dumpKernelSource( const Key& key, const std::string& key_str, const DSL::DslKernel& meta ) const;
    void dumpKernelCuda( const Key& key, const DSL::DslKernel& meta, const std::string& cuda ) const;

    Solver& solver_;
    DispatcherCUDA& dispatcher_;
    DSL::JitToolchain toolchain_;
    std::map<std::string, std::unique_ptr<CompiledKernel>> kernels_;
    std::map<std::string, std::unique_ptr<ArgSlot>> arglists_;
    bool preparing_ = false;
    bool capturing_ = false;
    bool last_baking_ = false;
};

} // namespace PHOENIX
