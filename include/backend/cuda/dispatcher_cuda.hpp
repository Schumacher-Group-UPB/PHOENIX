#pragma once

#include "backend/dispatcher.hpp"
#include "backend/cuda/jit_runtime.hpp"
#include "backend/reduce_types.hpp"
#include "cuda/typedef.cuh"
#include "cuda/cuda_macro.cuh"
#include "solver/solver.hpp"

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace PHOENIX {

// Selects the input matrix set for the calculateK step (current state vs the
// buffer state, wavefunction vs reservoir) without the old token-pasting macro.
enum class KInput : int { Wavefunction, BufferWavefunction, Reservoir, BufferReservoir };

// CUDA execution-plan dispatcher. Owns the CUDA-graph state that used to live
// on Solver; the RK step verbs are templated so the Butcher weights stay
// compile-time arguments. The subgrid loop runs inside the recorded plan.
class DispatcherCUDA final : public Dispatcher {
   public:
    explicit DispatcherCUDA( Solver& solver );
    ~DispatcherCUDA() override;

    DispatcherCUDA( const DispatcherCUDA& ) = delete;
    DispatcherCUDA& operator=( const DispatcherCUDA& ) = delete;

    // Dispatcher plan verbs.
    void solverSequence( bool with_graph, const SequenceContent& content ) override;
    void invalidate() override;

    // Create a CUDA Buffer: device allocation + on-demand host side, get()/set()
    // per the persistence flags.
    std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) override;

    // Create the cuFFT backend of the device-FFT abstraction.
    std::unique_ptr<Compute::Device::FFT> getFFT() override;

    // Create the CUDA RNG backend of the device-RNG abstraction; engine
    // selection follows system.rng_engine (philox default, curand opt-in).
    std::unique_ptr<Compute::Device::RNG> getRNG() override;

    // Reduction verbs: two-pass block reduction over the buffer's device side
    // (DSL kernels). Element type selected by `elem` (the authoritative device
    // VectorType). Implemented in dispatcher.cu.
    Type::real reduceNorm( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) override;
    std::pair<Type::real, Type::real> reduceExtrema( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) override;
    Type::complex reduceSum( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) override;

    // Full-grid <-> subgrid halo gather/scatter (DSL kernels).
    void haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                         const HaloTransferGeometry& geometry, Type::stream_t stream = 0 ) override;
    void fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                          const HaloTransferGeometry& geometry, Type::stream_t stream = 0 ) override;

    // RK step verbs, called from the solverSequence content. Index carries the
    // stage number, Weights... the compile-time Butcher weights. The verb bodies
    // launch the DSL-generated kernels through jit_; the AOT path and its
    // `--kernels` flag are gone.
    template <Type::uint32 Index>
    void calculateK( Type::real w, KInput wf_input, KInput rv_input );

    template <Type::uint32 Index, Type::real... Weights>
    void intermediateSumK();

    template <Type::uint32 Index, Type::real... Weights>
    void finalSumK();

    template <Type::real... Weights>
    void errorK();

    // The JIT kernel runtime: compiles/caches the DSL kernels and owns the
    // launch argument lists. Exposed so the SSFM iterator can launch the
    // full-grid DSL kernels directly.
    JitRuntime& jit() {
        return *jit_;
    }

    // Standalone halo synchronization on an explicit stream (also used during
    // initialization, outside any recorded plan). `elem` is the DEVICE element
    // type of the subgrid buffers (family selects the DSL kernel source).
    void synchronizeHalos( Type::stream_t stream, void** subgrids, DSL::VectorType elem );

   private:
    Solver& solver_;

    // JIT kernel runtime: compiles + caches the DSL-generated physics/summation
    // kernels and owns the per-(kernel, subgrid) launch argument lists.
    // Constructed by the DispatcherCUDA constructor.
    std::unique_ptr<JitRuntime> jit_;

    // CUDA-graph state (moved from Solver).
    bool             graph_created_ = false;
    cudaGraph_t      graph_         = nullptr;
    cudaGraphExec_t  instance_      = nullptr;
    cudaStream_t     stream_        = nullptr;
    cudaGraphNode_t* nodes_         = nullptr;
    size_t           num_nodes_     = 0;

    // Per-subgrid context, valid only while the sequence content runs.
    Type::uint32             current_subgrid_ = 0;

    void teardown();

    // Reusable device scratch for reduction partials (one Dispatcher per solver
    // thread; reductions are host-serialized). Grown on demand, freed in
    // teardown(). Sizing uses the widest partial type (MinMax == 2 reals).
    void*  reduce_scratch_       = nullptr;
    size_t reduce_scratch_bytes_ = 0;
    void   ensureReduceScratch( size_t bytes );

    // Two-kernel reduction plumbing shared by the reduction verbs. `abs2`
    // selects the pass-1 map (|.|^2 vs identity); the accumulator type Acc is
    // the pass-2 element type (real for abs2, the element type otherwise).
    template <typename T, typename Acc>
    Acc runReduceSum( const void* base, Type::uint32 count, bool abs2 );
    template <typename T>
    std::pair<Type::real, Type::real> runReduceExtrema( const void* base, Type::uint32 count );

    // Full-grid <-> subgrid halo transfer (shared by haloToFullGrid /
    // fullGridToHalos): picks the DSL kernel by element type and launches it on
    // the MATRIX's own geometry (HaloTransferGeometry).
    void launchHaloGridTransfer( JitRuntime::Family family, void* full_grid, void* subgrid_ptrs,
                                 DSL::VectorType elem, const HaloTransferGeometry& geometry, Type::stream_t stream );

    CUDAMatrix<Type::complex>& select( KInput in, bool minus );
};

// ------------------------------------------------------------------------ //
// ---- Templated step verbs (defined here; weights are template args) ---- //
// ------------------------------------------------------------------------ //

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

template <Type::uint32 Index>
void DispatcherCUDA::calculateK( Type::real w, KInput wf_input, KInput rv_input ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = currentHaloFor( system.p.halo_size, Index, "calculateK" );
    auto [block, grid] = solver_.getLaunchParameters( system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: gp_scalar DSL kernel, compiled once per
    // (stage -> ch/w, feature flags). Matrix bindings follow the AOT io layout.
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t n_pumps = solver_.dev_pump_oscillation.amp.count();
    const size_t n_pulses = solver_.dev_pulse_oscillation.amp.count();
    const size_t n_potentials = solver_.dev_potential_oscillation.amp.count();
    MatrixContainer::Pointers dp = matrix.pointers( subgrid );

    JitRuntime::Key key;
    key.family = JitRuntime::Family::Physics;
    key.stage = Index;
    key.ch = int( current_halo );
    key.w = double( w );
    key.tetm = system.use_twin_mode;
    key.reservoir = system.use_reservoir;
    key.pulse = system.use_pulses;
    key.pump = system.use_pumps;
    key.potential = system.use_potentials;
    key.stochastic = system.use_stochastic;

    JitRuntime::MatrixBindings m;
    m.emplace( "in_wf_plus", select( wf_input, false ).binding( select( wf_input, false ).getDevicePtr( subgrid ), stage_stride ) );
    m.emplace( "in_wf_minus", select( wf_input, true ).binding( select( wf_input, true ).getDevicePtr( subgrid ), stage_stride ) );
    m.emplace( "in_rv_plus", select( rv_input, false ).binding( select( rv_input, false ).getDevicePtr( subgrid ), stage_stride ) );
    m.emplace( "in_rv_minus", select( rv_input, true ).binding( select( rv_input, true ).getDevicePtr( subgrid ), stage_stride ) );
    m.emplace( "out_wf_plus", matrix.k_wavefunction_plus.binding( matrix.k_wavefunction_plus.getDevicePtr( subgrid, Index - 1 ), stage_stride ) );
    m.emplace( "out_wf_minus", matrix.k_wavefunction_minus.binding( matrix.k_wavefunction_minus.getDevicePtr( subgrid, Index - 1 ), stage_stride ) );
    m.emplace( "out_rv_plus", matrix.k_reservoir_plus.binding( matrix.k_reservoir_plus.getDevicePtr( subgrid, Index - 1 ), stage_stride ) );
    m.emplace( "out_rv_minus", matrix.k_reservoir_minus.binding( matrix.k_reservoir_minus.getDevicePtr( subgrid, Index - 1 ), stage_stride ) );
    m.emplace( "pump_plus", matrix.pump_plus.binding( dp.pump_plus, n_pumps * stage_stride ) );
    m.emplace( "pump_minus", matrix.pump_minus.binding( dp.pump_minus, n_pumps * stage_stride ) );
    m.emplace( "pulse_plus", matrix.pulse_plus.binding( dp.pulse_plus, n_pulses * stage_stride ) );
    m.emplace( "pulse_minus", matrix.pulse_minus.binding( dp.pulse_minus, n_pulses * stage_stride ) );
    m.emplace( "potential_plus", matrix.potential_plus.binding( dp.potential_plus, n_potentials * stage_stride ) );
    m.emplace( "potential_minus", matrix.potential_minus.binding( dp.potential_minus, n_potentials * stage_stride ) );
    m.emplace( "pump_amp", DSL::SlangBuffer{ solver_.dev_pump_oscillation.amp.devicePtr(), n_pumps, solver_.dev_pump_oscillation.amp.elemSize() } );
    m.emplace( "pump_amp_next", DSL::SlangBuffer{ solver_.dev_pump_oscillation.amp_next.devicePtr(), n_pumps, solver_.dev_pump_oscillation.amp_next.elemSize() } );
    m.emplace( "pulse_amp", DSL::SlangBuffer{ solver_.dev_pulse_oscillation.amp.devicePtr(), n_pulses, solver_.dev_pulse_oscillation.amp.elemSize() } );
    m.emplace( "pulse_amp_next", DSL::SlangBuffer{ solver_.dev_pulse_oscillation.amp_next.devicePtr(), n_pulses, solver_.dev_pulse_oscillation.amp_next.elemSize() } );
    m.emplace( "potential_amp", DSL::SlangBuffer{ solver_.dev_potential_oscillation.amp.devicePtr(), n_potentials, solver_.dev_potential_oscillation.amp.elemSize() } );
    m.emplace( "potential_amp_next", DSL::SlangBuffer{ solver_.dev_potential_oscillation.amp_next.devicePtr(), n_potentials, solver_.dev_potential_oscillation.amp_next.elemSize() } );
    m.emplace( "random_number", DSL::SlangBuffer{ dp.random_number, system.p.subgrid_N2_with_halo } );

    jit_->launch( key, m, subgrid, grid, block, "K", Index, stream_ );
}

// Butcher weight contract (shared with finalSumK/errorK): the pack is a tableau ROW,
// positional from K1. Weight n multiplies K[n+1], i.e. `k[i + n*stage_stride]`, and the
// `k` buffer is bound at stage 0 with `sizeof...(Weights)` stages in view. To apply a
// single weight to a later stage, pad with leading zeros -- `<3, 0.0, 0.0, 1.0>`, not
// `<3, 1.0>`. (The retired AOT `runge_sum_to_input_k1` special-cased a lone weight to
// mean K[Index-1]; that implicit rule is gone, and getting it wrong silently degrades
// the method's order instead of failing loudly.) Zero weights cost nothing: the DSL
// summation emitter skips them at codegen.
template <Type::uint32 Index, Type::real... Weights>
void DispatcherCUDA::intermediateSumK() {
    static_assert( sizeof...( Weights ) <= Index,
                   "Butcher weight pack exceeds the stage index: weight n multiplies K[n+1], so a stage-Index sum has at most Index weights." );
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = currentHaloFor( system.p.halo_size, Index, "intermediateSumK" );
    auto [block, grid] = solver_.getLaunchParameters( system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: the DSL SumToInput kernel (out = in + dt*sum).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = size_t( sizeof...( Weights ) ) * stage_stride;
    const std::vector<double> weights = { double( Weights )... };
    const bool use_imag = system.imag_time_amplitude != 0.0;
    MatrixContainer::Pointers dp = matrix.pointers( subgrid );

    auto sum = [&]( JitRuntime::MatrixBindings m, bool use_stoch, bool use_res ) {
        JitRuntime::Key key;
        key.family = JitRuntime::Family::SumToInput;
        key.stage = Index;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.stochastic = use_stoch;
        key.reservoir = use_res;
        key.weights = weights;
        if ( use_stoch ) {
            m.emplace( "random_number", DSL::SlangBuffer{ dp.random_number, system.p.subgrid_N2_with_halo } );
            m.emplace( "reservoir_plus", matrix.reservoir_plus.binding( matrix.reservoir_plus.getDevicePtr( subgrid ), stage_stride ) );
        }
        jit_->launch( key, m, subgrid, grid, block, "Sum for K", Index, stream_ );
    };

    JitRuntime::MatrixBindings m_plus;
    m_plus.emplace( "in", matrix.wavefunction_plus.binding( matrix.wavefunction_plus.getDevicePtr( subgrid ), stage_stride ) );
    m_plus.emplace( "out", matrix.buffer_wavefunction_plus.binding( matrix.buffer_wavefunction_plus.getDevicePtr( subgrid ), stage_stride ) );
    m_plus.emplace( "k", matrix.k_wavefunction_plus.binding( matrix.k_wavefunction_plus.getDevicePtr( subgrid ), k_count ) );
    sum( std::move( m_plus ), system.use_stochastic, system.use_reservoir );

    if ( system.use_reservoir ) {
        JitRuntime::MatrixBindings m_rv;
        m_rv.emplace( "in", matrix.reservoir_plus.binding( matrix.reservoir_plus.getDevicePtr( subgrid ), stage_stride ) );
        m_rv.emplace( "out", matrix.buffer_reservoir_plus.binding( matrix.buffer_reservoir_plus.getDevicePtr( subgrid ), stage_stride ) );
        m_rv.emplace( "k", matrix.k_reservoir_plus.binding( matrix.k_reservoir_plus.getDevicePtr( subgrid ), k_count ) );
        sum( std::move( m_rv ), false, true );
    }
    if ( system.use_twin_mode ) {
        JitRuntime::MatrixBindings m_minus;
        m_minus.emplace( "in", matrix.wavefunction_minus.binding( matrix.wavefunction_minus.getDevicePtr( subgrid ), stage_stride ) );
        m_minus.emplace( "out", matrix.buffer_wavefunction_minus.binding( matrix.buffer_wavefunction_minus.getDevicePtr( subgrid ), stage_stride ) );
        m_minus.emplace( "k", matrix.k_wavefunction_minus.binding( matrix.k_wavefunction_minus.getDevicePtr( subgrid ), k_count ) );
        sum( std::move( m_minus ), system.use_stochastic, system.use_reservoir );
        if ( system.use_reservoir ) {
            JitRuntime::MatrixBindings m_rv_minus;
            m_rv_minus.emplace( "in", matrix.reservoir_minus.binding( matrix.reservoir_minus.getDevicePtr( subgrid ), stage_stride ) );
            m_rv_minus.emplace( "out", matrix.buffer_reservoir_minus.binding( matrix.buffer_reservoir_minus.getDevicePtr( subgrid ), stage_stride ) );
            m_rv_minus.emplace( "k", matrix.k_reservoir_minus.binding( matrix.k_reservoir_minus.getDevicePtr( subgrid ), k_count ) );
            sum( std::move( m_rv_minus ), false, true );
        }
    }
}

// Same weight contract as intermediateSumK (see the comment there).
template <Type::uint32 Index, Type::real... Weights>
void DispatcherCUDA::finalSumK() {
    static_assert( sizeof...( Weights ) <= Index,
                   "Butcher weight pack exceeds the stage index: weight n multiplies K[n+1], so a stage-Index sum has at most Index weights." );
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = currentHaloFor( system.p.halo_size, Index, "finalSumK" );
    auto [block, grid] = solver_.getLaunchParameters( system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: the DSL AddToInput kernel (io += dt*sum).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = size_t( sizeof...( Weights ) ) * stage_stride;
    const std::vector<double> weights = { double( Weights )... };
    const bool use_imag = system.imag_time_amplitude != 0.0;
    MatrixContainer::Pointers dp = matrix.pointers( subgrid );

    auto add = [&]( JitRuntime::MatrixBindings m, bool use_stoch, bool use_res ) {
        JitRuntime::Key key;
        key.family = JitRuntime::Family::AddToInput;
        key.stage = Index;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.stochastic = use_stoch;
        key.reservoir = use_res;
        key.weights = weights;
        if ( use_stoch ) {
            m.emplace( "random_number", DSL::SlangBuffer{ dp.random_number, system.p.subgrid_N2_with_halo } );
            m.emplace( "reservoir_plus", matrix.reservoir_plus.binding( matrix.reservoir_plus.getDevicePtr( subgrid ), stage_stride ) );
        }
        jit_->launch( key, m, subgrid, grid, block, "Sum for K", Index, stream_ );
    };

    JitRuntime::MatrixBindings m_plus;
    m_plus.emplace( "io", matrix.wavefunction_plus.binding( matrix.wavefunction_plus.getDevicePtr( subgrid ), stage_stride ) );
    m_plus.emplace( "k", matrix.k_wavefunction_plus.binding( matrix.k_wavefunction_plus.getDevicePtr( subgrid ), k_count ) );
    add( std::move( m_plus ), system.use_stochastic, system.use_reservoir );

    if ( system.use_reservoir ) {
        JitRuntime::MatrixBindings m_rv;
        m_rv.emplace( "io", matrix.reservoir_plus.binding( matrix.reservoir_plus.getDevicePtr( subgrid ), stage_stride ) );
        m_rv.emplace( "k", matrix.k_reservoir_plus.binding( matrix.k_reservoir_plus.getDevicePtr( subgrid ), k_count ) );
        add( std::move( m_rv ), false, true );
    }
    if ( system.use_twin_mode ) {
        JitRuntime::MatrixBindings m_minus;
        m_minus.emplace( "io", matrix.wavefunction_minus.binding( matrix.wavefunction_minus.getDevicePtr( subgrid ), stage_stride ) );
        m_minus.emplace( "k", matrix.k_wavefunction_minus.binding( matrix.k_wavefunction_minus.getDevicePtr( subgrid ), k_count ) );
        add( std::move( m_minus ), system.use_stochastic, system.use_reservoir );
        if ( system.use_reservoir ) {
            JitRuntime::MatrixBindings m_rv_minus;
            m_rv_minus.emplace( "io", matrix.reservoir_minus.binding( matrix.reservoir_minus.getDevicePtr( subgrid ), stage_stride ) );
            m_rv_minus.emplace( "k", matrix.k_reservoir_minus.binding( matrix.k_reservoir_minus.getDevicePtr( subgrid ), k_count ) );
            add( std::move( m_rv_minus ), false, true );
        }
    }
}

template <Type::real... Weights>
void DispatcherCUDA::errorK() {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 current_halo = system.p.halo_size;
    auto [block, grid] = solver_.getLaunchParameters( system.p.subgrid_N_c + 2 * current_halo, system.p.subgrid_N_r + 2 * current_halo );
    const Type::uint32 subgrid = current_subgrid_;

    // JIT path: the DSL Error kernel (rk_error += |dt*sum|^2).
    const size_t stage_stride = system.p.subgrid_N2_with_halo;
    const size_t k_count = size_t( sizeof...( Weights ) ) * stage_stride;
    const std::vector<double> weights = { double( Weights )... };
    const bool use_imag = system.imag_time_amplitude != 0.0;

    auto error = [&]( JitRuntime::MatrixBindings m, bool reset ) {
        JitRuntime::Key key;
        key.family = JitRuntime::Family::Error;
        key.ch = int( current_halo );
        key.complex_dt = use_imag;
        key.reset = reset;
        key.weights = weights;
        jit_->launch( key, m, subgrid, grid, block, "Sum for Error", 0, stream_ );
    };

    JitRuntime::MatrixBindings m_plus;
    m_plus.emplace( "k", matrix.k_wavefunction_plus.binding( matrix.k_wavefunction_plus.getDevicePtr( subgrid ), k_count ) );
    m_plus.emplace( "rk_error", matrix.rk_error.binding( matrix.rk_error.getDevicePtr( subgrid ), stage_stride ) );
    error( std::move( m_plus ), true );

    if ( system.use_twin_mode ) {
        JitRuntime::MatrixBindings m_minus;
        m_minus.emplace( "k", matrix.k_wavefunction_minus.binding( matrix.k_wavefunction_minus.getDevicePtr( subgrid ), k_count ) );
        m_minus.emplace( "rk_error", matrix.rk_error.binding( matrix.rk_error.getDevicePtr( subgrid ), stage_stride ) );
        error( std::move( m_minus ), false );
    }
}

inline void DispatcherCUDA::synchronizeHalos( Type::stream_t stream, void** subgrids, DSL::VectorType elem ) {
    auto& system = solver_.system;
    auto& matrix = solver_.matrix;

    const Type::uint32 halo_map_size = matrix.halo_map.size() / 6;
    // Nothing to exchange: an iterator with halo_size 0 (SSFM) builds an empty
    // halo map. Returning here is not just an optimization — the halo_sync
    // kernel bakes the map length and the padded subgrid width into its source,
    // so emitting it with a zero-sized map produces `x / 0` and slangc rejects
    // the kernel outright.
    if ( halo_map_size == 0 ) return;

    const Type::uint32 S = system.p.subgrids_columns * system.p.subgrids_rows;
    auto [block, grid] = solver_.getLaunchParameters( halo_map_size * S );

    // JIT path: the DSL halo_sync kernel, one launch per matrix.
    JitRuntime::Key key;
    key.family = JitRuntime::Family::HaloSync;
    key.elem = ( elem == DSL::VectorType::Complex32 || elem == DSL::VectorType::Complex64 ) ? JitRuntime::Elem::Complex : JitRuntime::Elem::Real;

    JitRuntime::MatrixBindings m;
    m.emplace( "subgrids", DSL::SlangBuffer{ subgrids, S } );
    m.emplace( "halo_map", DSL::SlangBuffer{ GET_RAW_PTR( matrix.halo_map ), matrix.halo_map.size() } );
    jit_->launch( key, m, 0, grid, block, "Synchronization", 0, stream );
}

// ------------------------------------------------------------------------ //
// ---- Templated step verbs (defined here; weights are template args) ---- //
// ------------------------------------------------------------------------ //

} // namespace PHOENIX
