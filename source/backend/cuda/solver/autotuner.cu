// Autotuner implementation (include/backend/cuda/autotuner.hpp).
//
// Sweeps candidate {block size, subgrid layout} pairs for the current
// {device, driver, precision, grid, feature flags}, times a full per-step
// proxy per candidate on scratch buffers (warm-up + steady-state median via
// CUDA events), and persists the winner in the JIT disk cache. Runs inside
// Solver::initialize BEFORE the subgrid geometry derivation so the winning
// layout flows into the real matrix allocation and halo map.

#include "backend/cuda/autotuner.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>

#include <cuda_runtime.h>

#include "backend/buffer.hpp"
#include "backend/cuda/dispatcher_cuda.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/cuda/launch_shape_cuda.hpp"
#include "cuda/cuda_macro.cuh"
#include "dsl/hash.hpp"
#include "dsl/jit_cache.hpp"
#include "dsl/kernel_args.hpp"
#include "misc/commandline_io.hpp"
#include "solver/solver.hpp"
#include "solver/subgrid_geometry.hpp"

namespace PHOENIX {

namespace {

// Median of a sample (the steady-state timing protocol's summary statistic:
// robust to one-off clock/boost outliers).
double medianOf( std::vector<double> v ) {
    if ( v.empty() ) return 0.0;
    const auto mid = v.begin() + v.size() / 2;
    std::nth_element( v.begin(), mid, v.end() );
    if ( v.size() % 2 == 1 ) return *mid;
    return ( *std::max_element( v.begin(), mid ) + *mid ) / 2.0;
}

Type::uint32 gcd( Type::uint32 a, Type::uint32 b ) {
    while ( b != 0 ) {
        Type::uint32 t = b;
        b = a % b;
        a = t;
    }
    return a;
}

} // namespace

Autotuner::Autotuner( Solver& solver ) : solver_( solver ) {}

// ------------------------------------------------------------------------ //
// Candidate space
// ------------------------------------------------------------------------ //

std::vector<Type::uint32> Autotuner::blockCandidates() const {
    const auto& cfg = solver_.system.autotune;
    std::vector<Type::uint32> out;

    // Device max threads per block bounds the sweep (a block > max is invalid).
    int max_threads = 1024;
    cudaDeviceGetAttribute( &max_threads, cudaDevAttrMaxThreadsPerBlock, solver_.system.cuda_device );

    for ( Type::uint32 b : cfg.block_sizes ) {
        if ( b >= 32 && b <= Type::uint32( max_threads ) ) out.push_back( b );
    }
    if ( out.empty() ) out.push_back( solver_.system.block_size );
    std::sort( out.begin(), out.end() );
    out.erase( std::unique( out.begin(), out.end() ), out.end() );
    return out;
}

// Square subgrid layouts: d×d for every divisor d of gcd(N_c, N_r) up to a
// small cap (the auto heuristic's own range), so every candidate tiles the grid
// exactly. Always includes the currently configured layout. SSFM (halo 0)
// launches full-grid kernels on subgrid 0, so the layout is irrelevant there —
// only the current layout is swept (block size still is).
std::vector<std::pair<Type::uint32, Type::uint32>> Autotuner::subgridCandidates() const {
    const auto& p = solver_.system.p;
    std::vector<std::pair<Type::uint32, Type::uint32>> out;
    if ( p.halo_size == 0 ) {
        out.emplace_back( p.subgrids_columns, p.subgrids_rows );
        return out;
    }

    const Type::uint32 g = gcd( p.N_c, p.N_r );
    const Type::uint32 cap = std::min<Type::uint32>( g, 8 );

    // The current layout is a valid tiling by construction (calculateAuto /
    // --sg guarantee divisibility). Keep it first: it is the "no change" option
    // and the sweep compares against it, so tuning can only improve the status
    // quo.
    out.emplace_back( p.subgrids_columns, p.subgrids_rows );
    for ( Type::uint32 d = 1; d <= cap; ++d )
        if ( g % d == 0 && !( d == p.subgrids_columns && d == p.subgrids_rows ) )
            out.emplace_back( d, d );

    // Bound the sweep: each layout is a separate kernel variant (geometry is
    // baked), so a large divisor set would make the first run compile a lot of
    // variants. Cap at 5 (current + 4 candidates).
    if ( out.size() > 5 ) out.resize( 5 );

    return out;
}

std::vector<Autotuner::Candidate> Autotuner::candidates() const {
    const auto blocks = blockCandidates();
    const auto layouts = subgridCandidates();
    const bool tune_blocks = !solver_.system.block_size_explicit;
    const bool tune_layout = !solver_.system.subgrids_explicit;

    std::vector<Candidate> out;
    out.reserve( blocks.size() * layouts.size() );
    for ( Type::uint32 b : blocks )
        for ( const auto& [c, r] : layouts ) {
            if ( !tune_blocks && b != solver_.system.block_size ) continue;
            if ( !tune_layout && ( c != solver_.system.p.subgrids_columns || r != solver_.system.p.subgrids_rows ) ) continue;
            out.push_back( { b, c, r } );
        }
    return out;
}

// ------------------------------------------------------------------------ //
// Timing
// ------------------------------------------------------------------------ //

// One representative kernel launch timed with a warm-up + steady-state median.
// `launch` runs the full jit().launch() path (compile-on-first-use is handled
// by the caller via kernelSync, so this measures the launch itself).
double Autotuner::timeKernel( const std::function<void()>& launch ) {
    const auto& cfg = solver_.system.autotune;
    const int warmup = std::max( 0, cfg.warmup );
    const int reps = std::max( 1, cfg.reps );

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    cudaEventCreateWithFlags( &ev_start, cudaEventDefault );
    cudaEventCreateWithFlags( &ev_stop, cudaEventDefault );

    for ( int i = 0; i < warmup; ++i ) launch();
    cudaDeviceSynchronize();

    std::vector<double> us;
    us.reserve( reps );
    for ( int i = 0; i < reps; ++i ) {
        cudaEventRecord( ev_start, 0 );
        launch();
        cudaEventRecord( ev_stop, 0 );
        cudaEventSynchronize( ev_stop );
        float ms = 0.0f;
        cudaEventElapsedTime( &ms, ev_start, ev_stop );
        us.push_back( double( ms ) * 1000.0 );
    }
    cudaEventDestroy( ev_start );
    cudaEventDestroy( ev_stop );

    return medianOf( std::move( us ) );
}

// Set the candidate config on the solver and time the full per-step proxy:
//   t_step = t_halo + S * k_max * (t_physics + t_sum)      (RK, S = subgrids)
//   t_step = t_nonlinear                                   (SSFM, full-grid)
// `t_physics`/`t_sum` are per-subgrid; the proxy scales by the subgrid count
// and the stage count, which is what a real step launches.
double Autotuner::timeCandidate( const Candidate& c ) {
    auto& sys = solver_.system;
    auto& jit = solver_.dispatcher().jit();

    // Apply the candidate geometry (block size + subgrid layout) so kernel
    // emission and launch geometry match. Restored by apply().
    sys.block_size = c.block;
    sys.p.subgrids_columns = c.cols;
    sys.p.subgrids_rows = c.rows;
    deriveSubgridGeometry( sys.p );

    const Type::uint32 S = c.cols * c.rows;
    const Type::uint32 halo = sys.p.halo_size;
    const Type::uint32 stage_stride = sys.p.subgrid_N2_with_halo;
    const bool is_ssfm = halo == 0;

    // Per-launch overrides: the temporal-envelope group counts come from the
    // envelopes, not the (not-yet-constructed) oscillation device buffers, so
    // the timed kernel sees the real loop bounds. Only relevant for unbaked
    // (default) runs; -bake emits them as immediates at scalarValue().
    KernelRuntime::ScalarValue v_pump( double( sys.pump.groupSize() ), 0.0 );
    KernelRuntime::ScalarValue v_pulse( double( sys.pulse.groupSize() ), 0.0 );
    KernelRuntime::ScalarValue v_potential( double( sys.potential.groupSize() ), 0.0 );
    std::map<std::string, KernelRuntime::ScalarValue> overrides = {
        { "n_pumps", v_pump }, { "n_pulses", v_pulse }, { "n_potentials", v_potential },
    };

    auto& disp = solver_.dispatcher();

    if ( is_ssfm ) {
        // SSFM: the dominant kernel is the full-grid nonlinear step; subgrid
        // layout does not affect it, so only its launch shape is measured.
        const size_t full = size_t( sys.p.N_c ) * sys.p.N_r;
        const size_t max_groups = std::max<size_t>( 1, std::max( sys.pump.groupSize(), sys.potential.groupSize() ) );
        auto cbuf = disp.getBuffer( max_groups * full * DSL::vectorTypeSize( DSL::VectorType::Complex64 ),
                                    BufferPersistence::PersistentDevice, "autotune_c" );
        auto rbuf = disp.getBuffer( max_groups * full * DSL::vectorTypeSize( DSL::VectorType::Float64 ),
                                    BufferPersistence::PersistentDevice, "autotune_r" );
        const size_t n_pot = std::max<size_t>( 1, sys.potential.groupSize() );
        const size_t n_pump = std::max<size_t>( 1, sys.pump.groupSize() );

        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::Nonlinear;
        key.tetm = sys.use_twin_mode;
        key.reservoir = sys.use_reservoir;
        jit.kernelSync( key );

        KernelRuntime::MatrixBindings m;
        m.emplace( "in_wf_plus", DSL::SlangBuffer{ cbuf->devicePtr(), full } );
        m.emplace( "in_wf_minus", DSL::SlangBuffer{ cbuf->devicePtr(), full } );
        m.emplace( "in_rv_plus", DSL::SlangBuffer{ cbuf->devicePtr(), full } );
        m.emplace( "in_rv_minus", DSL::SlangBuffer{ cbuf->devicePtr(), full } );
        m.emplace( "out_wf_plus", DSL::SlangBuffer{ cbuf->devicePtr(), full } );
        m.emplace( "out_wf_minus", DSL::SlangBuffer{ cbuf->devicePtr(), full } );
        m.emplace( "out_rv_plus", DSL::SlangBuffer{ cbuf->devicePtr(), full } );
        m.emplace( "out_rv_minus", DSL::SlangBuffer{ cbuf->devicePtr(), full } );
        m.emplace( "potential_plus", DSL::SlangBuffer{ rbuf->devicePtr(), n_pot * full } );
        m.emplace( "potential_minus", DSL::SlangBuffer{ rbuf->devicePtr(), n_pot * full } );
        m.emplace( "potential_amp", DSL::SlangBuffer{ cbuf->devicePtr(), n_pot } );
        m.emplace( "pump_plus", DSL::SlangBuffer{ rbuf->devicePtr(), n_pump * full } );
        m.emplace( "pump_minus", DSL::SlangBuffer{ rbuf->devicePtr(), n_pump * full } );
        m.emplace( "pump_amp", DSL::SlangBuffer{ cbuf->devicePtr(), n_pump } );
        m.emplace( "random_number", DSL::SlangBuffer{ cbuf->devicePtr(), full } );

        auto [block, grid] = solver_.getLaunchParameters( sys.p.N_c, sys.p.N_r );
        return timeKernel( [&] { jit.launch( key, m, 0, toShape( grid, block ), "autotune", 0, 0, &overrides ); } );
    }

    // ---- RK: physics (stage 1) + summation + halo sync ---- //
    const Type::uint32 ch = halo > 0 ? halo - 1 : 0; // currentHaloFor(halo, 1)
    const size_t max_groups = std::max<size_t>( 1, std::max( { sys.pump.groupSize(), sys.pulse.groupSize(), sys.potential.groupSize() } ) );

    // One complex + one real scratch buffer, sized for the largest stacking a
    // kernel may access (groups * padded area). All complex matrix names bind
    // the complex buffer, all real names the real buffer; counts are the
    // nominal binding counts, element-size cross-check skipped (0) — this is a
    // timing proxy, the data is never read back.
    const DSL::VectorType complex_elem = sys.precision == DSL::PrecisionCeiling::FP64
                                             ? DSL::VectorType::Complex64
                                             : DSL::VectorType::Complex32;
    const size_t complex_bytes = DSL::vectorTypeSize( complex_elem );
    auto cbuf = disp.getBuffer( max_groups * stage_stride * complex_bytes,
                                BufferPersistence::PersistentDevice, "autotune_c" );
    auto rbuf = disp.getBuffer( max_groups * stage_stride * sizeof( double ),
                                BufferPersistence::PersistentDevice, "autotune_r" );
    const void* cbase = cbuf->devicePtr();
    const void* rbase = rbuf->devicePtr();

    // ---- physics kernel (gp_scalar stage 1, the dominant cost) ---- //
    KernelRuntime::Key phys;
    phys.family = KernelRuntime::Family::Physics;
    phys.stage = 1;
    phys.ch = int( ch );
    phys.w = 0.0;
    phys.tetm = sys.use_twin_mode;
    phys.reservoir = sys.use_reservoir;
    phys.pulse = sys.use_pulses;
    phys.pump = sys.use_pumps;
    phys.potential = sys.use_potentials;
    phys.stochastic = sys.use_stochastic;
    jit.kernelSync( phys );

    const size_t npumps = size_t( sys.pump.groupSize() );
    const size_t npulses = size_t( sys.pulse.groupSize() );
    const size_t npotentials = size_t( sys.potential.groupSize() );

    KernelRuntime::MatrixBindings pm;
    pm.emplace( "in_wf_plus", DSL::SlangBuffer{ cbase, stage_stride } );
    pm.emplace( "in_wf_minus", DSL::SlangBuffer{ cbase, stage_stride } );
    pm.emplace( "in_rv_plus", DSL::SlangBuffer{ cbase, stage_stride } );
    pm.emplace( "in_rv_minus", DSL::SlangBuffer{ cbase, stage_stride } );
    pm.emplace( "out_wf_plus", DSL::SlangBuffer{ cbase, stage_stride } );
    pm.emplace( "out_wf_minus", DSL::SlangBuffer{ cbase, stage_stride } );
    pm.emplace( "out_rv_plus", DSL::SlangBuffer{ cbase, stage_stride } );
    pm.emplace( "out_rv_minus", DSL::SlangBuffer{ cbase, stage_stride } );
    pm.emplace( "pump_plus", DSL::SlangBuffer{ rbase, npumps * stage_stride } );
    pm.emplace( "pump_minus", DSL::SlangBuffer{ rbase, npumps * stage_stride } );
    pm.emplace( "pulse_plus", DSL::SlangBuffer{ cbase, npulses * stage_stride } );
    pm.emplace( "pulse_minus", DSL::SlangBuffer{ cbase, npulses * stage_stride } );
    pm.emplace( "potential_plus", DSL::SlangBuffer{ rbase, npotentials * stage_stride } );
    pm.emplace( "potential_minus", DSL::SlangBuffer{ rbase, npotentials * stage_stride } );
    pm.emplace( "pump_amp", DSL::SlangBuffer{ cbase, npumps } );
    pm.emplace( "pump_amp_next", DSL::SlangBuffer{ cbase, npumps } );
    pm.emplace( "pulse_amp", DSL::SlangBuffer{ cbase, npulses } );
    pm.emplace( "pulse_amp_next", DSL::SlangBuffer{ cbase, npulses } );
    pm.emplace( "potential_amp", DSL::SlangBuffer{ cbase, npotentials } );
    pm.emplace( "potential_amp_next", DSL::SlangBuffer{ cbase, npotentials } );
    pm.emplace( "random_number", DSL::SlangBuffer{ cbase, stage_stride } );

    auto [pblock, pgrid] = solver_.getLaunchParameters( sys.p.subgrid_N_c + 2 * ch, sys.p.subgrid_N_r + 2 * ch );
    const double physics_us = timeKernel( [&] { jit.launch( phys, pm, 0, toShape( pgrid, pblock ), "autotune", 0, 0, &overrides ); } );

    // ---- summation kernel (SumToInput, one representative weight) ---- //
    KernelRuntime::Key sum;
    sum.family = KernelRuntime::Family::SumToInput;
    sum.stage = 1;
    sum.ch = int( ch );
    sum.complex_dt = sys.imag_time_amplitude != 0.0;
    sum.stochastic = sys.use_stochastic;
    sum.reservoir = sys.use_reservoir;
    sum.weights = { 1.0 };
    jit.kernelSync( sum );

    KernelRuntime::MatrixBindings sm;
    sm.emplace( "in", DSL::SlangBuffer{ cbase, stage_stride } );
    sm.emplace( "out", DSL::SlangBuffer{ cbase, stage_stride } );
    sm.emplace( "k", DSL::SlangBuffer{ cbase, stage_stride } );
    if ( sys.use_stochastic ) {
        sm.emplace( "random_number", DSL::SlangBuffer{ rbase, stage_stride } );
        sm.emplace( "reservoir_plus", DSL::SlangBuffer{ cbase, stage_stride } );
    }
    const double sum_us = timeKernel( [&] { jit.launch( sum, sm, 0, toShape( pgrid, pblock ), "autotune", 0, 0 ); } );

    // ---- halo sync (whole grid, once per step) ---- //
    // The halo_sync kernel bakes the map length into its source (emitKernel
    // reads matrix.halo_map.size()), so the candidate's map must be installed
    // BEFORE kernelSync. initializeHaloMap overwrites it later in
    // Solver::initialize, so no stale state survives.
    double halo_us = 0.0;
    const std::vector<int> halo_map = buildHaloMap( sys.p.subgrid_N_r, sys.p.subgrid_N_c, halo );
    if ( !halo_map.empty() ) {
        solver_.matrix.halo_map.assign( halo_map.begin(), halo_map.end() );

        KernelRuntime::Key halo_key;
        halo_key.family = KernelRuntime::Family::HaloSync;
        halo_key.elem = KernelRuntime::Elem::Complex;
        jit.kernelSync( halo_key );

        auto sbuf = disp.getBuffer( S * sizeof( void* ),
                                    BufferPersistence::PersistentDevice, "autotune_subgrids" );
        void** ptrs = static_cast<void**>( sbuf->hostPtr() );
        for ( Type::uint32 i = 0; i < S; ++i ) ptrs[i] = const_cast<void*>( cbase );
        sbuf->set();

        KernelRuntime::MatrixBindings hm;
        hm.emplace( "subgrids", DSL::SlangBuffer{ sbuf->devicePtr(), S } );
        hm.emplace( "halo_map", DSL::SlangBuffer{ GET_RAW_PTR( solver_.matrix.halo_map ), halo_map.size() } );

        const Type::uint32 halo_entries = Type::uint32( halo_map.size() / 6 );
        auto [hblock, hgrid] = solver_.getLaunchParameters( halo_entries * S );
        halo_us = timeKernel( [&] { jit.launch( halo_key, hm, 0, toShape( hgrid, hblock ), "autotune", 0, 0 ); } );
    }

    // Full per-step proxy: halo sync once, then per subgrid k_max physics +
    // k_max summation launches (matches a real RK step's launch sequence).
    return halo_us + double( S ) * double( solver_.maximum_k_used() ) * ( physics_us + sum_us );
}

// ------------------------------------------------------------------------ //
// Cache
// ------------------------------------------------------------------------ //

// Deterministic per-config identity: toolchain (device/driver/arch/genver) +
// precision + grid + halo + feature flags + iterator (k_max + RK-vs-SSFM
// representative kernel) + the effective sweep-space restrictions (a run that
// pinned an axis must not reuse a result tuned under the full space). Baked
// scalar VALUES are deliberately absent — they only recompile the kernel, they
// do not change which launch shape wins.
std::string Autotuner::cacheKey() const {
    const auto& sys = solver_.system;
    const auto& tool = solver_.dispatcher().jit().toolchain();

    std::string s = DSL::jitToolchainTag( "cuda", tool.arch_flag, tool.device_name, tool.driver_version );
    s += "|" + std::string( DSL::precisionCeilingName( sys.precision ) );
    s += "|" + std::to_string( sys.p.N_c ) + "x" + std::to_string( sys.p.N_r );
    s += "|halo" + std::to_string( sys.p.halo_size );
    s += "|it" + sys.iterator + "|k" + std::to_string( solver_.maximum_k_used() );
    s += "|f" + std::to_string( int( sys.use_twin_mode ) ) + std::to_string( int( sys.use_reservoir ) )
         + std::to_string( int( sys.use_pulses ) ) + std::to_string( int( sys.use_pumps ) )
         + std::to_string( int( sys.use_potentials ) ) + std::to_string( int( sys.use_stochastic ) );
    s += "|ov" + std::to_string( int( sys.block_size_explicit ) ) + std::to_string( int( sys.subgrids_explicit ) );
    return DSL::hex64( DSL::fnv1a64( s ) );
}

bool Autotuner::loadCached( Result& out ) const {
    DSL::JitCache* cache = solver_.dispatcher().jit().cache();
    if ( !cache ) return false;
    std::string text;
    if ( !cache->loadText( cacheKey(), text ) ) return false;

    std::istringstream iss( text );
    std::string line;
    Type::uint32 block = 0, cols = 0, rows = 0;
    while ( std::getline( iss, line ) ) {
        const auto eq = line.find( '=' );
        if ( eq == std::string::npos ) continue;
        const std::string key = line.substr( 0, eq );
        const Type::uint32 value = Type::uint32( std::stoul( line.substr( eq + 1 ) ) );
        if ( key == "block_size" ) block = value;
        else if ( key == "subgrid_cols" ) cols = value;
        else if ( key == "subgrid_rows" ) rows = value;
    }
    if ( block == 0 || cols == 0 || rows == 0 ) return false;
    out = { block, cols, rows };
    return true;
}

void Autotuner::storeCached( const Result& r ) {
    DSL::JitCache* cache = solver_.dispatcher().jit().cache();
    if ( !cache ) return;
    const std::string text = "block_size=" + std::to_string( r.block_size ) + "\n"
                             + "subgrid_cols=" + std::to_string( r.subgrid_cols ) + "\n"
                             + "subgrid_rows=" + std::to_string( r.subgrid_rows ) + "\n";
    cache->storeText( cacheKey(), text );
}

// ------------------------------------------------------------------------ //
// Apply
// ------------------------------------------------------------------------ //

void Autotuner::applyResult( const Result& r ) {
    if ( !solver_.system.block_size_explicit ) solver_.system.block_size = r.block_size;
    if ( !solver_.system.subgrids_explicit ) {
        solver_.system.p.subgrids_columns = r.subgrid_cols;
        solver_.system.p.subgrids_rows = r.subgrid_rows;
    }
    std::cout << CLIO::prettyPrint( "Autotuned: block_size=" + std::to_string( solver_.system.block_size )
                                        + "  subgrids=" + std::to_string( solver_.system.p.subgrids_columns )
                                        + "x" + std::to_string( solver_.system.p.subgrids_rows ),
                                    CLIO::Control::Info )
              << std::endl;
}

void Autotuner::apply() {
    auto& sys = solver_.system;

    // Save the launch config so a mid-sweep failure leaves the run untouched.
    const Type::uint32 block_before = sys.block_size;
    const Type::uint32 cols_before = sys.p.subgrids_columns;
    const Type::uint32 rows_before = sys.p.subgrids_rows;

    try {
        if ( !sys.autotune.enabled ) return;
        if ( sys.block_size_explicit && sys.subgrids_explicit ) return; // nothing to tune
        if ( !solver_.dispatcher().jit().cache() ) return;              // no disk cache to persist into

        // Cache hit: apply and skip the sweep entirely (startup stays fast on
        // subsequent runs — the plan's "no slowdown beyond the cache check").
        Result cached;
        if ( loadCached( cached ) ) {
            std::cout << CLIO::prettyPrint( "Autotune: using cached configuration",
                                            CLIO::Control::Secondary | CLIO::Control::Info )
                      << std::endl;
            applyResult( cached );
            return;
        }

        const auto cands = candidates();
        if ( cands.size() <= 1 ) return; // nothing to choose between

        std::cout << CLIO::prettyPrint( "Autotuning " + std::to_string( cands.size() )
                                            + " launch configurations...",
                                        CLIO::Control::Info )
                  << std::endl;

        // Sweep. Compare against the current config too, so tuning can only
        // improve (or confirm) the status quo.
        double best_us = -1.0;
        Result best;
        for ( const auto& c : cands ) {
            const double proxy = timeCandidate( c );
            std::cout << CLIO::prettyPrint( "  autotune: block=" + std::to_string( c.block )
                                                + "  subgrids=" + std::to_string( c.cols ) + "x" + std::to_string( c.rows )
                                                + "  proxy=" + CLIO::to_str( proxy ) + " us/step",
                                            CLIO::Control::Secondary | CLIO::Control::Info )
                      << std::endl;
            if ( best_us < 0.0 || proxy < best_us ) {
                best_us = proxy;
                best = { c.block, c.cols, c.rows };
            }
        }

        // Drop the scratch arglists the sweep built (they reference freed
        // scratch buffers); the compiled winner kernel stays installed and is
        // found by the real run. Safe here: no recorded plan exists yet.
        solver_.dispatcher().jit().invalidate();

        storeCached( best );
        applyResult( best );
    } catch ( const std::exception& e ) {
        // Best-effort: a tuning failure (compile error, toolchain hiccup) must
        // never break the run — the current launch config stays in place.
        std::cerr << CLIO::prettyPrint( std::string( "Autotune skipped: " ) + e.what(),
                                        CLIO::Control::Warning )
                  << std::endl;
        sys.block_size = block_before;
        sys.p.subgrids_columns = cols_before;
        sys.p.subgrids_rows = rows_before;
        solver_.dispatcher().jit().invalidate();
    }
}

} // namespace PHOENIX
