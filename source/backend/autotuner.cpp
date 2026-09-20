// Autotuner implementation (include/backend/autotuner.hpp) — the BACKEND-AGNOSTIC
// half.
//
// Sweeps candidate {block size, subgrid layout} pairs for the current
// {device, driver, precision, grid, feature flags}, times a full per-step
// proxy per candidate on scratch buffers (warm-up + steady-state median via
// Dispatcher::timeBatched), and persists the winner in the JIT disk cache. Runs
// inside Solver::initialize BEFORE the subgrid geometry derivation so the
// winning layout flows into the real matrix allocation and halo map.
//
// Host-compiled (solver.hpp and MatrixContainer are host-safe). The
// backend-specific parts are the TWO virtuals declared in
// the header; see backend/cuda/autotuner_cuda.hpp for the CUDA ones. Timing is
// not one of them any more — it is shared (backend/kernel_timing.hpp).

#include "backend/autotuner.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "backend/buffer.hpp"
#include "backend/dispatcher.hpp"
#include "backend/kernel_runtime.hpp"
#include "dsl/hash.hpp"
#include "dsl/jit_cache.hpp"
#include "dsl/kernel_args.hpp"
#include "dsl/summation_emitter.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "solver/solver.hpp"
#include "solver/subgrid_geometry.hpp"
#include "system/definition/active_system.hpp"

namespace PHOENIX {

namespace {

// The sweep's timing options, from the run's --autotune warmup/reps.
//
// `batch` is what makes a candidate's measurement independent of the backend's
// submit cost; see backend/kernel_timing.hpp. It is fixed rather than exposed:
// it trades nothing the user cares about (it is not a sample count -- `reps`
// still is), it only has to be large enough that one submit divided by it is
// negligible against a kernel of a few microseconds.
KernelTiming::Options tuningOptions( const SystemParameters& sys ) {
    KernelTiming::Options opts;
    opts.warmup = std::max( 0, sys.autotune.warmup );
    opts.reps = std::max( 1, sys.autotune.reps );
    opts.batch = 32;
    return opts;
}

} // namespace

namespace {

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

// Candidate space

std::vector<Type::uint32> Autotuner::blockCandidates() const {
    const auto& cfg = solver_.system.autotune;
    std::vector<Type::uint32> out;

    // Device max threads per block bounds the sweep (a block > max is invalid).
    const Type::uint32 max_threads = maxThreadsPerBlock();

    for ( Type::uint32 b : cfg.block_sizes ) {
        if ( b >= 32 && b <= max_threads ) out.push_back( b );
    }
    if ( out.empty() ) out.push_back( solver_.system.block_size );
    std::sort( out.begin(), out.end() );
    out.erase( std::unique( out.begin(), out.end() ), out.end() );
    return out;
}

// Subgrid layouts to sweep: square d×d first, then rectangular c×r from the
// divisor sets of N_c and N_r (capped). Every candidate tiles the grid exactly
// (calculateAuto / --sg guarantee divisibility). The currently configured layout
// is kept first: it is the "no change" option and the sweep compares against it,
// so tuning can only improve the status quo. SSFM (halo 0) launches full-grid
// kernels on subgrid 0, so the layout is irrelevant there — only the current
// layout is swept (block size still is).
std::vector<std::pair<Type::uint32, Type::uint32>> Autotuner::subgridCandidates() const {
    const auto& p = solver_.system.p;
    std::vector<std::pair<Type::uint32, Type::uint32>> out;
    if ( p.halo_size == 0 ) {
        out.emplace_back( p.subgrids_columns, p.subgrids_rows );
        return out;
    }

    out.emplace_back( p.subgrids_columns, p.subgrids_rows );

    const Type::uint32 cap = 8;
    const auto divisors = [cap]( Type::uint32 n ) {
        std::vector<Type::uint32> d;
        for ( Type::uint32 i = 1; i <= n && i <= cap; ++i )
            if ( n % i == 0 ) d.push_back( i );
        return d;
    };
    const auto cols_div = divisors( p.N_c );
    const auto rows_div = divisors( p.N_r );

    // Square layouts first (they are the common sweet spot), then the full
    // rectangular cross product.
    for ( Type::uint32 d : cols_div )
        if ( std::find( rows_div.begin(), rows_div.end(), d ) != rows_div.end() )
            out.emplace_back( d, d );
    for ( Type::uint32 c : cols_div )
        for ( Type::uint32 r : rows_div )
            out.emplace_back( c, r );

    // Dedup, preserving order.
    std::vector<std::pair<Type::uint32, Type::uint32>> unique;
    for ( const auto& e : out )
        if ( std::find( unique.begin(), unique.end(), e ) == unique.end() )
            unique.push_back( e );

    // Bound the sweep: each layout is a separate kernel variant (geometry is
    // baked), so a large divisor set would make the first run compile a lot of
    // variants. Cap at 5 (current + 4 candidates).
    if ( unique.size() > 5 ) unique.resize( 5 );

    return unique;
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

// Timing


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

    // The kernel bindings want the buffer's DEVICE ADDRESS, not Buffer::devicePtr().
    // On CUDA the two are the same value; on Vulkan devicePtr() is null by
    // design (BufferVulkan has no host-visible device pointer — the address is
    // a VkDeviceAddress), so binding it would hand every autotune kernel a null
    // buffer. Same rule DeviceMatrix and TaggedDeviceBuffer already follow.
    const auto address_of = []( const std::unique_ptr<Buffer>& b ) -> void* {
        return reinterpret_cast<void*>( b->deviceAddress() );
    };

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
        // C1 subplan 11: the SSFM kernels bind `in_<component>`/`out_<component>`
        // over the declared state list (not the retired literal GP names).
        for ( int ci : System::activeDocument().stateMatrices() ) {
            const std::string& cn = System::activeDocument().matrices[(std::size_t)ci].name;
            m.emplace( "in_" + cn, DSL::SlangBuffer{ address_of( cbuf ), full } );
            m.emplace( "out_" + cn, DSL::SlangBuffer{ address_of( cbuf ), full } );
        }
        m.emplace( "potential", DSL::SlangBuffer{ address_of( rbuf ), n_pot * full } );
        m.emplace( "potential_plus", DSL::SlangBuffer{ address_of( rbuf ), n_pot * full } );
        m.emplace( "potential_minus", DSL::SlangBuffer{ address_of( rbuf ), n_pot * full } );
        m.emplace( "potential_amp", DSL::SlangBuffer{ address_of( cbuf ), n_pot } );
        m.emplace( "potential_amp_next", DSL::SlangBuffer{ address_of( cbuf ), n_pot } );
        m.emplace( "pump", DSL::SlangBuffer{ address_of( rbuf ), n_pump * full } );
        m.emplace( "pump_plus", DSL::SlangBuffer{ address_of( rbuf ), n_pump * full } );
        m.emplace( "pump_minus", DSL::SlangBuffer{ address_of( rbuf ), n_pump * full } );
        m.emplace( "pump_amp", DSL::SlangBuffer{ address_of( cbuf ), n_pump } );
        m.emplace( "pump_amp_next", DSL::SlangBuffer{ address_of( cbuf ), n_pump } );
        m.emplace( "pulse", DSL::SlangBuffer{ address_of( cbuf ), full } );
        m.emplace( "pulse_plus", DSL::SlangBuffer{ address_of( cbuf ), full } );
        m.emplace( "pulse_minus", DSL::SlangBuffer{ address_of( cbuf ), full } );
        m.emplace( "pulse_amp", DSL::SlangBuffer{ address_of( cbuf ), 1 } );
        m.emplace( "pulse_amp_next", DSL::SlangBuffer{ address_of( cbuf ), 1 } );
        m.emplace( "dW", DSL::SlangBuffer{ address_of( cbuf ), full } );

        const LaunchShape shape = defaultLaunchShape( sys.block_size, sys.p.N_c, sys.p.N_r );
        return disp.timeBatched( [&]( StreamHandle s ) { jit.launch( key, m, 0, shape, "autotune", 0, s, &overrides ); },
                                 tuningOptions( sys ) ).median_us;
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
    const void* cbase = address_of( cbuf );
    const void* rbase = address_of( rbuf );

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
    // C1 subplan 11: the physics kernel binds `in_<component>`/`out_<component>`
    // over the declared state list (not the retired literal GP names).
    for ( int ci : System::activeDocument().stateMatrices() ) {
        const std::string& cn = System::activeDocument().matrices[(std::size_t)ci].name;
        pm.emplace( "in_" + cn, DSL::SlangBuffer{ cbase, stage_stride } );
        pm.emplace( "out_" + cn, DSL::SlangBuffer{ cbase, stage_stride } );
    }
    pm.emplace( "pump", DSL::SlangBuffer{ rbase, npumps * stage_stride } );
    pm.emplace( "pump_plus", DSL::SlangBuffer{ rbase, npumps * stage_stride } );
    pm.emplace( "pump_minus", DSL::SlangBuffer{ rbase, npumps * stage_stride } );
    pm.emplace( "pulse", DSL::SlangBuffer{ cbase, npulses * stage_stride } );
    pm.emplace( "pulse_plus", DSL::SlangBuffer{ cbase, npulses * stage_stride } );
    pm.emplace( "pulse_minus", DSL::SlangBuffer{ cbase, npulses * stage_stride } );
    pm.emplace( "potential", DSL::SlangBuffer{ rbase, npotentials * stage_stride } );
    pm.emplace( "potential_plus", DSL::SlangBuffer{ rbase, npotentials * stage_stride } );
    pm.emplace( "potential_minus", DSL::SlangBuffer{ rbase, npotentials * stage_stride } );
    pm.emplace( "pump_amp", DSL::SlangBuffer{ cbase, npumps } );
    pm.emplace( "pump_amp_next", DSL::SlangBuffer{ cbase, npumps } );
    pm.emplace( "pulse_amp", DSL::SlangBuffer{ cbase, npulses } );
    pm.emplace( "pulse_amp_next", DSL::SlangBuffer{ cbase, npulses } );
    pm.emplace( "potential_amp", DSL::SlangBuffer{ cbase, npotentials } );
    pm.emplace( "potential_amp_next", DSL::SlangBuffer{ cbase, npotentials } );
    pm.emplace( "dW", DSL::SlangBuffer{ cbase, stage_stride } );

    const LaunchShape pshape = defaultLaunchShape( sys.block_size, sys.p.subgrid_N_c + 2 * ch, sys.p.subgrid_N_r + 2 * ch );
    const double physics_us =
        disp.timeBatched( [&]( StreamHandle s ) { jit.launch( phys, pm, 0, pshape, "autotune", 0, s, &overrides ); },
                          tuningOptions( sys ) ).median_us;

    // ---- summation kernel (SumToInput, one representative weight) ---- //
    KernelRuntime::Key sum;
    sum.family = KernelRuntime::Family::SumToInput;
    sum.stage = 1;
    sum.ch = int( ch );
    sum.complex_dt = sys.imag_time_amplitude != 0.0;
    sum.stochastic = sys.use_stochastic;
    sum.reservoir = sys.use_reservoir;
    sum.weights = { 1.0 };
    // C1 subplan 07: select the system summation hook for the primary
    // wavefunction component so the timed kernel includes the hook arithmetic.
    // Derived from the active document (the matrix registry is not built yet at
    // autotune time).
    {
        const System::SystemDocument& doc = System::activeDocument();
        for ( int ci : doc.stateMatrices() ) {
            const std::string& n = doc.matrices[(std::size_t)ci].name;
            if ( n == "n" || n.rfind( "n_", 0 ) == 0 ) continue;
            if ( n.find( "minus" ) != std::string::npos ) continue;
            sum.hook_target = n;
            break;
        }
    }
    jit.kernelSync( sum );

    KernelRuntime::MatrixBindings sm;
    sm.emplace( "in", DSL::SlangBuffer{ cbase, stage_stride } );
    sm.emplace( "out", DSL::SlangBuffer{ cbase, stage_stride } );
    sm.emplace( "k", DSL::SlangBuffer{ cbase, stage_stride } );
    if ( sys.use_stochastic )
        sm.emplace( "dW", DSL::SlangBuffer{ rbase, stage_stride } );
    if ( sys.use_reservoir ) {
        sm.emplace( "in_n", DSL::SlangBuffer{ cbase, stage_stride } );
        sm.emplace( "in_n_plus", DSL::SlangBuffer{ cbase, stage_stride } );
        sm.emplace( "in_n_minus", DSL::SlangBuffer{ cbase, stage_stride } );
    }
    // The summation kernel processes kSummationElementsPerThread elements per
    // thread, so it is launched over ceil(domain/ept) threads — NOT the physics
    // shape. Timing it with the physics shape would launch up to 2x the threads
    // (half of them immediately out of range), overstating the summation cost.
    const Type::uint32 sum_domain = ( sys.p.subgrid_N_c + 2 * ch ) * ( sys.p.subgrid_N_r + 2 * ch );
    const Type::uint32 sum_ept = Type::uint32( DSL::kSummationElementsPerThread );
    const LaunchShape sshape = defaultLaunchShape( sys.block_size, ( sum_domain + sum_ept - 1 ) / sum_ept );
    const double sum_us = disp.timeBatched( [&]( StreamHandle s ) { jit.launch( sum, sm, 0, sshape, "autotune", 0, s ); },
                                            tuningOptions( sys ) ).median_us;

    // ---- halo sync (whole grid, once per step) ---- //
    // The halo_sync kernel bakes the map length into its source (emitKernel
    // reads matrix.halo_map.size()), so the candidate's map must be installed
    // BEFORE kernelSync. initializeHaloMap overwrites it later in
    // Solver::initialize, so no stale state survives.
    double halo_us = 0.0;
    const std::vector<int> halo_map = buildHaloMap( sys.p.subgrid_N_r, sys.p.subgrid_N_c, halo );
    if ( !halo_map.empty() ) {
        // Upload the candidate's halo map so the timed halo kernel sees the
        // right geometry; initializeHaloMap overwrites it again later.
        solver_.matrix.halo_map_host = halo_map;
        solver_.matrix.halo_map.ensure( solver_.dispatcher(), DSL::VectorType::Int32, halo_map.size(), "halo_map" );
        solver_.matrix.halo_map.fromHost( halo_map.data(), halo_map.size() * sizeof( int ) );

        KernelRuntime::Key halo_key;
        halo_key.family = KernelRuntime::Family::HaloSync;
        halo_key.elem = KernelRuntime::Elem::Complex;
        jit.kernelSync( halo_key );

        auto sbuf = disp.getBuffer( S * sizeof( void* ),
                                    BufferPersistence::PersistentDevice, "autotune_subgrids" );
        // Staged host-side and uploaded with copyIn rather than written through
        // Buffer::hostPtr() + set(): copyIn is the one transfer path every
        // backend implements identically, and it does not depend on the buffer
        // keeping a host mirror. Mirrors DeviceMatrix::rebuildSubgridPointers.
        std::vector<void*> ptrs( S, const_cast<void*>( cbase ) );
        sbuf->copyIn( 0, ptrs.size() * sizeof( void* ), ptrs.data() );

        KernelRuntime::MatrixBindings hm;
        hm.emplace( "subgrids", DSL::SlangBuffer{ address_of( sbuf ), S } );
        hm.emplace( "halo_map", DSL::SlangBuffer{ solver_.matrix.halo_map.devicePtr(), halo_map.size() } );

        const Type::uint32 halo_entries = Type::uint32( halo_map.size() / kHaloMapStride );
        const LaunchShape hshape = defaultLaunchShape( sys.block_size, halo_entries * S );
        halo_us = disp.timeBatched( [&]( StreamHandle s ) { jit.launch( halo_key, hm, 0, hshape, "autotune", 0, s ); },
                                    tuningOptions( sys ) ).median_us;
    }

    // Full per-step proxy: halo sync once, then per subgrid k_max physics +
    // k_max summation launches (matches a real RK step's launch sequence).
    return halo_us + double( S ) * double( solver_.maximum_k_used() ) * ( physics_us + sum_us );
}

// Cache

// Deterministic per-config identity: toolchain (device/driver/arch/genver) +
// precision + grid + halo + feature flags + iterator (k_max + RK-vs-SSFM
// representative kernel) + the effective sweep-space restrictions (a run that
// pinned an axis must not reuse a result tuned under the full space). Baked
// scalar VALUES are deliberately absent — they only recompile the kernel, they
// do not change which launch shape wins.
std::string Autotuner::cacheKey() const {
    const auto& sys = solver_.system;
    const auto& tool = solver_.dispatcher().jit().toolchain();

    std::string s = DSL::jitToolchainTag( backendTag(), tool.arch_flag, tool.device_name, tool.driver_version );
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

// Apply

void Autotuner::applyResult( const Result& r ) {
    if ( !solver_.system.block_size_explicit ) solver_.system.block_size = r.block_size;
    if ( !solver_.system.subgrids_explicit ) {
        solver_.system.p.subgrids_columns = r.subgrid_cols;
        solver_.system.p.subgrids_rows = r.subgrid_rows;
    }
    PHOENIX::print::info( "Autotuned: block_size=" + std::to_string( solver_.system.block_size )
                                        + "  subgrids=" + std::to_string( solver_.system.p.subgrids_columns )
                                        + "x" + std::to_string( solver_.system.p.subgrids_rows ) );
}

void Autotuner::writeReport( const Result& chosen, const std::vector<Timing>& rows, bool from_cache ) const {
    const auto& sys = solver_.system;
    const auto& tool = solver_.dispatcher().jit().toolchain();

    // Same default as --debug path / --harness path: the run's own --path, so the
    // report sits next to the data it describes. A given value is used as-is.
    const std::string dir = sys.autotune.path.empty() ? sys.filehandler.outputPath : sys.autotune.path;

    try {
        if ( !dir.empty() ) std::filesystem::create_directories( dir );
        const std::string file = ( std::filesystem::path( dir ) / "autotune.txt" ).string();
        std::ofstream out( file );
        if ( !out ) {
            PHOENIX::print::warn( "Autotune: could not write the report to " + file );
            return;
        }

        out << "PHOENIX autotune report\n";
        out << "=======================\n\n";

        // The conditions the result is valid FOR. Without these the file is just
        // three numbers: a block size tuned for another grid or another device is
        // not merely suboptimal, it is meaningless. These are exactly the fields
        // that make up the cache key.
        out << "Conditions\n";
        out << "  backend            : " << backendTag() << "\n";
        out << "  device             : " << tool.device_name << "\n";
        out << "  driver / arch      : " << tool.driver_version << " / " << tool.arch_flag << "\n";
        out << "  precision          : " << DSL::precisionCeilingName( sys.precision ) << "\n";
        out << "  grid               : " << sys.p.N_c << " x " << sys.p.N_r << "  (halo " << sys.p.halo_size << ")\n";
        out << "  iterator           : " << sys.iterator << "  (k_max " << solver_.maximum_k_used() << ")\n";
        out << "  features           : tetm=" << int( sys.use_twin_mode ) << " reservoir=" << int( sys.use_reservoir )
            << " pulse=" << int( sys.use_pulses ) << " pump=" << int( sys.use_pumps )
            << " potential=" << int( sys.use_potentials ) << " stochastic=" << int( sys.use_stochastic ) << "\n";
        out << "  cache key          : " << cacheKey() << "\n\n";

        out << "Result\n";
        out << "  block size         : " << chosen.block_size
            << ( sys.block_size_explicit ? "   (frozen by --blocksize, not tuned)" : "" ) << "\n";
        out << "  subgrids           : " << chosen.subgrid_cols << " x " << chosen.subgrid_rows
            << ( sys.subgrids_explicit ? "   (frozen by --sg, not tuned)" : "" ) << "\n";
        out << "  source             : " << ( from_cache ? "cached from an earlier run" : "measured by this run" ) << "\n\n";

        if ( rows.empty() ) {
            // Not an empty table: there genuinely was no sweep, and saying so is
            // what stops the file being read as "these were all equally fast".
            out << "No sweep was run - the configuration above came from the tuning cache.\n";
            out << "Re-run with `--autotune force` to measure it again and replace the cached value.\n";
        } else {
            out << "Sweep (" << sys.autotune.warmup << " warm-up + " << sys.autotune.reps
                << " timed replays of a batched launch per kernel, median)\n";
            out << "  each replay runs the kernel in a batch and divides, so the number is the\n"
                   "  kernel alone -- the backend's per-submit cost is amortised, not subtracted\n";
            out << "  the proxy is one full step: t_halo + subgrids * k_max * (t_physics + t_sum)\n\n";
            out << "    block   subgrids     proxy us/step   vs best\n";

            double best = rows.front().proxy_us;
            for ( const auto& r : rows ) best = std::min( best, r.proxy_us );

            for ( const auto& r : rows ) {
                const std::string grid = std::to_string( r.candidate.cols ) + "x" + std::to_string( r.candidate.rows );
                const bool is_best = ( r.proxy_us <= best );
                out << "    " << std::setw( 5 ) << r.candidate.block
                    << "   " << std::setw( 8 ) << grid
                    << "   " << std::setw( 13 ) << std::fixed << std::setprecision( 2 ) << r.proxy_us
                    << "   " << std::setw( 6 ) << std::fixed << std::setprecision( 2 )
                    << ( best > 0.0 ? r.proxy_us / best : 1.0 ) << "x"
                    << ( is_best ? "   <-- chosen" : "" ) << "\n";
            }
        }

        out << "\nThe machine-readable result lives in the JIT disk cache; this file is a record.\n";
        out.close();

        PHOENIX::print::info( "Autotune report written to " + file, PHOENIX::print::Style::Secondary );
    } catch ( const std::exception& e ) {
        // A report is a courtesy. Failing to write it must not cost the run the
        // tuning it just paid for.
        PHOENIX::print::warn( std::string( "Autotune: report not written (" ) + e.what() + ")" );
    }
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
        // `--autotune force` skips the LOOKUP but not the store below, so a
        // forced sweep refreshes the cached answer rather than bypassing the
        // cache for good. Either path says which one it took, so a run that
        // "did not seem to tune" can be told apart from one that reused a value.
        if ( sys.autotune.force ) {
            PHOENIX::print::info( "Autotune: forced fresh sweep (ignoring cached configuration)", PHOENIX::print::Style::Secondary );
        } else {
            Result cached;
            if ( loadCached( cached ) ) {
                PHOENIX::print::info( "Autotune: using cached configuration", PHOENIX::print::Style::Secondary );
                applyResult( cached );
                writeReport( cached, {}, /*from_cache=*/true );
                return;
            }
        }

        const auto cands = candidates();
        if ( cands.size() <= 1 ) return; // nothing to choose between

        PHOENIX::print::info( "Autotuning " + std::to_string( cands.size() )
                                            + " launch configurations..." );

        // Sweep. Compare against the current config too, so tuning can only
        // improve (or confirm) the status quo.
        double best_us = -1.0;
        Result best;
        std::vector<Timing> rows;
        rows.reserve( cands.size() );
        for ( const auto& c : cands ) {
            const double proxy = timeCandidate( c );
            rows.push_back( { c, proxy } );
            PHOENIX::print::info( "  autotune: block=" + std::to_string( c.block )
                                                + "  subgrids=" + std::to_string( c.cols ) + "x" + std::to_string( c.rows )
                                                + "  proxy=" + CLIO::to_str( proxy ) + " us/step", PHOENIX::print::Style::Secondary );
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
        writeReport( best, rows, /*from_cache=*/false );
    } catch ( const std::exception& e ) {
        // Best-effort: a tuning failure (compile error, toolchain hiccup) must
        // never break the run — the current launch config stays in place.
        PHOENIX::print::warn( std::string( "Autotune skipped: " ) + e.what() );
        sys.block_size = block_before;
        sys.p.subgrids_columns = cols_before;
        sys.p.subgrids_rows = rows_before;
        solver_.dispatcher().jit().invalidate();
    }
}

} // namespace PHOENIX
