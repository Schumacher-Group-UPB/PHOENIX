// Autotuner implementation (include/backend/autotuner.hpp) — the backend-agnostic
// half. Sweeps candidate {block size, subgrid layout} pairs for the current
// {device, driver, precision, grid, feature flags}, times a full per-step proxy
// per candidate, and persists the winner in the JIT disk cache. Host-compiled;
// the backend-specific parts are the virtuals declared in the header. Runs
// inside Solver::initialize BEFORE the subgrid geometry derivation so the
// winning layout flows into the real matrix allocation and halo map.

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
#include "system/definition/matrix_registry.hpp"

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

Autotuner::Autotuner( Solver& solver ) : solver_( solver ) {}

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
// (calculateAuto / --solver subgrid guarantee divisibility). The currently configured layout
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
    // The layout axis is frozen for fused/auto: calculateAuto() pins those runs
    // to a 1x1 layout (fused tiles internally anyway), and letting the sweep
    // re-introduce a split would only stack halo work on the tile overlap. An
    // explicit `--solver ... subgrid` also freezes it, as before.
    const auto mode = solver_.system.execution_mode;
    const bool tune_layout = !solver_.system.subgrids_explicit &&
                             mode != ExecutionMode::Fused && mode != ExecutionMode::Auto;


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

// Set the candidate config on the solver and time the full per-step proxy:
//   t_step = t_halo + S * k_max * (t_physics + t_sum)      (RK, S = subgrids)
//   t_step = t_nonlinear                                   (SSFM, full-grid)
// `t_physics`/`t_sum` are per-subgrid; the proxy scales by the subgrid count
// and the stage count, which is what a real step launches.
Autotuner::StepTiming Autotuner::timeCandidate( const Candidate& c ) {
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
    // envelopes, not the (not-yet-filled) oscillation device buffers, so the
    // timed kernel sees the real loop bounds. One `n_<slot>` per declared
    // `& envelope` matrix. Only relevant for unbaked (default) runs; -bake emits
    // them as immediates at scalarValue().
    std::map<std::string, KernelRuntime::ScalarValue> overrides;
    size_t max_env_groups = 1;
    for ( const System::EnvelopeSlot& s : sys.envelope_registry.slots() ) {
        if ( !s.envelope ) continue;
        const double g = double( s.envelope->groupSize() );
        overrides["n_" + s.name] = KernelRuntime::ScalarValue( g, 0.0 );
        max_env_groups = std::max<size_t>( max_env_groups, size_t( s.envelope->groupSize() ) );
    }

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
        const size_t max_groups = max_env_groups;
        auto cbuf = disp.getBuffer( max_groups * full * DSL::vectorTypeSize( DSL::VectorType::Complex64 ),
                                    BufferPersistence::PersistentDevice, "autotune_c" );
        auto rbuf = disp.getBuffer( max_groups * full * DSL::vectorTypeSize( DSL::VectorType::Float64 ),
                                    BufferPersistence::PersistentDevice, "autotune_r" );

        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::Nonlinear;
        jit.kernelSync( key );

        KernelRuntime::MatrixBindings m;
        // The SSFM kernels bind `in_<component>`/`out_<component>` over the
        // declared state list.
        for ( int ci : System::activeDocument().stateMatrices() ) {
            const std::string& cn = System::activeDocument().matrices[(std::size_t)ci].name;
            m.emplace( "in_" + cn, DSL::SlangBuffer{ address_of( cbuf ), full } );
            m.emplace( "out_" + cn, DSL::SlangBuffer{ address_of( cbuf ), full } );
        }
        // One binding per declared `& envelope` matrix plus its auto
        // `<slot>_amp` pair. All complex names share the complex scratch,
        // all real names the real scratch (timing proxy; data never read).
        for ( const System::EnvelopeSlot& s : sys.envelope_registry.slots() ) {
            m.emplace( s.name, DSL::SlangBuffer{ address_of( s.is_complex ? cbuf : rbuf ), max_groups * full } );
            m.emplace( s.name + "_amp", DSL::SlangBuffer{ address_of( cbuf ), max_groups } );
            m.emplace( s.name + "_amp_next", DSL::SlangBuffer{ address_of( cbuf ), max_groups } );
        }
        // Every declared `& regen` noise field is bound by its declared name
        // (the GP bodies call theirs `dW`). Driven by the declared slot list,
        // not a literal name, so a renamed/absent field is handled correctly.
        for ( const System::MatrixSlot& slot : solver_.matrix.registry().slots() ) {
            if ( !( slot.regen && slot.random ) ) continue;
            m.emplace( slot.name,
                       DSL::SlangBuffer{ address_of( slot.complex_family ? cbuf : rbuf ), full } );
        }

        const LaunchShape shape = defaultLaunchShape( sys.block_size, sys.p.N_c, sys.p.N_r );
        StepTiming t;
        t.physics_us = disp.timeBatched( [&]( StreamHandle s ) { jit.launch( key, m, 0, shape, "autotune", 0, s, &overrides ); },
                                         tuningOptions( sys ) ).median_us;
        t.proxy_us = t.physics_us;
        t.subgrids = int( S );
        t.k_max = int( solver_.maximum_k_used() );
        return t;
    }

    const Type::uint32 ch = halo > 0 ? halo - 1 : 0; // currentHaloFor(halo, 1)
    const size_t max_groups = max_env_groups;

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

    KernelRuntime::Key phys;
    phys.family = KernelRuntime::Family::Physics;
    phys.stage = 1;
    phys.ch = int( ch );
    phys.w = 0.0;
    jit.kernelSync( phys );

    KernelRuntime::MatrixBindings pm;
    // The physics kernel binds `in_<component>`/`out_<component>` over the
    // declared state list.
    for ( int ci : System::activeDocument().stateMatrices() ) {
        const std::string& cn = System::activeDocument().matrices[(std::size_t)ci].name;
        pm.emplace( "in_" + cn, DSL::SlangBuffer{ cbase, stage_stride } );
        pm.emplace( "out_" + cn, DSL::SlangBuffer{ cbase, stage_stride } );
    }
    // One binding per declared `& envelope` matrix plus its auto
    // `<slot>_amp` pair (timing proxy; data never read).
    for ( const System::EnvelopeSlot& s : sys.envelope_registry.slots() ) {
        const size_t g = s.envelope ? size_t( s.envelope->groupSize() ) : 1;
        pm.emplace( s.name, DSL::SlangBuffer{ s.is_complex ? cbase : rbase, g * stage_stride } );
        pm.emplace( s.name + "_amp", DSL::SlangBuffer{ cbase, g } );
        pm.emplace( s.name + "_amp_next", DSL::SlangBuffer{ cbase, g } );
    }
    // Regen noise fields are referenced by their declared names.
    for ( const System::MatrixDecl& m : System::activeDocument().matrices ) {
        if ( !m.regen ) continue;
        bool random = false;
        for ( const System::InitLayer& l : m.init )
            if ( l.kind == System::InitKind::Random ) { random = true; break; }
        if ( random ) pm.emplace( m.name, DSL::SlangBuffer{ cbase, stage_stride } );
    }

    const LaunchShape pshape = defaultLaunchShape( sys.block_size, sys.p.subgrid_N_c + 2 * ch, sys.p.subgrid_N_r + 2 * ch );
    const double physics_us =
        disp.timeBatched( [&]( StreamHandle s ) { jit.launch( phys, pm, 0, pshape, "autotune", 0, s, &overrides ); },
                          tuningOptions( sys ) ).median_us;

    KernelRuntime::Key sum;
    sum.family = KernelRuntime::Family::SumToInput;
    sum.stage = 1;
    sum.ch = int( ch );
    sum.complex_dt = sys.imag_time_amplitude != 0.0;
    sum.weights = { 1.0 };
    // Select the system summation hook for the primary wavefunction component so
    // the timed kernel includes the hook arithmetic. Derived from the active
    // document (the matrix registry is not built yet at autotune time).
    {
        const System::SystemDocument& doc = System::activeDocument();
        for ( int ci : doc.stateMatrices() ) {
            const System::MatrixDecl& d = doc.matrices[(std::size_t)ci];
            if ( d.error_exclude ) continue;
            sum.hook_target = d.name;
            break;
        }
    }
    jit.kernelSync( sum );

    KernelRuntime::MatrixBindings sm;
    sm.emplace( "in", DSL::SlangBuffer{ cbase, stage_stride } );
    sm.emplace( "out", DSL::SlangBuffer{ cbase, stage_stride } );
    sm.emplace( "k", DSL::SlangBuffer{ cbase, stage_stride } );
    // Hook inputs: every declared state component's `in_<name>` plus any regen
    // noise field, all bound as a superset (the hook declares only what it uses).
    for ( const System::MatrixDecl& m : System::activeDocument().matrices ) {
        if ( m.role == System::MatrixRole::State )
            sm.emplace( "in_" + m.name, DSL::SlangBuffer{ cbase, stage_stride } );
        if ( m.regen )
            for ( const System::InitLayer& l : m.init )
                if ( l.kind == System::InitKind::Random ) { sm.emplace( m.name, DSL::SlangBuffer{ rbase, stage_stride } ); break; }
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

    // The halo_sync kernel bakes the copy-list length into its source
    // (emitKernel reads matrix.halo_map.size()), so the candidate's list must be
    // installed BEFORE kernelSync. initializeHaloMap overwrites it later in
    // Solver::initialize, so no stale state survives.
    double halo_us = 0.0;
    const std::vector<int> halo_map = buildHaloCopies( sys.p.subgrid_N_r, sys.p.subgrid_N_c, halo, c.cols, c.rows );
    if ( !halo_map.empty() ) {
        // Upload the candidate's copy list so the timed halo kernel sees the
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

        // One thread per copied element: the list already spans every subgrid.
        const Type::uint32 halo_entries = Type::uint32( halo_map.size() / kHaloCopyStride );
        const LaunchShape hshape = defaultLaunchShape( sys.block_size, halo_entries );
        halo_us = disp.timeBatched( [&]( StreamHandle s ) { jit.launch( halo_key, hm, 0, hshape, "autotune", 0, s ); },
                                    tuningOptions( sys ) ).median_us;
    }

    // Full per-step proxy: halo sync once, then per subgrid k_max physics +
    // k_max summation launches (matches a real RK step's launch sequence).
    StepTiming t;
    t.physics_us = physics_us;
    t.sum_us = sum_us;
    t.halo_us = halo_us;
    t.subgrids = int( S );
    t.k_max = int( solver_.maximum_k_used() );
    t.proxy_us = halo_us + double( S ) * double( t.k_max ) * ( physics_us + sum_us );
    return t;
}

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
    // The number of declared state matrices sizes the fused kernel's shared tiles,
    // so a system with a different component count must not reuse this result.
    s += "|nc" + std::to_string( System::activeDocument().stateMatrices().size() );
    // Feature identity: the evaluated guard define map, exactly what the
    // emitters bake (no hardcoded guard names).
    for ( const auto& [name, value] : sys.guard_defines ) s += "|" + name + std::to_string( value );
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
        out << "  features           :";
        for ( const auto& [name, value] : sys.guard_defines ) out << " " << name << "=" << value;
        out << "\n";
        out << "  cache key          : " << cacheKey() << "\n\n";

        out << "Result\n";
        out << "  block size         : " << chosen.block_size
            << ( sys.block_size_explicit ? "   (frozen by --solver blocksize, not tuned)" : "" ) << "\n";
        out << "  subgrids           : " << chosen.subgrid_cols << " x " << chosen.subgrid_rows
            << ( sys.subgrids_explicit ? "   (frozen by --solver subgrid, not tuned)" : "" ) << "\n";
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
        // subsequent runs). `--autotune force` skips the LOOKUP but not the store
        // below, so a forced sweep refreshes the cached answer rather than
        // bypassing the cache for good. Either path says which one it took, so a
        // run that "did not seem to tune" can be told apart from one that reused
        // a value.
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
            const double proxy = timeCandidate( c ).proxy_us;
            rows.push_back( { c, proxy } );
            PHOENIX::print::debug( "  autotune: block=" + std::to_string( c.block )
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

// ============================================================================
// Fused execution tuning (D1 subplan 09)
// ============================================================================

namespace {
// Fused must beat sequential by this fraction before an `auto` run chooses it.
// Below it the two are within measurement noise, and performance is priority #1,
// so the historical sequential path wins.
constexpr double kFusedMargin = 0.05;

// The fused codegen identity without a tile: plan + feature flags + component
// count. Shared by the tile sweep and the `--solver ... tile` fit validation, so the
// two can never disagree on what a tile is emitted against.
KernelRuntime::Key fusedBaseKeyFor( Solver& solver ) {
    auto& sys = solver.system;
    KernelRuntime::Key base;
    base.family = KernelRuntime::Family::FusedRK;
    base.components = int( System::activeDocument().stateMatrices().size() );
    base.complex_dt = sys.use_imaginary_time && sys.imag_time_amplitude != 0.0;
    base.fused_plan = solver.fixedStepPlan();
    return base;
}
} // namespace

std::string Autotuner::fusedCacheKey() const {
    // Reuse the launch-shape key (device/driver/precision/grid/halo/k_max/
    // features/overrides/components) and add the requested mode and the fixed
    // plan's action count (the plan is baked into the fused variant).
    const auto& sys = solver_.system;
    std::string s = cacheKey() + "|fx" + executionModeName( sys.execution_mode )
                    + "|pl" + std::to_string( solver_.fixedStepPlan().actions.size() );
    // An explicit tile override must not reuse a result tuned under the sweep.
    if ( sys.fused_tile_explicit )
        s += "|ftv" + std::to_string( sys.fused_tile_c ) + "," + std::to_string( sys.fused_tile_r );
    // JitCache uses the key verbatim as a file name, so it must be hex, not the
    // human-readable string (the `|` separators are not legal in a Windows path).
    return DSL::hex64( DSL::fnv1a64( s ) );
}

bool Autotuner::loadCachedFused( FusedResult& out ) const {
    DSL::JitCache* cache = solver_.dispatcher().jit().cache();
    if ( !cache ) return false;
    std::string text;
    if ( !cache->loadText( fusedCacheKey(), text ) ) return false;

    std::istringstream iss( text );
    std::string line;
    int tile_c = 0, tile_r = 0, fused = 0;
    while ( std::getline( iss, line ) ) {
        const auto eq = line.find( '=' );
        if ( eq == std::string::npos ) continue;
        const std::string key = line.substr( 0, eq );
        const int value = std::stoi( line.substr( eq + 1 ) );
        if ( key == "tile_c" ) tile_c = value;
        else if ( key == "tile_r" ) tile_r = value;
        else if ( key == "fused" ) fused = value;
    }
    out.fused = fused != 0;
    out.tile_c = tile_c;
    out.tile_r = tile_r;
    // A fused verdict must name a usable tile; anything else is a corrupt entry.
    if ( out.fused && ( out.tile_c < 1 || out.tile_r < 1 ) ) return false;
    return true;
}

void Autotuner::storeCachedFused( const FusedResult& r ) const {
    DSL::JitCache* cache = solver_.dispatcher().jit().cache();
    if ( !cache ) return;
    const std::string text = "fused=" + std::to_string( r.fused ? 1 : 0 ) + "\n"
                             + "tile_c=" + std::to_string( r.tile_c ) + "\n"
                             + "tile_r=" + std::to_string( r.tile_r ) + "\n";
    cache->storeText( fusedCacheKey(), text );
}

bool Autotuner::measureFusedExecution( ExecutionMode requested, FusedResult& out,
                                       std::vector<FusedTiming>& rows, double& seq_step_us, double& best_fused_us ) {
    auto& sys = solver_.system;
    auto& disp = solver_.dispatcher();
    auto& jit = disp.jit();

    const int sub_c = int( sys.p.subgrid_N_c );
    const int sub_r = int( sys.p.subgrid_N_r );
    const size_t stage_stride = sys.p.subgrid_N2_with_halo;

    // Sequential reference step (one subgrid, all stages) measured exactly the
    // way the launch-shape sweep measures a candidate, so the two are comparable.
    // Only `auto` needs it; an explicit `fused` takes the fastest tile outright.
    seq_step_us = 0.0;
    if ( requested == ExecutionMode::Auto ) {
        Candidate cur{ sys.block_size, sys.p.subgrids_columns, sys.p.subgrids_rows };
        const StepTiming seq = timeCandidate( cur );
        seq_step_us = double( seq.k_max ) * ( seq.physics_us + seq.sum_us );
    }

    const KernelRuntime::Key base = fusedBaseKeyFor( solver_ );

    const std::vector<std::pair<int, int>> tiles = jit.fusedTileCandidates( base );
    if ( tiles.empty() ) {
        out.fused = false;
        best_fused_us = 0.0;
        return false;
    }

    // An explicit `--solver ... tile` freezes the tile axis: sweep only the
    // requested tile, and only when it fits. A stale override that no longer
    // fits falls back to the full candidate set rather than failing the run.
    std::vector<std::pair<int, int>> sweep;
    if ( sys.fused_tile_explicit ) {
        const std::pair<int, int> forced{ int( sys.fused_tile_c ), int( sys.fused_tile_r ) };
        if ( std::find( tiles.begin(), tiles.end(), forced ) != tiles.end() ) {
            sweep.push_back( forced );
        } else {
            PHOENIX::print::warn( "Fused execution: --solver tile " + std::to_string( forced.first ) + "x"
                                  + std::to_string( forced.second )
                                  + " does not fit the shared-memory budget; using the fit probe." );
        }
    }
    if ( sweep.empty() ) {
        // Bound the sweep: each tile compiles a distinct fused variant. Keep the
        // largest few (halo amortisation) plus the smallest (best occupancy),
        // which is where the winner lives on a small subgrid.
        for ( std::size_t i = 0; i < tiles.size() && sweep.size() < 5; ++i ) sweep.push_back( tiles[i] );
        if ( tiles.size() > sweep.size() && tiles.back() != sweep.back() ) sweep.push_back( tiles.back() );
    }

    // Scratch buffers (the timing proxy never reads the data back): all complex
    // names bind cbase, all real names rbase — same convention as timeCandidate.
    std::map<std::string, KernelRuntime::ScalarValue> overrides;
    size_t max_groups = 1;
    for ( const System::EnvelopeSlot& s : sys.envelope_registry.slots() ) {
        if ( !s.envelope ) continue;
        const double g = double( s.envelope->groupSize() );
        overrides["n_" + s.name] = KernelRuntime::ScalarValue( g, 0.0 );
        max_groups = std::max<size_t>( max_groups, size_t( s.envelope->groupSize() ) );
    }

    const DSL::VectorType complex_elem = sys.precision == DSL::PrecisionCeiling::FP64
                                             ? DSL::VectorType::Complex64
                                             : DSL::VectorType::Complex32;
    auto cbuf = disp.getBuffer( max_groups * stage_stride * DSL::vectorTypeSize( complex_elem ),
                                BufferPersistence::PersistentDevice, "autotune_fused_c" );
    auto rbuf = disp.getBuffer( max_groups * stage_stride * sizeof( double ),
                                BufferPersistence::PersistentDevice, "autotune_fused_r" );
    const auto address_of = []( const std::unique_ptr<Buffer>& b ) -> void* {
        return reinterpret_cast<void*>( b->deviceAddress() );
    };
    const void* cbase = address_of( cbuf );
    const void* rbase = address_of( rbuf );

    // The snapshot copy the fused step records before its kernel: include it so
    // the number is a real per-step cost, not just the fused launch.
    KernelRuntime::Key copyk;
    copyk.family = KernelRuntime::Family::BandwidthProbe;
    copyk.elem = KernelRuntime::Elem::Complex;
    copyk.n = int( stage_stride );
    jit.kernelSync( copyk );
    KernelRuntime::MatrixBindings copy_m;
    copy_m.emplace( "in", DSL::SlangBuffer{ cbase, stage_stride } );
    copy_m.emplace( "out", DSL::SlangBuffer{ cbase, stage_stride } );
    const LaunchShape copy_shape = defaultLaunchShape( sys.block_size, Type::uint32( stage_stride ) );
    const int copies = int( System::activeDocument().stateMatrices().size() );

    double best = -1.0;
    int best_c = 0, best_r = 0;
    for ( const auto& [tc, tr] : sweep ) {
        KernelRuntime::Key key = base;
        key.fused_tile_c = tc;
        key.fused_tile_r = tr;
        // Compile the EXACT variant so the timing is its own, not an async
        // fallback's (same reason timeCandidate() calls kernelSync).
        jit.kernelSync( key );

        KernelRuntime::MatrixBindings m;
        for ( int ci : System::activeDocument().stateMatrices() ) {
            const std::string& cn = System::activeDocument().matrices[(std::size_t)ci].name;
            m.emplace( "in_" + cn, DSL::SlangBuffer{ cbase, stage_stride } );
            m.emplace( "out_" + cn, DSL::SlangBuffer{ cbase, stage_stride } );
        }
        for ( const System::EnvelopeSlot& s : sys.envelope_registry.slots() ) {
            const size_t g = s.envelope ? size_t( s.envelope->groupSize() ) : 1;
            m.emplace( s.name, DSL::SlangBuffer{ s.is_complex ? cbase : rbase, g * stage_stride } );
            m.emplace( s.name + "_amp", DSL::SlangBuffer{ cbase, g } );
            m.emplace( s.name + "_amp_next", DSL::SlangBuffer{ cbase, g } );
        }
        // Declared `& regen` noise fields, bound by their declared name (see the
        // SSFM candidate above): complex fields share cbase, real fields rbase.
        for ( const System::MatrixSlot& slot : solver_.matrix.registry().slots() ) {
            if ( !( slot.regen && slot.random ) ) continue;
            m.emplace( slot.name, DSL::SlangBuffer{ slot.complex_family ? cbase : rbase, stage_stride } );
        }

        const int blocks_c = ( sub_c + tc - 1 ) / tc;
        const int blocks_r = ( sub_r + tr - 1 ) / tr;
        LaunchShape shape;
        shape.bx = sys.block_size;
        shape.gx = Type::uint32( blocks_c * blocks_r );

        const double us = disp.timeBatched(
            [&]( StreamHandle s ) {
                for ( int i = 0; i < copies; ++i )
                    jit.launch( copyk, copy_m, 0, copy_shape, "autotune fused copy", 0, s );
                jit.launch( key, m, 0, shape, "autotune fused", 0, s, &overrides );
            },
            tuningOptions( sys ) ).median_us;

        rows.push_back( { tc, tr, us } );
        PHOENIX::print::debug( "  autotune fused: tile=" + std::to_string( tc ) + "x" + std::to_string( tr )
                                                   + "  step=" + CLIO::to_str( us ) + " us", PHOENIX::print::Style::Secondary );
        if ( best < 0.0 || us < best ) {
            best = us;
            best_c = tc;
            best_r = tr;
        }
    }
    best_fused_us = best;

    out.fused = ( requested == ExecutionMode::Fused ) || ( best < seq_step_us * ( 1.0 - kFusedMargin ) );
    out.tile_c = out.fused ? best_c : 0;
    out.tile_r = out.fused ? best_r : 0;
    return true;
}

void Autotuner::applyFusedResult( const FusedResult& r, ExecutionMode requested ) {
    auto& sys = solver_.system;
    if ( r.fused ) {
        sys.execution_mode = ExecutionMode::Fused;
        solver_.dispatcher().setFusedTile( r.tile_c, r.tile_r );
        PHOENIX::print::info( "Autotuned: fused execution, tile " + std::to_string( r.tile_c )
                                           + "x" + std::to_string( r.tile_r ) );
    } else if ( requested == ExecutionMode::Auto ) {
        sys.execution_mode = ExecutionMode::Sequential;
        PHOENIX::print::info( "Autotuned: sequential execution (fused was not faster)." );
    }
    // Explicit Fused with no fitting tile: keep the mode and let the strategy's
    // own no-fit probe print the note and fall back at plan-record time.
}

void Autotuner::writeFusedReport( const FusedResult& r, const std::vector<FusedTiming>& rows,
                                  double seq_step_us, double best_fused_us, bool from_cache ) const {
    const auto& sys = solver_.system;
    const auto& tool = solver_.dispatcher().jit().toolchain();
    const std::string dir = sys.autotune.path.empty() ? sys.filehandler.outputPath : sys.autotune.path;

    try {
        if ( !dir.empty() ) std::filesystem::create_directories( dir );
        const std::string file = ( std::filesystem::path( dir ) / "autotune_fused.txt" ).string();
        std::ofstream out( file );
        if ( !out ) {
            PHOENIX::print::warn( "Autotune: could not write the fused report to " + file );
            return;
        }

        out << "PHOENIX fused-execution autotune report\n";
        out << "=======================================\n\n";
        out << "Conditions\n";
        out << "  backend            : " << backendTag() << "\n";
        out << "  device             : " << tool.device_name << "\n";
        out << "  precision          : " << DSL::precisionCeilingName( sys.precision ) << "\n";
        out << "  grid               : " << sys.p.N_c << " x " << sys.p.N_r << "  (halo " << sys.p.halo_size << ")\n";
        out << "  iterator           : " << sys.iterator << "  (k_max " << solver_.maximum_k_used() << ")\n";
        out << "  final mode         : " << executionModeName( sys.execution_mode ) << "\n";
        out << "  cache key          : " << fusedCacheKey() << "\n\n";

        out << "Result\n";
        out << "  execution          : " << ( r.fused ? "fused" : "sequential" ) << "\n";
        if ( r.fused )
            out << "  tile               : " << r.tile_c << " x " << r.tile_r << "\n";
        out << "  source             : " << ( from_cache ? "cached from an earlier run" : "measured by this run" ) << "\n\n";

        if ( rows.empty() ) {
            out << "No sweep was run - the configuration above came from the tuning cache.\n";
            out << "Re-run with `--autotune force` to measure it again.\n";
        } else {
            out << "Sequential subgrid step : " << std::fixed << std::setprecision( 2 ) << seq_step_us << " us\n";
            out << "Best fused subgrid step : " << std::fixed << std::setprecision( 2 ) << best_fused_us << " us\n\n";
            out << "  tile       fused us/subgrid   vs best\n";
            for ( const auto& t : rows ) {
                const std::string tile = std::to_string( t.tile_c ) + "x" + std::to_string( t.tile_r );
                out << "  " << std::setw( 8 ) << tile
                    << "   " << std::setw( 16 ) << std::fixed << std::setprecision( 2 ) << t.us
                    << "   " << std::setw( 7 ) << std::fixed << std::setprecision( 2 )
                    << ( best_fused_us > 0.0 ? t.us / best_fused_us : 1.0 ) << "x"
                    << ( r.fused && t.tile_c == r.tile_c && t.tile_r == r.tile_r ? "   <-- chosen" : "" ) << "\n";
            }
            out << "\n`auto` chooses fused only when the best fused step beats the sequential\n";
            out << "step by more than " << int( kFusedMargin * 100.0 ) << "%; an explicit `--solver <scheme> fused` "
                   "always keeps fused.\n";
        }
        out.close();
        PHOENIX::print::info( "Fused autotune report written to " + file, PHOENIX::print::Style::Secondary );
    } catch ( const std::exception& e ) {
        PHOENIX::print::warn( std::string( "Autotune (fused): report not written (" ) + e.what() + ")" );
    }
}

void Autotuner::applyExecutionMode() {
    auto& sys = solver_.system;

    if ( sys.execution_mode == ExecutionMode::Sequential ) return;

    const bool forced_tile = sys.fused_tile_explicit && sys.execution_mode == ExecutionMode::Fused;

    // `auto` without the autotuner has no measurement to act on: fall back to the
    // DEFAULT mode (fused), not to the slower baseline, so `auto` with no
    // `--autotune` behaves like leaving the mode out entirely.
    if ( !sys.autotune.enabled && sys.execution_mode == ExecutionMode::Auto ) {
        PHOENIX::print::info( "Auto execution without --autotune: using the default (fused).", PHOENIX::print::Style::Secondary );
        sys.execution_mode = ExecutionMode::Fused;
        return;
    }

    // An explicit `--solver ... tile` with tuning off freezes the tile without a
    // timing sweep: validate it and select it. An over-budget value is refused
    // and the plan-record fit probe decides instead.
    if ( forced_tile && !sys.autotune.enabled ) {
        auto& jit = solver_.dispatcher().jit();
        const int tc = int( sys.fused_tile_c ), tr = int( sys.fused_tile_r );
        if ( jit.fusedTileFits( fusedBaseKeyFor( solver_ ), tc, tr ) ) {
            solver_.dispatcher().setFusedTile( tc, tr );
            PHOENIX::print::info( "Fused execution: using --solver tile " + std::to_string( tc ) + "x" + std::to_string( tr ) );
        } else {
            PHOENIX::print::warn( "Fused execution: --solver tile " + std::to_string( tc ) + "x" + std::to_string( tr )
                                  + " does not fit the shared-memory budget; using the fit probe." );
        }
        return;
    }

    if ( !sys.autotune.enabled ) return; // explicit fused; the fit probe decides

    const ExecutionMode requested = sys.execution_mode; // Fused | Auto
    // Tuning results are only cached when tuning is on; a forced tile run with
    // --autotune off still validates/applies, it just leaves the cache alone.
    DSL::JitCache* cache = sys.autotune.enabled ? solver_.dispatcher().jit().cache() : nullptr;

    try {
        FusedResult r;
        std::vector<FusedTiming> rows;
        double seq_step_us = 0.0, best_fused_us = 0.0;
        bool from_cache = false;

        if ( cache && !sys.autotune.force && loadCachedFused( r ) ) {
            from_cache = true;
            PHOENIX::print::info( "Autotune: using cached fused execution configuration", PHOENIX::print::Style::Secondary );
        } else {
            if ( !measureFusedExecution( requested, r, rows, seq_step_us, best_fused_us ) ) {
                PHOENIX::print::info( "Autotune: no fused tile fits this configuration; keeping the sequential path.", PHOENIX::print::Style::Secondary );
                if ( requested == ExecutionMode::Auto ) sys.execution_mode = ExecutionMode::Sequential;
                solver_.dispatcher().jit().invalidate();
                return;
            }
            if ( cache ) storeCachedFused( r );
        }

        applyFusedResult( r, requested );
        // The sweep built scratch arglists that point at buffers freed above.
        // Drop them (compiled kernels stay installed) before the first real plan.
        solver_.dispatcher().jit().invalidate();
        if ( sys.autotune.enabled )
            writeFusedReport( r, rows, seq_step_us, best_fused_us, from_cache );
    } catch ( const std::exception& e ) {
        // Best-effort: a tuning failure must not break the run. Keep the mode the
        // user asked for; the strategy's own fallback still protects it.
        PHOENIX::print::warn( std::string( "Autotune (fused) skipped: " ) + e.what() );
        solver_.dispatcher().jit().invalidate();
    }
}

} // namespace PHOENIX
