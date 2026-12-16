/**
 * @file autotuner.cpp
 * @brief The backend-agnostic half of the launch-shape autotuner.
 *
 * Sweeps {block size, subgrid layout} pairs against a timed per-step proxy and persists the winner
 * in the JIT disk cache; the backend-specific parts are the virtuals declared in the header.
 */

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
#include "backend/dispatcher_steps.hpp"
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

/**
 * @brief The sweep's timing options, from the run's --autotune warmup and reps.
 * The batch length is fixed rather than exposed: it is not a sample count (`reps` is), it only has
 * to be large enough that one submit divided by it is negligible against a kernel.
 * @param[in] sys [const SystemParameters&] Run settings supplying the autotune warmup and sample counts.
 * @return [KernelTiming::Options] Warmup, batch and rep counts for the sweep.
 */
KernelTiming::Options tuningOptions( const SystemParameters& sys ) {
    KernelTiming::Options opts;
    opts.warmup = std::max( 0, sys.autotune.warmup );
    opts.reps = std::max( 1, sys.autotune.reps );
    opts.batch = 32;
    return opts;
}

}

Autotuner::Autotuner( Solver& solver ) : solver_( solver ) {}

std::vector<Type::uint32> Autotuner::blockCandidates() const {
    const auto& cfg = solver_.system.autotune;
    std::vector<Type::uint32> out;

    const Type::uint32 max_threads = maxThreadsPerBlock();

    for ( Type::uint32 b : cfg.block_sizes ) {
        if ( b >= 32 && b <= max_threads ) out.push_back( b );
    }
    if ( out.empty() ) out.push_back( solver_.system.block_size );
    std::sort( out.begin(), out.end() );
    out.erase( std::unique( out.begin(), out.end() ), out.end() );
    return out;
}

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

    if ( unique.size() > 5 ) unique.resize( 5 );

    return unique;
}

std::vector<Autotuner::Candidate> Autotuner::candidates() const {
    const auto blocks = blockCandidates();
    const auto layouts = subgridCandidates();
    const bool tune_blocks = !solver_.system.block_size_explicit;
    const auto mode = solver_.system.execution_mode;
    const bool tune_layout = !solver_.system.subgrids_explicit && solver_.system.zones.empty() &&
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

Autotuner::StepTiming Autotuner::timeCandidate( const Candidate& c ) {
    auto& sys = solver_.system;
    auto& jit = solver_.dispatcher().jit();

    sys.block_size = c.block;
    sys.p.subgrids_columns = c.cols;
    sys.p.subgrids_rows = c.rows;
    deriveSubgridGeometry( sys.p );

    const Type::uint32 S = c.cols * c.rows;
    const Type::uint32 halo = sys.p.halo_size;
    const Type::uint32 stage_stride = sys.p.subgrid_N2_with_halo;
    const bool is_ssfm = halo == 0;

    std::map<std::string, KernelRuntime::ScalarValue> overrides;
    size_t max_env_groups = 1;
    for ( const System::EnvelopeSlot& s : sys.envelope_registry.slots() ) {
        if ( !s.envelope ) continue;
        const double g = double( s.envelope->groupSize() );
        overrides["n_" + s.name] = KernelRuntime::ScalarValue( g, 0.0 );
        max_env_groups = std::max<size_t>( max_env_groups, size_t( s.envelope->groupSize() ) );
    }

    auto& disp = solver_.dispatcher();

    const auto address_of = []( const std::unique_ptr<Buffer>& b ) -> void* {
        return reinterpret_cast<void*>( b->deviceAddress() );
    };

    if ( is_ssfm ) {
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
        for ( int ci : System::activeDocument().stateMatrices() ) {
            const std::string& cn = System::activeDocument().matrices[(std::size_t)ci].name;
            m.emplace( "in_" + cn, DSL::SlangBuffer{ address_of( cbuf ), full } );
            m.emplace( "out_" + cn, DSL::SlangBuffer{ address_of( cbuf ), full } );
        }
        for ( const System::EnvelopeSlot& s : sys.envelope_registry.slots() ) {
            m.emplace( s.name, DSL::SlangBuffer{ address_of( s.is_complex ? cbuf : rbuf ), max_groups * full } );
            m.emplace( s.name + "_amp", DSL::SlangBuffer{ address_of( cbuf ), max_groups } );
            m.emplace( s.name + "_amp_next", DSL::SlangBuffer{ address_of( cbuf ), max_groups } );
        }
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

    const Type::uint32 ch = halo > 0 ? halo - 1 : 0;
    const size_t max_groups = max_env_groups;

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
    for ( int ci : System::activeDocument().stateMatrices() ) {
        const std::string& cn = System::activeDocument().matrices[(std::size_t)ci].name;
        pm.emplace( "in_" + cn, DSL::SlangBuffer{ cbase, stage_stride } );
        pm.emplace( "out_" + cn, DSL::SlangBuffer{ cbase, stage_stride } );
    }
    for ( const System::EnvelopeSlot& s : sys.envelope_registry.slots() ) {
        const size_t g = s.envelope ? size_t( s.envelope->groupSize() ) : 1;
        pm.emplace( s.name, DSL::SlangBuffer{ s.is_complex ? cbase : rbase, g * stage_stride } );
        pm.emplace( s.name + "_amp", DSL::SlangBuffer{ cbase, g } );
        pm.emplace( s.name + "_amp_next", DSL::SlangBuffer{ cbase, g } );
    }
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
    for ( const System::MatrixDecl& m : System::activeDocument().matrices ) {
        if ( m.role == System::MatrixRole::State )
            sm.emplace( "in_" + m.name, DSL::SlangBuffer{ cbase, stage_stride } );
        if ( m.regen )
            for ( const System::InitLayer& l : m.init )
                if ( l.kind == System::InitKind::Random ) { sm.emplace( m.name, DSL::SlangBuffer{ rbase, stage_stride } ); break; }
    }
    const Type::uint32 sum_domain = ( sys.p.subgrid_N_c + 2 * ch ) * ( sys.p.subgrid_N_r + 2 * ch );
    const Type::uint32 sum_ept = Type::uint32( DSL::kSummationElementsPerThread );
    const LaunchShape sshape = defaultLaunchShape( sys.block_size, ( sum_domain + sum_ept - 1 ) / sum_ept );
    const double sum_us = disp.timeBatched( [&]( StreamHandle s ) { jit.launch( sum, sm, 0, sshape, "autotune", 0, s ); },
                                            tuningOptions( sys ) ).median_us;

    double halo_us = 0.0;
    const std::vector<int> halo_map = buildHaloCopies( sys.p.subgrid_N_r, sys.p.subgrid_N_c, halo, c.cols, c.rows );
    if ( !halo_map.empty() ) {
        solver_.matrix.halo_map_host = halo_map;
        solver_.matrix.halo_map.ensure( solver_.dispatcher(), DSL::VectorType::Int32, halo_map.size(), "halo_map" );
        solver_.matrix.halo_map.fromHost( halo_map.data(), halo_map.size() * sizeof( int ) );

        KernelRuntime::Key halo_key;
        halo_key.family = KernelRuntime::Family::HaloSync;
        halo_key.elem = KernelRuntime::Elem::Complex;
        jit.kernelSync( halo_key );

        auto sbuf = disp.getBuffer( S * sizeof( void* ),
                                    BufferPersistence::PersistentDevice, "autotune_subgrids" );
        std::vector<void*> ptrs( S, const_cast<void*>( cbase ) );
        sbuf->copyIn( 0, ptrs.size() * sizeof( void* ), ptrs.data() );

        KernelRuntime::MatrixBindings hm;
        hm.emplace( "subgrids", DSL::SlangBuffer{ address_of( sbuf ), S } );
        hm.emplace( "halo_map", DSL::SlangBuffer{ solver_.matrix.halo_map.devicePtr(), halo_map.size() } );

        const Type::uint32 halo_entries = Type::uint32( halo_map.size() / kHaloCopyStride );
        const LaunchShape hshape = defaultLaunchShape( sys.block_size, halo_entries );
        halo_us = disp.timeBatched( [&]( StreamHandle s ) { jit.launch( halo_key, hm, 0, hshape, "autotune", 0, s ); },
                                    tuningOptions( sys ) ).median_us;
    }

    StepTiming t;
    t.physics_us = physics_us;
    t.sum_us = sum_us;
    t.halo_us = halo_us;
    t.subgrids = int( S );
    t.k_max = int( solver_.maximum_k_used() );
    t.proxy_us = halo_us + double( S ) * double( t.k_max ) * ( physics_us + sum_us );
    return t;
}

std::string Autotuner::cacheKey() const {
    const auto& sys = solver_.system;
    const auto& tool = solver_.dispatcher().jit().toolchain();

    std::string s = DSL::jitToolchainTag( backendTag(), tool.arch_flag, tool.device_name, tool.driver_version );
    s += "|" + std::string( DSL::precisionCeilingName( sys.precision ) );
    s += "|" + std::to_string( sys.p.N_c ) + "x" + std::to_string( sys.p.N_r );
    s += "|halo" + std::to_string( sys.p.halo_size );
    s += "|it" + sys.iterator + "|k" + std::to_string( solver_.maximum_k_used() );
    s += "|nc" + std::to_string( System::activeDocument().stateMatrices().size() );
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
        PHOENIX::print::warn( std::string( "Autotune: report not written (" ) + e.what() + ")" );
    }
}

void Autotuner::apply() {
    auto& sys = solver_.system;

    const Type::uint32 block_before = sys.block_size;
    const Type::uint32 cols_before = sys.p.subgrids_columns;
    const Type::uint32 rows_before = sys.p.subgrids_rows;

    try {
        if ( !sys.autotune.enabled ) return;
        if ( sys.block_size_explicit && sys.subgrids_explicit ) return;
        if ( !solver_.dispatcher().jit().cache() ) return;

        if ( sys.autotune.force ) {
            PHOENIX::print::info( "Autotune: forced fresh sweep (ignoring cached configuration)", PHOENIX::print::Style::Secondary );
        } else {
            Result cached;
            if ( loadCached( cached ) ) {
                PHOENIX::print::info( "Autotune: using cached configuration", PHOENIX::print::Style::Secondary );
                applyResult( cached );
                writeReport( cached, {}, true );
                return;
            }
        }

        const auto cands = candidates();
        if ( cands.size() <= 1 ) return;

        PHOENIX::print::info( "Autotuning " + std::to_string( cands.size() )
                                            + " launch configurations..." );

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

        solver_.dispatcher().jit().invalidate();

        storeCached( best );
        applyResult( best );
        writeReport( best, rows, false );
    } catch ( const std::exception& e ) {
        PHOENIX::print::warn( std::string( "Autotune skipped: " ) + e.what() );
        sys.block_size = block_before;
        sys.p.subgrids_columns = cols_before;
        sys.p.subgrids_rows = rows_before;
        solver_.dispatcher().jit().invalidate();
    }
}

namespace {

constexpr double kFusedMargin = 0.05; ///< Fused must beat sequential by this fraction before an `auto` run chooses it.

/**
 * @brief The fused codegen identity without a tile.
 * Shared by the tile sweep and the `--solver ... tile` fit validation, so the two cannot disagree
 * about what a tile is emitted against.
 * @param[in,out] solver [Solver&] Solver whose configuration, precision and iterator form the key.
 * @param[in] level [int] Refinement level the key is emitted for.
 * @return [KernelRuntime::Key] Fused-family key with the tile left unset.
 */
KernelRuntime::Key fusedBaseKeyFor( Solver& solver, int level ) {
    auto& sys = solver.system;
    KernelRuntime::Key base;
    base.family = KernelRuntime::Family::FusedRK;
    base.level = level;
    base.components = int( System::activeDocument().stateMatrices().size() );
    base.complex_dt = sys.use_imaginary_time && sys.imag_time_amplitude != 0.0;
    base.fused_plan = solver.fixedStepPlan();
    base.fused_wall_edges = fusedWallEdges( solver.levelParameters( level ), 0 );
    return base;
}
}

std::string Autotuner::fusedCacheKey( int level ) const {
    const auto& sys = solver_.system;
    std::string s = cacheKey() + "|fx" + executionModeName( sys.execution_mode )
                    + "|pl" + std::to_string( solver_.fixedStepPlan().actions.size() );
    if ( sys.fused_tile_explicit )
        s += "|ftv" + std::to_string( sys.fused_tile_c ) + "," + std::to_string( sys.fused_tile_r );
    if ( level != 0 ) s += "|L" + std::to_string( level );
    return DSL::hex64( DSL::fnv1a64( s ) );
}

bool Autotuner::loadCachedFused( int level, FusedResult& out ) const {
    DSL::JitCache* cache = solver_.dispatcher().jit().cache();
    if ( !cache ) return false;
    std::string text;
    if ( !cache->loadText( fusedCacheKey( level ), text ) ) return false;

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
    if ( out.fused && ( out.tile_c < 1 || out.tile_r < 1 ) ) return false;
    return true;
}

void Autotuner::storeCachedFused( int level, const FusedResult& r ) const {
    DSL::JitCache* cache = solver_.dispatcher().jit().cache();
    if ( !cache ) return;
    const std::string text = "fused=" + std::to_string( r.fused ? 1 : 0 ) + "\n"
                             + "tile_c=" + std::to_string( r.tile_c ) + "\n"
                             + "tile_r=" + std::to_string( r.tile_r ) + "\n";
    cache->storeText( fusedCacheKey( level ), text );
}

bool Autotuner::measureFusedExecution( int level, ExecutionMode requested, FusedResult& out,
                                       std::vector<FusedTiming>& rows, double& seq_step_us, double& best_fused_us ) {
    auto& sys = solver_.system;
    auto& disp = solver_.dispatcher();
    auto& jit = disp.jit();
    const auto& lp = solver_.levelParameters( level );

    const int sub_c = int( lp.subgrid_N_c );
    const int sub_r = int( lp.subgrid_N_r );
    const size_t stage_stride = lp.subgrid_N2_with_halo;

    seq_step_us = 0.0;
    if ( requested == ExecutionMode::Auto ) {
        Candidate cur{ sys.block_size, sys.p.subgrids_columns, sys.p.subgrids_rows };
        const StepTiming seq = timeCandidate( cur );
        seq_step_us = double( seq.k_max ) * ( seq.physics_us + seq.sum_us );
    }

    const KernelRuntime::Key base = fusedBaseKeyFor( solver_, level );

    const std::vector<std::pair<int, int>> tiles = jit.fusedTileCandidates( base );
    if ( tiles.empty() ) {
        out.fused = false;
        best_fused_us = 0.0;
        return false;
    }

    std::vector<std::pair<int, int>> sweep;
    if ( level == 0 && sys.fused_tile_explicit ) {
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
        for ( std::size_t i = 0; i < tiles.size() && sweep.size() < 5; ++i ) sweep.push_back( tiles[i] );
        if ( tiles.size() > sweep.size() && tiles.back() != sweep.back() ) sweep.push_back( tiles.back() );
    }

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

void Autotuner::applyFusedResult( int level, const FusedResult& r, ExecutionMode requested ) {
    auto& sys = solver_.system;
    if ( r.fused ) {
        if ( level == 0 ) sys.execution_mode = ExecutionMode::Fused;
        solver_.dispatcher().setFusedTile( r.tile_c, r.tile_r, level );
        PHOENIX::print::info( "Autotuned: fused execution, tile " + std::to_string( r.tile_c )
                                           + "x" + std::to_string( r.tile_r ) );
    } else if ( requested == ExecutionMode::Auto && level == 0 ) {
        sys.execution_mode = ExecutionMode::Sequential;
        PHOENIX::print::info( "Autotuned: sequential execution (fused was not faster)." );
    }
}

void Autotuner::writeFusedReport( int level, const FusedResult& r, const std::vector<FusedTiming>& rows,
                                  double seq_step_us, double best_fused_us, bool from_cache ) const {
    const auto& sys = solver_.system;
    const auto& lp = solver_.levelParameters( level );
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
        out << "  grid               : " << lp.N_c << " x " << lp.N_r << "  (halo " << lp.halo_size << ")\n";
        out << "  iterator           : " << sys.iterator << "  (k_max " << solver_.maximum_k_used() << ")\n";
        out << "  final mode         : " << executionModeName( sys.execution_mode ) << "\n";
        out << "  cache key          : " << fusedCacheKey( level ) << "\n\n";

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

void Autotuner::applyExecutionMode( int level ) {
    auto& sys = solver_.system;

    if ( sys.execution_mode == ExecutionMode::Sequential ) return;

    const bool forced_tile = level == 0 && sys.fused_tile_explicit && sys.execution_mode == ExecutionMode::Fused;

    if ( !sys.autotune.enabled && sys.execution_mode == ExecutionMode::Auto ) {
        PHOENIX::print::info( "Auto execution without --autotune: using the default (fused).", PHOENIX::print::Style::Secondary );
        sys.execution_mode = ExecutionMode::Fused;
        return;
    }

    if ( forced_tile && !sys.autotune.enabled ) {
        auto& jit = solver_.dispatcher().jit();
        const int tc = int( sys.fused_tile_c ), tr = int( sys.fused_tile_r );
        if ( jit.fusedTileFits( fusedBaseKeyFor( solver_, level ), tc, tr ) ) {
            solver_.dispatcher().setFusedTile( tc, tr, level );
            PHOENIX::print::info( "Fused execution: using --solver tile " + std::to_string( tc ) + "x" + std::to_string( tr ) );
        } else {
            PHOENIX::print::warn( "Fused execution: --solver tile " + std::to_string( tc ) + "x" + std::to_string( tr )
                                  + " does not fit the shared-memory budget; using the fit probe." );
        }
        return;
    }

    if ( !sys.autotune.enabled ) return;

    const ExecutionMode requested = sys.execution_mode;
    DSL::JitCache* cache = sys.autotune.enabled ? solver_.dispatcher().jit().cache() : nullptr;

    try {
        FusedResult r;
        std::vector<FusedTiming> rows;
        double seq_step_us = 0.0, best_fused_us = 0.0;
        bool from_cache = false;

        if ( cache && !sys.autotune.force && loadCachedFused( level, r ) ) {
            from_cache = true;
            PHOENIX::print::info( "Autotune: using cached fused execution configuration", PHOENIX::print::Style::Secondary );
        } else {
            if ( !measureFusedExecution( level, requested, r, rows, seq_step_us, best_fused_us ) ) {
                PHOENIX::print::info( "Autotune: no fused tile fits this configuration; keeping the sequential path.", PHOENIX::print::Style::Secondary );
                if ( requested == ExecutionMode::Auto && level == 0 ) sys.execution_mode = ExecutionMode::Sequential;
                solver_.dispatcher().jit().invalidate();
                return;
            }
            if ( cache ) storeCachedFused( level, r );
        }

        applyFusedResult( level, r, requested );
        solver_.dispatcher().jit().invalidate();
        if ( sys.autotune.enabled )
            writeFusedReport( level, r, rows, seq_step_us, best_fused_us, from_cache );
    } catch ( const std::exception& e ) {
        PHOENIX::print::warn( std::string( "Autotune (fused) skipped: " ) + e.what() );
        solver_.dispatcher().jit().invalidate();
    }
}

}
