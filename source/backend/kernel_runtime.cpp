/**
 * @file kernel_runtime.cpp
 * @brief Emits, compiles, caches and launches the DSL kernels.
 *
 * Backend-neutral: the module/launch tail and the toolchain probe belong to the backend, so this
 * file must never include a CUDA/NVRTC header.
 */

#include "backend/kernel_runtime.hpp"

#include <cstdlib>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        /**
         * @brief TODO
         */
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        /**
         * @brief TODO
         */
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>

#include "backend/dispatcher.hpp"
#include "backend/reduce_types.hpp"
#include "dsl/emitter.hpp"
#include "dsl/envelope_emitter.hpp"
#include "dsl/fused_emitter.hpp"
#include "dsl/hash.hpp"
#include "dsl/parser.hpp"
#include "dsl/summation_emitter.hpp"
#include "misc/bench_sink.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "solver/solver_access.hpp"
#include "solver/subgrid_geometry.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/builtin_scalars.hpp"
#include "system/definition/envelope_compute.hpp"
#include "system/definition/kernel_binding.hpp"
#include "kernels_gen.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Strips one pair of surrounding double quotes.
 * @param[in] s [std::string] TODO
 * @return [std::string] TODO
 */
std::string unquote( std::string s ) {
    if ( s.size() >= 2 && s.front() == '"' && s.back() == '"' ) s = s.substr( 1, s.size() - 2 );
    return s;
}

/**
 * @brief Directory of the running executable, or empty; the first place bundled assets are sought.
 * @return [std::string] TODO
 */
std::string executableDir() {
#if defined(_WIN32)
    wchar_t buf[4096];
    const DWORD n = GetModuleFileNameW( nullptr, buf, 4096 );
    if ( n == 0 || n >= 4096 ) return {};
    return std::filesystem::path( std::wstring( buf, n ) ).parent_path().string();
#else
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::read_symlink( "/proc/self/exe", ec );
    return ec ? std::string{} : p.parent_path().string();
#endif
}

/**
 * @brief Whether @p p names an existing regular file.
 * @param[in] p [const std::string&] TODO
 * @return [bool] TODO
 */
bool regularFile( const std::string& p ) {
    if ( p.empty() ) return false;
    std::error_code ec;
    return std::filesystem::is_regular_file( p, ec );
}

/**
 * @brief Locates the slangc executable, optionally reporting that it came from the bundle.
 * Precedence is beside the executable, then PHOENIX_SLANGC, then PATH, then the baked in-tree
 * path, so an extracted bundle works unchanged while a system install is still honoured.
 * @param[in,out] bundled [bool*] Set true when the hit was beside the executable rather than from the environment.
 * @return [std::string] The path, or an empty string when nothing was found; the caller reports that.
 */
std::string resolveSlangc( bool* bundled = nullptr ) {
    if ( bundled ) *bundled = false;
#if defined(_WIN32)
    const char* const exe = "slangc.exe";
#else
    const char* const exe = "slangc";
#endif

    struct Candidate {
        std::string path;
        bool bundled;
    };
    std::vector<Candidate> candidates;
    const auto addDir = [&]( const std::string& d, bool is_bundled ) {
        if ( d.empty() ) return;
        candidates.push_back( { ( std::filesystem::path( d ) / exe ).string(), is_bundled } );
    };

    const std::string exe_dir = executableDir();
    addDir( exe_dir, true );
    addDir( ( std::filesystem::path( exe_dir ) / "bin" ).string(), true );

    if ( const char* env = std::getenv( "PHOENIX_SLANGC" ); env && *env ) {
        const std::string raw = unquote( env );
        std::error_code ec;
        if ( std::filesystem::is_directory( raw, ec ) )
            addDir( raw, false );
        else
            candidates.push_back( { raw, false } );
    }

    if ( const char* path = std::getenv( "PATH" ); path && *path ) {
        const std::string p( path );
#if defined(_WIN32)
        const char sep = ';';
#else
        const char sep = ':';
#endif
        std::size_t start = 0;
        for ( ;; ) {
            const std::size_t end = p.find( sep, start );
            addDir( p.substr( start, end == std::string::npos ? std::string::npos : end - start ), false );
            if ( end == std::string::npos ) break;
            start = end + 1;
        }
    }

    candidates.push_back( { unquote( PHOENIX_SLANGC ), false } );

    for ( const Candidate& c : candidates ) {
        if ( regularFile( c.path ) ) {
            if ( bundled ) *bundled = c.bundled;
            return c.path;
        }
    }
    return {};
}

/**
 * @brief Hashes one launch's buffer set: name, device pointer and element count per binding.
 * A compiled kernel is shared across buffer sets because the codegen is identical, but its
 * argument list holds the device pointers themselves, so the arglist cache must be keyed on this
 * hash as well as the kernel. MatrixBindings is a std::map, so the iteration order — and therefore
 * the hash — is deterministic.
 * @param[in] m [const KernelRuntime::MatrixBindings&] TODO
 * @return [std::uint64_t] TODO
 */
std::uint64_t bindingHash( const KernelRuntime::MatrixBindings& m ) {
    std::uint64_t h = 14695981039346656037ull;
    const auto mix = [&h]( std::uint64_t v ) { h ^= v; h *= 1099511628211ull; };
    for ( const auto& [name, buf] : m ) {
        for ( unsigned char c : name ) mix( c );
        mix( static_cast<std::uint64_t>( reinterpret_cast<std::uintptr_t>( buf.data ) ) );
        mix( static_cast<std::uint64_t>( buf.count ) );
    }
    return h;
}

/**
 * @brief Shortest round-trip decimal literal for a baked scalar.
 * snprintf rather than a stream: cacheKey() runs on the per-launch hot path in the non-recorded
 * modes.
 * @param[in] value [double] TODO
 * @return [std::string] TODO
 */
std::string literal( double value ) {
    char buf[64];
    std::snprintf( buf, sizeof( buf ), "%.17g", value );
    return buf;
}

/**
 * @brief DSL entry-name stem of each kernel family.
 * @param[in] f [KernelRuntime::Family] TODO
 * @return [const char*] TODO
 */
const char* familyName( KernelRuntime::Family f ) {
    switch ( f ) {
        case KernelRuntime::Family::Physics: return "gp_scalar";
        case KernelRuntime::Family::SumToInput: return "sum_to_input";
        case KernelRuntime::Family::AddToInput: return "add_to_input";
        case KernelRuntime::Family::Error: return "sum_to_error";
        case KernelRuntime::Family::LinearFourier: return "gp_scalar_linear_fourier";
        case KernelRuntime::Family::Nonlinear: return "gp_scalar_nonlinear";
        case KernelRuntime::Family::Independent: return "gp_scalar_independent";
        case KernelRuntime::Family::FftMask: return "fft_mask";
        case KernelRuntime::Family::FftShift: return "fft_shift";
        case KernelRuntime::Family::HaloSync: return "halo_sync";
        case KernelRuntime::Family::HaloToSubgrid: return "halo_to_subgrid";
        case KernelRuntime::Family::HaloToFull: return "halo_to_full";
        case KernelRuntime::Family::ReduceBlocks: return "reduce_blocks";
        case KernelRuntime::Family::ReduceFinish: return "reduce_finish";
        case KernelRuntime::Family::ReduceExtremaBlocks: return "reduce_extrema_blocks";
        case KernelRuntime::Family::ReduceExtremaFinish: return "reduce_extrema_finish";
        case KernelRuntime::Family::ReduceStatsBlocks: return "reduce_stats_blocks";
        case KernelRuntime::Family::ReduceStatsFinish: return "reduce_stats_finish";
        case KernelRuntime::Family::RngGaussian: return "rng_gaussian";
        case KernelRuntime::Family::RngUniform: return "rng_uniform";
        case KernelRuntime::Family::NoiseConvolve: return "noise_convolve";
        case KernelRuntime::Family::NoiseScale: return "noise_scale";
        case KernelRuntime::Family::BandwidthProbe: return "bandwidth_probe";
        case KernelRuntime::Family::FusedRK: return "fused_rk";
        case KernelRuntime::Family::Gather: return "gather";
        case KernelRuntime::Family::EnvelopeFill: return "envelope_fill";
    }
    return "kernel";
}

/**
 * @brief Single-letter tag for the element family, used in cache keys.
 * @param[in] e [KernelRuntime::Elem] TODO
 * @return [const char*] TODO
 */
const char* elemText( KernelRuntime::Elem e ) {
    return e == KernelRuntime::Elem::Real ? "r" : "c";
}

/**
 * @brief Single-letter tag for the reduce map, used in cache keys.
 * @param[in] m [KernelRuntime::ReduceMap] TODO
 * @return [const char*] TODO
 */
const char* mapText( KernelRuntime::ReduceMap m ) {
    switch ( m ) {
        case KernelRuntime::ReduceMap::Abs2: return "a";
        case KernelRuntime::ReduceMap::Abs:  return "m";
        case KernelRuntime::ReduceMap::Re:   return "r";
        case KernelRuntime::ReduceMap::Im:   return "i";
        case KernelRuntime::ReduceMap::Sum:  break;
    }
    return "s";
}

/**
 * @brief The numeric map id the reduce_extrema_blocks DSL body branches on.
 * The ids are deliberately not the enum's storage order: they are the DSL body's contract and must
 * stay stable across renumbering here.
 * @param[in] m [KernelRuntime::ReduceMap] TODO
 * @return [int] 0 for |x|^2, 1 for Re, 2 for Im, 3 for |x|.
 */
int dslReduceMapId( KernelRuntime::ReduceMap m ) {
    switch ( m ) {
        case KernelRuntime::ReduceMap::Re:  return 1;
        case KernelRuntime::ReduceMap::Im:  return 2;
        case KernelRuntime::ReduceMap::Abs: return 3;
        case KernelRuntime::ReduceMap::Abs2: break;
        case KernelRuntime::ReduceMap::Sum:  break;
    }
    return 0;
}

/**
 * @brief "1" or "0", the form the emitted `#define`s expect.
 * @param[in] value [bool] TODO
 * @return [const char*] TODO
 */
const char* flagText( bool value ) {
    return value ? "1" : "0";
}

/**
 * @brief `$T` expansion for the halo transfer and sync family, which only moves elements.
 * @param[in] elem [KernelRuntime::Elem] TODO
 * @return [const char*] TODO
 */
const char* haloElemTypes( KernelRuntime::Elem elem ) {
    return elem == KernelRuntime::Elem::Real ? "float64 | float32 | float16"
                                             : "complex64 | complex32";
}

/**
 * @brief Bakes the active system's evaluated guard map into a variant as `#define <guard> 0|1`.
 * @param[in,out] defines [std::map<std::string, std::string>&] TODO
 * @param[in] guards [const std::map<std::string, int>&] TODO
 * @note A live feature toggle refreshes the map, which re-emits the kernel with the new defines;
 * an existing define is never overwritten.
 */
void mergeGuardDefines( std::map<std::string, std::string>& defines,
                        const std::map<std::string, int>& guards ) {
    for ( const auto& [name, value] : guards )
        if ( defines.find( name ) == defines.end() )
            defines[name] = std::to_string( value );
}

/**
 * @brief Canonical serialisation of the device-inline envelope specs of one variant.
 * Used as both the memo fingerprint component and the variant-group digest, so a cached<->device
 * toggle or a parameter edit can never be served a stale inline kernel as its async fallback.
 * @param[in] slots [const std::vector<DSL::EnvSlotSpec>&] TODO
 * @return [std::string] TODO
 */
std::string envSpecSignature( const std::vector<DSL::EnvSlotSpec>& slots ) {
    std::string s;
    char buf[48];
    const auto n = [&]( double v ) {
        std::snprintf( buf, sizeof( buf ), ";%.17g", v );
        s += buf;
    };
    for ( const DSL::EnvSlotSpec& slot : slots ) {
        s += slot.slot;
        s += '#';
        s += std::to_string( int( slot.elem ) );
        for ( const DSL::EnvLayerSpec& layer : slot.layers ) {
            s += '[';
            for ( const DSL::EnvTermSpec& t : layer.terms ) {
                n( t.amp ); n( t.width_x ); n( t.width_y ); n( t.x ); n( t.y );
                n( t.exponent ); n( t.k0_x ); n( t.k0_y );
                s += 'm'; s += std::to_string( t.m );
                s += t.ring ? '1' : '0';
                s += t.normalize ? '1' : '0';
                s += t.outer_exponent ? '1' : '0';
                s += t.local ? '1' : '0';
                s += 'b'; s += std::to_string( t.behavior );
                s += 'v'; s += std::to_string( t.move.kind );
                n( t.move.p1 ); n( t.move.p2 ); n( t.move.p3 ); n( t.move.p4 );
                for ( const double p : t.move.points ) n( p );
                s += ',';
            }
            s += ']';
        }
        s += ';';
    }
    return s;
}

/**
 * @brief Writes one scalar into a buffer slot in the layout the DSL vector type expects.
 * @param[in] t [DSL::VectorType] TODO
 * @param[in,out] out [std::uint8_t*] TODO
 * @param[in] v [const KernelRuntime::ScalarValue&] TODO
 * @throws std::runtime_error TODO
 */
void packScalar( DSL::VectorType t, std::uint8_t* out, const KernelRuntime::ScalarValue& v ) {
    switch ( t ) {
        case DSL::VectorType::Int32: {
            const std::int32_t x = static_cast<std::int32_t>( v.re );
            std::memcpy( out, &x, 4 );
            break;
        }
        case DSL::VectorType::Float32: {
            const float x = static_cast<float>( v.re );
            std::memcpy( out, &x, 4 );
            break;
        }
        case DSL::VectorType::Float64: {
            const double x = v.re;
            std::memcpy( out, &x, 8 );
            break;
        }
        case DSL::VectorType::Complex32: {
            const float re = static_cast<float>( v.re );
            const float im = static_cast<float>( v.im );
            std::memcpy( out, &re, 4 );
            std::memcpy( out + 4, &im, 4 );
            break;
        }
        case DSL::VectorType::Complex64: {
            std::memcpy( out, &v.re, 8 );
            std::memcpy( out + 8, &v.im, 8 );
            break;
        }
        default:
            throw std::runtime_error( "KernelRuntime: scalar buffer of an unsupported type" );
    }
}

/**
 * @brief Milliseconds elapsed since @p start.
 * @param[in] start [std::chrono::steady_clock::time_point] TODO
 * @return [long long] TODO
 */
long long msSince( std::chrono::steady_clock::time_point start ) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start ).count();
}

/**
 * @brief Prints an informational note in the secondary style.
 * @param[in] msg [const std::string&] TODO
 */
void printNote( const std::string& msg ) {
    PHOENIX::print::info( msg, PHOENIX::print::Style::Secondary );
}

}

std::string KernelRuntime::Key::cacheKey() const {
    std::string s = std::string( familyName( family ) );
    s += "|s" + std::to_string( stage );
    s += "|ch" + std::to_string( ch );
    s += "|w" + literal( w );
    s += "|c" + std::string( flagText( complex_dt ) );
    s += "|rst" + std::string( flagText( reset ) );
    s += "|nc" + std::to_string( components );
    s += "|e" + std::string( elemText( elem ) );
    s += "|m" + std::string( mapText( map ) );
    s += "|a" + std::to_string( axis );
    s += "|n" + std::to_string( n );
    s += "|rc" + std::to_string( reduce_cols ) + "," + std::to_string( reduce_stride );
    s += "|gg" + std::to_string( gather_x0 ) + "," + std::to_string( gather_y0 ) + ","
         + std::to_string( gather_sx ) + "," + std::to_string( gather_sy ) + ","
         + std::to_string( gather_out_w ) + "," + std::to_string( gather_full_w );
    s += "|g" + std::to_string( grid.full_cols ) + "," + std::to_string( grid.full_rows ) + ","
         + std::to_string( grid.subgrids_columns ) + "," + std::to_string( grid.subgrids_rows ) + ","
         + std::to_string( grid.subgrid_cols ) + "," + std::to_string( grid.subgrid_rows ) + ","
         + std::to_string( grid.halo );
    s += "|wt:";
    for ( std::size_t i = 0; i < weights.size(); ++i ) {
        if ( i ) s += ',';
        s += literal( weights[i] );
    }
    if ( !hook_target.empty() ) s += "|h:" + hook_target;
    if ( !env_fill_slot.empty() ) s += "|ef:" + env_fill_slot;
    if ( family == Family::FusedRK ) {
        s += "|ft" + std::to_string( fused_tile_c ) + "," + std::to_string( fused_tile_r );
        s += "|fp:";
        for ( const StageAction& a : fused_plan.actions ) {
            s += std::to_string( static_cast<int>( a.verb ) ) + "/" + std::to_string( a.index ) + "/"
                 + literal( a.w ) + "/" + std::to_string( static_cast<int>( a.role ) ) + "/";
            for ( std::size_t i = 0; i < a.weights.size(); ++i ) {
                if ( i ) s += ',';
                s += literal( a.weights[i] );
            }
            s += ';';
        }
    }
    return s;
}

KernelRuntime::KernelRuntime( Solver& solver, Dispatcher& dispatcher )
    : solver_( solver ), dispatcher_( dispatcher ) {
    toolchain_.slangc = resolveSlangc();
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path work_base =
        std::filesystem::temp_directory_path() / ( "phoenix_jit_" + std::to_string( stamp ) );
    work_base_ = work_base.string();
    toolchain_.work_dir = ( work_base / "host" ).string();
    std::filesystem::create_directories( toolchain_.work_dir );
    toolchain_.quiet = true;
}

void KernelRuntime::startWorkers() {
    probeToolchain( toolchain_ );

    const auto& jit_cfg = solverSystem( solver_ ).jit;
    if ( !jit_cfg.no_cache ) {
        cache_ = jit_cfg.cache_dir.empty() ? std::make_unique<DSL::JitCache>()
                                           : std::make_unique<DSL::JitCache>( jit_cfg.cache_dir );
        cache_->setBypassLoad( jit_cfg.always_recompile );
    }

    const int worker_count = std::max(
        1, jit_cfg.workers > 0 ? jit_cfg.workers : int( solverSystem( solver_ ).omp_max_threads ) );
    for ( int i = 0; i < worker_count; ++i ) {
        DSL::JitToolchain tool = toolchain_;
        tool.work_dir = ( std::filesystem::path( work_base_ ) / ( "w" + std::to_string( i ) ) ).string();
        std::filesystem::create_directories( tool.work_dir );
        workers_.emplace_back( [this, tool] { workerMain( tool ); } );
    }
}

void KernelRuntime::stopWorkers() {
    {
        std::lock_guard<std::mutex> lk( async_mutex_ );
        async_stop_ = true;
    }
    async_cv_.notify_all();
    for ( auto& w : workers_ )
        if ( w.joinable() ) w.join();
    workers_.clear();
}

KernelRuntime::~KernelRuntime() {
    stopWorkers();
    if ( !work_base_.empty() ) {
        std::error_code ec;
        std::filesystem::remove_all( work_base_, ec );
        (void)ec;
    }
}

void KernelRuntime::invalidate() {
    arglists_.clear();
    emit_memo_.clear();
}

void KernelRuntime::beginPrepare() { preparing_ = true; }
void KernelRuntime::endPrepare()   { preparing_ = false; }
void KernelRuntime::beginPrefetch() { prefetch_ = true; }
void KernelRuntime::endPrefetch()   { prefetch_ = false; }
void KernelRuntime::beginCapture() { capturing_ = true; }
void KernelRuntime::endCapture()   { capturing_ = false; }

void KernelRuntime::waitAllCompiles() {
    std::unique_lock<std::mutex> lk( async_mutex_ );
    async_cv_.wait( lk, [&] {
        return async_stop_ || ( async_queue_.empty() && async_inflight_.empty() );
    } );
}

DSL::PrecisionCeiling KernelRuntime::ceiling() const {
    return solverSystem( solver_ ).precision;
}

/**
 * @brief Bakes the strided-reduce selectors into @p cfg.
 * @param[in,out] cfg [DSL::EmitConfig&] TODO
 * @param[in] key [const KernelRuntime::Key&] TODO
 * @note PHOENIX_REDUCE_STRIDED is always defined so the DSL body's `#if` always resolves; the
 * column and stride values are only emitted in the strided case.
 */
static void bakeReduceStride( DSL::EmitConfig& cfg, const KernelRuntime::Key& key ) {
    if ( key.reduce_cols > 0 && key.reduce_stride > 0 ) {
        cfg.flag_defines["PHOENIX_REDUCE_STRIDED"] = "1";
        cfg.flag_defines["PHOENIX_REDUCE_COLS"] = std::to_string( key.reduce_cols );
        cfg.flag_defines["PHOENIX_REDUCE_STRIDE"] = std::to_string( key.reduce_stride );
    } else {
        cfg.flag_defines["PHOENIX_REDUCE_STRIDED"] = "0";
    }
}

/**
 * @brief Bakes the min/max identity sentinels for the extrema and stats finish kernels.
 * Slang lexes an unsuffixed decimal as `float`, so an fp64 sentinel needs the `LF` suffix or it
 * overflows to infinity before the cast. No real value can exceed max() or fall below lowest(), so
 * the sentinel never pollutes a true min/max.
 * @param[in,out] cfg [DSL::EmitConfig&] TODO
 */
static void bakeRangeSentinels( DSL::EmitConfig& cfg ) {
    const bool wide = cfg.ceiling == DSL::PrecisionCeiling::FP64;
    const std::string lo = literal( wide ? std::numeric_limits<double>::max()
                                         : std::numeric_limits<float>::max() );
    const std::string hi = literal( wide ? std::numeric_limits<double>::lowest()
                                         : std::numeric_limits<float>::lowest() );
    cfg.bake_set["lo_init"] = wide ? lo + "LF" : lo;
    cfg.bake_set["hi_init"] = wide ? hi + "LF" : hi;
}

KernelRuntime::Emitted KernelRuntime::emitKernel( const Key& key, const std::string& kstr ) {
    auto& system = solverSystem( solver_ );

    const auto documentSource = [&]( System::KernelKind kind, const char* what ) -> DSL::DslSource {
        const System::SystemDocument& doc = System::activeDocument();
        const System::KernelBlock* block = doc.kernel( kind );
        if ( !block )
            throw std::runtime_error( std::string( "KernelRuntime: active system '" ) + doc.name
                                      + "' has no " + what + " kernel block" );
        return System::dslSourceFromKernelBlock( doc, *block, System::solverScalarCatalog(),
                                                 system.hamilton_stencil );
    };

    DSL::EmitConfig cfg;
    cfg.kernel_name = std::string( familyName( key.family ) ) + "_" + DSL::hex64( DSL::fnv1a64( kstr ) );
    cfg.ceiling = ceiling();
    cfg.block_size = int( system.block_size );
    cfg.target = target();

    const auto applyEnvelopes = [&]() {
        cfg.env_slots = System::inlineEnvelopeSpecs( system, &solverForcedCachedLayers( solver_ ) );
        if ( cfg.env_slots.empty() ) return;
        DSL::EnvGeometry eg;
        eg.L_x = system.p.L_x;
        eg.L_y = system.p.L_y;
        eg.dx = system.p.dx;
        eg.dy = system.p.dy;
        eg.N_c = int( system.p.N_c );
        eg.N_r = int( system.p.N_r );
        eg.halo = cfg.geometry.halo;
        eg.row_offset = cfg.geometry.row_offset;
        eg.stage_stride = cfg.geometry.row_offset * ( cfg.geometry.N_r + 2 * cfg.geometry.halo );
        cfg.env_geometry = eg;
    };

    DSL::DslKernel meta;
    switch ( key.family ) {
        case Family::Physics: {
            cfg.geometry = { int( system.p.subgrid_N_c ), int( system.p.subgrid_N_r ),
                             int( system.p.halo_size ), key.ch,
                             int( system.p.subgrid_row_offset ) };
            mergeGuardDefines( cfg.flag_defines, system.guard_defines );
            applyEnvelopes();
            cfg.bake_set["w"] = literal( key.w );
            const DSL::DslSource src = documentSource( System::KernelKind::Compute, "compute" );
            bakeScalars( src, cfg );
            meta = DSL::emitKernel( src, cfg );
            break;
        }
        case Family::SumToInput:
        case Family::AddToInput:
        case Family::Error: {
            cfg.geometry = { int( system.p.subgrid_N_c ), int( system.p.subgrid_N_r ),
                             int( system.p.halo_size ), key.ch,
                             int( system.p.subgrid_row_offset ) };
            mergeGuardDefines( cfg.flag_defines, system.guard_defines );
            DSL::SummationOptions opts;
            opts.weights = key.weights;
            opts.mode = key.family == Family::SumToInput ? DSL::SummationMode::SumToInput
                       : key.family == Family::AddToInput ? DSL::SummationMode::AddToInput
                                                          : DSL::SummationMode::Error;
            opts.complex_dt = key.complex_dt;
            opts.reset = key.reset;
            opts.elements_per_thread = DSL::kSummationElementsPerThread;
            opts.buffer_types = { DSL::VectorType::Complex32, DSL::VectorType::Complex64 };
            std::map<std::string, int> hook_guards = system.guard_defines;
            System::applySummationHook( System::activeDocument(), System::solverScalarCatalog(),
                                        hook_guards, key.hook_target, opts );
            cfg.elements_per_thread = opts.elements_per_thread;
            const DSL::SummationSpec spec = DSL::emitSummationSource( opts );
            cfg.bake_set = spec.baked_weights;
            meta = DSL::emitKernel( spec.source, cfg );
            break;
        }
        case Family::FusedRK: {
            const System::SystemDocument& doc = System::activeDocument();
            cfg.geometry = { int( system.p.subgrid_N_c ), int( system.p.subgrid_N_r ),
                             int( system.p.halo_size ), 0,
                             int( system.p.subgrid_row_offset ) };
            mergeGuardDefines( cfg.flag_defines, system.guard_defines );

            std::map<std::string, int> hook_guards = system.guard_defines;

            DSL::FusedOptions fo;
            fo.physics = documentSource( System::KernelKind::Compute, "compute" );
            fo.plan = key.fused_plan;
            fo.flags = cfg.flag_defines;
            fo.subgrid_N_c = int( system.p.subgrid_N_c );
            fo.subgrid_N_r = int( system.p.subgrid_N_r );
            fo.halo = int( system.p.halo_size );
            fo.row_offset = int( system.p.subgrid_row_offset );
            fo.stencil_radius = int( system.stencil_radius );
            fo.tile_c = key.fused_tile_c;
            fo.tile_r = key.fused_tile_r;
            fo.complex_dt = key.complex_dt;
            fo.ceiling = ceiling();
            fo.max_shared_bytes = dispatcher_.fusedSharedMemoryBudget();
            for ( int mi : doc.stateMatrices() ) {
                const System::MatrixDecl& m = doc.matrices[(std::size_t)mi];
                DSL::FusedComponent comp;
                comp.name = m.name;
                comp.types = m.types;
                System::applySummationHook( doc, System::solverScalarCatalog(), hook_guards,
                                            m.name, comp.hook );
                fo.components.push_back( std::move( comp ) );
            }
            const DSL::FusedSpec fused = DSL::emitFusedSource( fo );
            applyEnvelopes();
            if ( !fused.geometry.fits )
                throw std::runtime_error( "KernelRuntime: fused_rk tile (" + std::to_string( key.fused_tile_c )
                                          + "x" + std::to_string( key.fused_tile_r ) + ", " + std::to_string( fused.geometry.shared_bytes )
                                          + " B) exceeds the static shared-memory budget." );
            cfg.kind = DSL::SkeletonKind::Fused;
            cfg.fused_tile_c = fused.geometry.tile_c;
            cfg.fused_tile_r = fused.geometry.tile_r;
            cfg.fused_blocks_c = fused.geometry.blocks_c;
            cfg.fused_blocks_r = fused.geometry.blocks_r;
            cfg.fused_stages = fused.geometry.stages;
            bakeScalars( fused.source, cfg );
            meta = DSL::emitKernel( fused.source, cfg );
            break;
        }
        case Family::LinearFourier: {
            cfg.geometry = { int( system.p.N_c ), int( system.p.N_r ), 0, 0,
                             int( system.p.N_c ) };
            mergeGuardDefines( cfg.flag_defines, system.guard_defines );
            mergeGuardDefines( cfg.flag_defines, system.guard_defines );
            const DSL::DslSource src = documentSource( System::KernelKind::SsfmLinear, "SSFM linear" );
            bakeScalars( src, cfg );
            meta = DSL::emitKernel( src, cfg );
            break;
        }
        case Family::Nonlinear: {
            cfg.geometry = { int( system.p.N_c ), int( system.p.N_r ), 0, 0,
                             int( system.p.N_c ) };
            mergeGuardDefines( cfg.flag_defines, system.guard_defines );
            mergeGuardDefines( cfg.flag_defines, system.guard_defines );
            const DSL::DslSource src = documentSource( System::KernelKind::SsfmNonlinear, "SSFM nonlinear" );
            const System::KernelBlock* nonlinear =
                System::activeDocument().kernel( System::KernelKind::SsfmNonlinear );
            if ( nonlinear && nonlinear->auto_body ) cfg.bake_set["w"] = literal( 0.0 );
            applyEnvelopes();
            bakeScalars( src, cfg );
            meta = DSL::emitKernel( src, cfg );
            break;
        }
        case Family::Independent: {
            cfg.geometry = { int( system.p.N_c ), int( system.p.N_r ), 0, 0,
                             int( system.p.N_c ) };
            mergeGuardDefines( cfg.flag_defines, system.guard_defines );
            mergeGuardDefines( cfg.flag_defines, system.guard_defines );
            const DSL::DslSource src = documentSource( System::KernelKind::SsfmIndependent, "SSFM independent" );
            applyEnvelopes();
            bakeScalars( src, cfg );
            meta = DSL::emitKernel( src, cfg );
            break;
        }
        case Family::FftMask: {
            cfg.geometry = { int( system.p.N_c ), int( system.p.N_r ), 0, 0, int( system.p.N_c ) };
            meta = DSL::emitKernel( kDslSource_fft_mask, cfg.kernel_name, cfg );
            break;
        }
        case Family::FftShift: {
            cfg.geometry = { int( system.p.N_c ), int( system.p.N_r ), 0, 0, int( system.p.N_c ) };
            meta = DSL::emitKernel( kDslSource_fft_shift, cfg.kernel_name, cfg );
            break;
        }
        case Family::HaloSync: {
            const int halo_num = int( solverHaloMapSize( solver_ ) / kHaloCopyStride );
            cfg.geometry = { halo_num, 1, 0, 0, halo_num,
                             int( system.p.subgrid_N_c ), int( system.p.subgrid_N_r ),
                             int( system.p.subgrids_columns ), int( system.p.subgrids_rows ),
                             int( system.p.halo_size ) };
            cfg.flag_defines = { { "PHOENIX_PERIODIC_X", flagText( system.p.periodic_boundary_x ) },
                                 { "PHOENIX_PERIODIC_Y", flagText( system.p.periodic_boundary_y ) } };
            {
                const auto pct = []( Type::real c ) {
                    const long v = std::lround( (double)c * 1000.0 );
                    return std::to_string( v < 0 ? 0 : ( v > 1000 ? 1000 : v ) );
                };
                const bool dbl = ( ceiling() == DSL::PrecisionCeiling::FP64 );
                const auto lit = [&]( Type::real c ) {
                    std::ostringstream os;
                    os << std::fixed << std::setprecision( 6 ) << (double)c << ( dbl ? "" : "f" );
                    return os.str();
                };
                cfg.flag_defines["PHOENIX_ABSORBER_X_PCT"] = pct( system.p.boundary_x.absorber );
                cfg.flag_defines["PHOENIX_ABSORBER_Y_PCT"] = pct( system.p.boundary_y.absorber );
                cfg.flag_defines["PHOENIX_ABSORBER_X"] = lit( system.p.boundary_x.absorber );
                cfg.flag_defines["PHOENIX_ABSORBER_Y"] = lit( system.p.boundary_y.absorber );
                cfg.flag_defines["PHOENIX_ONE_X"] = dbl ? "1.0" : "1.0f";
                cfg.flag_defines["PHOENIX_ONE_Y"] = dbl ? "1.0" : "1.0f";
            }
            cfg.type_aliases = { { "$T", haloElemTypes( key.elem ) } };
            meta = DSL::emitKernel( kDslSource_halo_sync, cfg.kernel_name, cfg );
            break;
        }
        case Family::HaloToSubgrid:
        case Family::HaloToFull: {
            const int f = key.grid.full_cols;
            cfg.geometry = { f, int( key.grid.full_rows ), 0, 0, f,
                             int( key.grid.subgrid_cols ), int( key.grid.subgrid_rows ),
                             int( key.grid.subgrids_columns ), int( key.grid.subgrids_rows ),
                             int( key.grid.halo ) };
            const char* src = key.family == Family::HaloToSubgrid ? kDslSource_halo_to_subgrid
                                                                  : kDslSource_halo_to_full;
            cfg.type_aliases = { { "$T", haloElemTypes( key.elem ) } };
            meta = DSL::emitKernel( src, cfg.kernel_name, cfg );
            break;
        }
        case Family::ReduceBlocks:
        case Family::ReduceFinish:
        case Family::ReduceExtremaBlocks:
        case Family::ReduceExtremaFinish:
        case Family::ReduceStatsBlocks:
        case Family::ReduceStatsFinish: {
            cfg.kind = DSL::SkeletonKind::Linear;
            cfg.block_size = int( Reduce::kBlockSize );
            cfg.geometry = { key.n, 1, 0, 0, key.n };
            switch ( key.family ) {
                case Family::ReduceBlocks: {
                    if ( key.elem == Elem::Real ) {
                        cfg.flag_defines["PHOENIX_REDUCE_ABS2"] = flagText( key.map == ReduceMap::Abs2 );
                        cfg.flag_defines["PHOENIX_REDUCE_ABS"]  = flagText( key.map == ReduceMap::Abs );
                    }
                    bakeReduceStride( cfg, key );
                    const char* src;
                    if ( key.elem == Elem::Complex ) {
                        if      ( key.map == ReduceMap::Abs2 ) src = kDslSource_reduce_blocks_abs2_complex;
                        else if ( key.map == ReduceMap::Abs )  src = kDslSource_reduce_blocks_abs_complex;
                        else                                   src = kDslSource_reduce_blocks_sum_complex;
                    } else {
                        src = kDslSource_reduce_blocks_real;
                    }
                    meta = DSL::emitKernel( src, cfg.kernel_name, cfg );
                    break;
                }
                case Family::ReduceFinish:
                    meta = DSL::emitKernel( key.elem == Elem::Complex ? kDslSource_reduce_finish_complex : kDslSource_reduce_finish_real,
                                            cfg.kernel_name, cfg );
                    break;
                case Family::ReduceExtremaBlocks:
                    cfg.type_aliases = {
                        { "$T", key.elem == Elem::Complex ? "complex64 | complex32" : "float64 | float32 | float16" },
                        { "$P", key.elem == Elem::Complex ? "float64 | float32" : "float64 | float32 | float16" },
                    };
                    cfg.flag_defines["PHOENIX_REDUCE_MAP"] =
                        std::to_string( dslReduceMapId( key.map ) );
                    bakeReduceStride( cfg, key );
                    meta = DSL::emitKernel( kDslSource_reduce_extrema_blocks, cfg.kernel_name, cfg );
                    break;
                case Family::ReduceStatsBlocks: {
                    cfg.type_aliases = {
                        { "$T", key.elem == Elem::Complex ? "complex64 | complex32" : "float64 | float32 | float16" },
                        { "$P", key.elem == Elem::Complex ? "float64 | float32" : "float64 | float32 | float16" },
                    };
                    bakeReduceStride( cfg, key );
                    meta = DSL::emitKernel( kDslSource_reduce_stats_blocks, cfg.kernel_name, cfg );
                    break;
                }
                case Family::ReduceStatsFinish: {
                    cfg.type_aliases = {
                        { "$P", key.elem == Elem::Complex ? "float64 | float32" : "float64 | float32 | float16" },
                    };
                    bakeRangeSentinels( cfg );
                    meta = DSL::emitKernel( kDslSource_reduce_stats_finish, cfg.kernel_name, cfg );
                    break;
                }
                default: {
                    bakeRangeSentinels( cfg );
                    meta = DSL::emitKernel( kDslSource_reduce_extrema_finish, cfg.kernel_name, cfg );
                    break;
                }
            }
            break;
        }
        case Family::BandwidthProbe: {
            cfg.geometry = { key.n, 1, 0, 0, key.n };
            meta = DSL::emitKernel( kDslSource_bandwidth_probe, cfg.kernel_name, cfg );
            break;
        }
        case Family::Gather: {
            cfg.kind = DSL::SkeletonKind::Linear;
            cfg.block_size = 256;
            cfg.geometry = { key.n, 1, 0, 0, key.n };
            cfg.type_aliases = { { "$T", haloElemTypes( key.elem ) } };
            cfg.bake_set["out_w"]  = std::to_string( key.gather_out_w );
            cfg.bake_set["full_w"] = std::to_string( key.gather_full_w );
            cfg.bake_set["x0"]     = std::to_string( key.gather_x0 );
            cfg.bake_set["y0"]     = std::to_string( key.gather_y0 );
            cfg.bake_set["sx"]     = std::to_string( key.gather_sx );
            cfg.bake_set["sy"]     = std::to_string( key.gather_sy );
            meta = DSL::emitKernel( kDslSource_gather_region, cfg.kernel_name, cfg );
            break;
        }
        case Family::RngGaussian:
        case Family::RngUniform:
        case Family::NoiseConvolve:
        case Family::NoiseScale: {
            cfg.geometry = { key.n, 1, 0, 0, key.n };
            if ( key.family == Family::NoiseConvolve )
                cfg.flag_defines = { { "PHOENIX_CONVOLVE_AXIS", std::to_string( key.axis ) } };
            const char* src = key.family == Family::RngGaussian ? kDslSource_rng_gaussian
                            : key.family == Family::RngUniform ? kDslSource_rng_uniform
                            : key.family == Family::NoiseConvolve ? kDslSource_noise_convolve
                                                                  : kDslSource_noise_scale;
            meta = DSL::emitKernel( src, cfg.kernel_name, cfg );
            break;
        }
        case Family::EnvelopeFill: {
            const System::SystemDocument& doc = System::activeDocument();
            const System::MatrixDecl* m = doc.matrix( key.env_fill_slot );
            const Envelope* env = system.envelopeSlot( key.env_fill_slot );
            DSL::EnvSlotSpec spec;
            if ( !m || !env
                 || !System::envelopeComputeSpec( *env, key.env_fill_slot, m->types, ceiling(), spec ) )
                throw std::runtime_error( "EnvelopeFill: slot '" + key.env_fill_slot + "' is not expressible" );
            {
                const auto& forced = solverForcedCachedLayers( solver_ );
                const auto  it     = forced.find( key.env_fill_slot );
                if ( it != forced.end() )
                    for ( std::size_t g = 0; g < spec.layers.size() && g < it->second.size(); ++g )
                        if ( it->second[g] ) spec.layers[g].inline_layer = false;
            }

            cfg.geometry = { int( system.p.subgrid_N_c ), int( system.p.subgrid_N_r ),
                             int( system.p.halo_size ), 0, int( system.p.subgrid_row_offset ) };
            DSL::EnvGeometry eg;
            eg.L_x = system.p.L_x;
            eg.L_y = system.p.L_y;
            eg.dx = system.p.dx;
            eg.dy = system.p.dy;
            eg.N_c = int( system.p.N_c );
            eg.N_r = int( system.p.N_r );
            eg.halo = cfg.geometry.halo;
            eg.row_offset = cfg.geometry.row_offset;
            eg.stage_stride = cfg.geometry.row_offset * ( cfg.geometry.N_r + 2 * cfg.geometry.halo );
            cfg.env_geometry = eg;
            cfg.env_prelude = DSL::emitEnvelopeFunction( spec, eg, spec.elem, false,
                                                         DSL::EnvLayerFilter::CachedOnly );

            DSL::DslSource src;
            src.inputs.push_back( { DSL::kEnvelopeOriginBinding, { DSL::VectorType::Int32 }, false } );
            src.scalars.push_back( { "t", { DSL::VectorType::Float64, DSL::VectorType::Float32 } } );
            src.outputs.push_back( { "env", m->types, false } );
            const std::string idx = "i + k * stage_stride";
            std::string body = "for (int k = 0; k < " + std::to_string( spec.layers.size() ) + "; ++k)\n";
            body += "    env[" + idx + "] = " + DSL::envelopeCallExpression( key.env_fill_slot, idx ) + ";\n";
            src.body = std::move( body );
            meta = DSL::emitKernel( src, cfg );
            break;
        }
    }

    std::string geo = "|geo";
    geo += std::to_string( cfg.geometry.N_c ); geo += ',';
    geo += std::to_string( cfg.geometry.N_r ); geo += ',';
    geo += std::to_string( cfg.geometry.halo ); geo += ',';
    geo += std::to_string( cfg.geometry.ch ); geo += ',';
    geo += std::to_string( cfg.geometry.row_offset ); geo += ',';
    geo += std::to_string( cfg.geometry.subgrid_N_c ); geo += ',';
    geo += std::to_string( cfg.geometry.subgrid_N_r ); geo += ',';
    geo += std::to_string( cfg.geometry.subgrids_columns ); geo += ',';
    geo += std::to_string( cfg.geometry.subgrids_rows ); geo += ',';
    geo += std::to_string( cfg.geometry.subgrid_halo );
    geo += "|bs" + std::to_string( cfg.block_size );
    geo += "|sys" + System::activeDocument().name;
    {
        std::string defs;
        for ( const auto& [name, value] : cfg.flag_defines ) {
            defs += name; defs += '='; defs += value; defs += ';';
        }
        geo += "|fh" + DSL::hex64( DSL::fnv1a64( defs ) );
    }

    if ( !cfg.env_slots.empty() )
        geo += "|env" + DSL::hex64( DSL::fnv1a64( envSpecSignature( cfg.env_slots ) ) );

    const std::string family_geo = kstr + geo;
    const std::string full_key = family_geo + "|src" + DSL::hex64( DSL::fnv1a64( meta.source ) );
    return Emitted{ std::move( meta ), full_key, family_geo };
}

std::string KernelRuntime::emitContextFingerprint( const Key& ) const {
    const auto& system = solverSystem( solver_ );
    const auto& p = system.p;
    std::string fp = "defs";
    for ( const auto& [name, value] : system.guard_defines ) {
        fp += name;
        fp += '=';
        fp += std::to_string( value );
        fp += ';';
    }
    fp += "|bs" + std::to_string( system.block_size );
    fp += "|bk";
    fp += flagText( system.bake_parameters );
    fp += "|pc" + std::to_string( int( ceiling() ) );
    fp += "|tg" + std::to_string( int( target() ) );
    fp += "|sy" + System::activeDocument().name;
    fp += "|geo" + std::to_string( p.N_c ) + ',' + std::to_string( p.N_r ) + ','
                 + std::to_string( p.subgrid_N_c ) + ',' + std::to_string( p.subgrid_N_r ) + ','
                 + std::to_string( p.halo_size ) + ',' + std::to_string( p.subgrid_row_offset );
    fp += "|pb";
    fp += flagText( p.periodic_boundary_x );
    fp += flagText( p.periodic_boundary_y );
    fp += "|ab" + std::to_string( (double)p.boundary_x.absorber ) + ',' + std::to_string( (double)p.boundary_y.absorber );
    fp += "|hm" + std::to_string( solverHaloMapSize( solver_ ) );
    fp += "|env" + envSpecSignature( System::inlineEnvelopeSpecs( system, &solverForcedCachedLayers( solver_ ) ) );
    return fp;
}

std::string KernelRuntime::bakedScalarFingerprint( const DSL::DslKernel& meta ) const {
    if ( !solverSystem( solver_ ).bake_parameters ) return {};

    std::string fp;
    for ( const DSL::Binding& b : meta.bindings ) {
        if ( b.baked_value.empty() ) continue;
        ScalarValue v;
        try {
            v = scalarValue( b.name );
        } catch ( const std::exception& ) {
            continue;
        }
        fp += b.name;
        fp += '=';
        fp += literal( v.re );
        fp += ',';
        fp += literal( v.im );
        fp += ';';
    }
    return fp;
}

KernelRuntime::CompiledKernel& KernelRuntime::kernel( const Key& key, const std::string& kstr ) {
    if ( auto memo = emit_memo_.find( kstr ); memo != emit_memo_.end() ) {
        const EmitMemo& m = memo->second;
        if ( m.fingerprint == emitContextFingerprint( key ) + '|' + bakedScalarFingerprint( m.emitted.meta ) ) {
            if ( auto it = kernels_.find( m.emitted.full_key ); it != kernels_.end() )
                return *it->second;
            return compileKernel( key, m.emitted );
        }
    }

    Emitted em = emitKernel( key, kstr );
    const std::string fingerprint = emitContextFingerprint( key ) + '|' + bakedScalarFingerprint( em.meta );
    emit_memo_[kstr] = EmitMemo{ em, fingerprint };

    auto it = kernels_.find( em.full_key );
    if ( it != kernels_.end() ) return *it->second;

    dumpKernelSource( key, em.full_key, em.meta );

    return compileKernel( key, std::move( em ) );
}

KernelRuntime::CompiledKernel* KernelRuntime::currentVariant( const std::string& family_geo ) {
    auto it = variant_key_.find( family_geo );
    if ( it == variant_key_.end() ) return nullptr;
    auto k = kernels_.find( it->second );
    return k != kernels_.end() ? k->second.get() : nullptr;
}

void KernelRuntime::install( const std::string& full_key, const std::string& family_geo,
                             std::unique_ptr<CompiledKernel> ck ) {
    auto it = variant_key_.find( family_geo );
    if ( it != variant_key_.end() && it->second != full_key ) {
        if ( auto dead = kernels_.find( it->second ); dead != kernels_.end() ) {
            retired_.push_back( std::move( dead->second ) );
            kernels_.erase( dead );
        }
    }
    variant_key_[family_geo] = full_key;
    kernels_[full_key] = std::move( ck );
}

void KernelRuntime::purgeArgLists() {
    for ( auto it = arglists_.begin(); it != arglists_.end(); ) {
        const auto pos = it->first.find( "|mb" );
        const std::string identity = pos == std::string::npos ? it->first : it->first.substr( 0, pos );
        if ( kernels_.count( identity ) ) { ++it; continue; }
        it = arglists_.erase( it );
    }
}

void KernelRuntime::prefetchKernel( const Key& key ) {
    const std::string key_str = key.cacheKey();
    Emitted em = emitKernel( key, key_str );
    if ( kernels_.count( em.full_key ) ) return;

    dumpKernelSource( key, em.full_key, em.meta );

    auto& system = solverSystem( solver_ );
    std::unique_lock<std::mutex> lk( async_mutex_ );
    if ( async_errors_.count( em.full_key ) || async_results_.count( em.full_key )
         || async_inflight_.count( em.full_key ) )
        return;
    async_queue_.push_back( AsyncRequest{ em.full_key, em.family_geo,
                                          system.bake_parameters,
                                          system.jit.debug.dump_kernels && system.jit.debug.dump_cuda,
                                          system.jit.debug.dump_kernels && system.jit.debug.dump_asm,
                                          system.jit.verbose,
                                          key, std::move( em.meta ) } );
    async_inflight_[em.full_key] = system.p.t;
    async_cv_.notify_one();
}

KernelRuntime::CompiledKernel& KernelRuntime::compileKernel( const Key& key, Emitted em ) {
    auto& system = solverSystem( solver_ );
    const bool may_use_fallback = system.jit.stall != SystemParameters::JitConfig::Stall::Always;
    std::unique_lock<std::mutex> lk( async_mutex_ );

    if ( auto eit = async_errors_.find( em.full_key ); eit != async_errors_.end() )
        throw std::runtime_error( "KernelRuntime: compile failed for '" + em.full_key + "': " + eit->second );
    if ( auto it = async_results_.find( em.full_key ); it != async_results_.end() )
        return takeReadyResult( lk, em.full_key, em.family_geo );
    if ( async_inflight_.count( em.full_key ) ) {
        if ( may_use_fallback )
            if ( CompiledKernel* fb = currentVariant( em.family_geo ) ) return *fb;
        const auto wait_start = std::chrono::steady_clock::now();
        async_cv_.wait( lk, [&] {
            return async_results_.count( em.full_key ) || async_errors_.count( em.full_key ) || async_stop_;
        } );
        if ( async_stop_ ) throw std::runtime_error( "KernelRuntime: compile interrupted (worker stopped)" );
        if ( auto eit = async_errors_.find( em.full_key ); eit != async_errors_.end() )
            throw std::runtime_error( "KernelRuntime: compile failed for '" + em.full_key + "': " + eit->second );
        if ( system.jit.verbose )
            printNote( "JIT stall: waited " + std::to_string( msSince( wait_start ) ) + " ms for "
                       + familyName( key.family ) );
        return takeReadyResult( lk, em.full_key, em.family_geo );
    }
    if ( may_use_fallback ) {
        if ( CompiledKernel* fb = currentVariant( em.family_geo ) ) {
            async_queue_.push_back( AsyncRequest{ em.full_key, em.family_geo,
                                                  system.bake_parameters,
                                                  system.jit.debug.dump_kernels && system.jit.debug.dump_cuda,
                                                  system.jit.debug.dump_kernels && system.jit.debug.dump_asm,
                                                  system.jit.verbose,
                                                  key, std::move( em.meta ) } );
            async_inflight_[em.full_key] = system.p.t;
            async_cv_.notify_one();
            return *fb;
        }
    }
    lk.unlock();
    return compileInline( key, std::move( em ) );
}

KernelRuntime::CompiledKernel& KernelRuntime::compileInline( const Key& key, Emitted em ) {
    auto& system = solverSystem( solver_ );
    const bool want_cuda = system.jit.debug.dump_kernels && system.jit.debug.dump_cuda;
    const bool want_asm = system.jit.debug.dump_kernels && system.jit.debug.dump_asm;
    const auto started = std::chrono::steady_clock::now();
    CompileOutcome res = compileProgram( em.meta, toolchain_, want_asm );
    printNote( compileNote( key, system.bake_parameters )
               + ( res.from_cache ? " [loaded from cache]" : "" )
               + ( system.jit.verbose ? " " + std::to_string( msSince( started ) ) + " ms on thread "
                                            + compileThreadLabel()
                                      : "" ) );
    if ( want_cuda && !res.from_cache )
        dumpKernelCuda( key, em.meta, res.aux_source );
    else if ( want_cuda && res.from_cache )
        warnWarmCacheDumpOnce();
    if ( want_asm && !res.from_cache )
        dumpKernelAsm( key, em.meta, res.asm_artifacts );
    else if ( want_asm && res.from_cache )
        warnWarmCacheDumpOnce();
    auto ck = makeCompiledKernel( em.full_key, std::move( em.meta ), std::move( res.program ), res.cost );
    install( em.full_key, em.family_geo, std::move( ck ) );
    return *kernels_[em.full_key];
}

KernelRuntime::CompiledKernel& KernelRuntime::takeReadyResult( std::unique_lock<std::mutex>& lk,
                                                               const std::string& full_key,
                                                               const std::string& family_geo ) {
    auto ck = std::move( async_results_[full_key].kernel );
    std::string note = std::move( async_results_[full_key].note );
    async_results_.erase( full_key );
    lk.unlock();
    install( full_key, family_geo, std::move( ck ) );
    if ( !note.empty() ) printNote( note );
    return *kernels_[full_key];
}

std::unique_ptr<KernelRuntime::CompiledKernel> KernelRuntime::makeCompiledKernel(
    const std::string& full_key, DSL::DslKernel meta, std::unique_ptr<KernelProgram> program,
    const KernelCostStore::Cost& cost ) {
    auto ck = std::make_unique<CompiledKernel>( std::move( meta ), std::move( program ) );
    ck->identity = full_key;
    ck->cost = cost;

    for ( const DSL::Binding& b : ck->meta.bindings ) {
        if ( b.is_matrix || b.is_shared || !b.baked_value.empty() ) continue;
        ck->scalar_slots[b.selected].push_back( b.name );
    }
    return ck;
}

void KernelRuntime::installReadyKernels() {
    retired_.clear();

    stallForOverdueCompiles();

    std::vector<AsyncResult> ready;
    {
        std::lock_guard<std::mutex> lk( async_mutex_ );
        if ( async_results_.empty() ) return;
        for ( auto& [key, res] : async_results_ ) ready.push_back( std::move( res ) );
        async_results_.clear();
    }
    for ( auto& res : ready ) {
        install( res.full_key, res.family_geo, std::move( res.kernel ) );
        if ( !res.note.empty() ) printNote( res.note );
    }
    purgeArgLists();
    solverMarkParametersDirty( solver_ );
    printNote( "JIT kernel ready — re-recording execution plan" );
}

bool KernelRuntime::compileQueueIdle() const {
    std::lock_guard<std::mutex> lk( async_mutex_ );
    return async_queue_.empty() && async_inflight_.empty();
}

void KernelRuntime::stallForOverdueCompiles() {
    auto& system = solverSystem( solver_ );
    const auto& cfg = system.jit;
    if ( cfg.stall != SystemParameters::JitConfig::Stall::After ) return;

    std::unique_lock<std::mutex> lk( async_mutex_ );
    if ( async_inflight_.empty() ) return;

    const Type::real now = system.p.t;
    std::vector<std::string> overdue;
    for ( const auto& [full_key, queued_t] : async_inflight_ )
        if ( now - queued_t >= cfg.stall_for ) overdue.push_back( full_key );
    if ( overdue.empty() ) return;

    const auto wait_start = std::chrono::steady_clock::now();
    async_cv_.wait( lk, [&] {
        if ( async_stop_ ) return true;
        for ( const auto& k : overdue )
            if ( async_inflight_.count( k ) ) return false;
        return true;
    } );
    if ( cfg.verbose )
        printNote( "JIT stall: waited " + std::to_string( msSince( wait_start ) ) + " ms for "
                   + std::to_string( overdue.size() ) + " kernel(s) at t = "
                   + PHOENIX::CLIO::to_str( now ) + " ps" );
}

void KernelRuntime::prewarm() {
    const auto& sys = solverSystem( solver_ );

    if ( sys.p.halo_size == 0 ) return;

    Key key;
    key.family = Family::Physics;
    key.stage = 1;
    key.ch = int( sys.p.halo_size ) - int( sys.stencil_radius );

    Emitted em = emitKernel( key, key.cacheKey() );
    {
        std::unique_lock<std::mutex> lk( async_mutex_ );
        if ( kernels_.count( em.full_key ) || async_inflight_.count( em.full_key ) ) return;
        async_queue_.push_back( AsyncRequest{ em.full_key, em.family_geo,
                                              sys.bake_parameters,
                                              sys.jit.debug.dump_kernels && sys.jit.debug.dump_cuda,
                                              sys.jit.debug.dump_kernels && sys.jit.debug.dump_asm,
                                              sys.jit.verbose,
                                              key, std::move( em.meta ) } );
        async_inflight_[em.full_key] = sys.p.t;
    }
    async_cv_.notify_one();
}

void KernelRuntime::kernelSync( const Key& key ) {
    Emitted em = emitKernel( key, key.cacheKey() );
    if ( kernels_.count( em.full_key ) ) return;
    dumpKernelSource( key, em.full_key, em.meta );
    compileInline( key, std::move( em ) );
}

std::vector<std::pair<int, int>> KernelRuntime::fusedTileCandidates( const Key& key ) {
    const auto& system = solverSystem( solver_ );
    const int sub_c = int( system.p.subgrid_N_c );
    const int sub_r = int( system.p.subgrid_N_r );

    static const int kCandidates[] = { 64, 48, 32, 24, 16, 12, 8, 6, 4, 2, 1 };
    std::vector<std::pair<int, int>> out;
    for ( int t : kCandidates ) {
        const int tc = std::min( t, sub_c );
        const int tr = std::min( t, sub_r );
        if ( tc < 1 || tr < 1 ) continue;
        if ( !out.empty() && out.back() == std::make_pair( tc, tr ) ) continue;
        Key candidate = key;
        candidate.fused_tile_c = tc;
        candidate.fused_tile_r = tr;
        try {
            (void)emitKernel( candidate, candidate.cacheKey() );
            out.emplace_back( tc, tr );
        } catch ( const std::exception& ) {
        }
    }
    return out;
}

bool KernelRuntime::fusedTileFits( const Key& key, int tile_c, int tile_r ) {
    if ( tile_c < 1 || tile_r < 1 ) return false;
    Key candidate = key;
    candidate.fused_tile_c = tile_c;
    candidate.fused_tile_r = tile_r;
    try {
        (void)emitKernel( candidate, candidate.cacheKey() );
        return true;
    } catch ( const std::exception& ) {
        return false;
    }
}

std::pair<int, int> KernelRuntime::chooseFusedTile( const Key& key ) {
    const auto& system = solverSystem( solver_ );
    const int sub_c = int( system.p.subgrid_N_c );
    const int sub_r = int( system.p.subgrid_N_r );

    const std::vector<std::pair<int, int>> tiles = fusedTileCandidates( key );
    if ( tiles.empty() ) return { 0, 0 };

    const int sm = dispatcher_.deviceMultiprocessorCount();
    if ( sm > 0 ) {
        for ( const auto& [tc, tr] : tiles ) {
            const long long blocks_c = ( sub_c + tc - 1 ) / tc;
            const long long blocks_r = ( sub_r + tr - 1 ) / tr;
            if ( blocks_c * blocks_r >= sm ) return { tc, tr };
        }
    }
    return tiles.front();
}

void KernelRuntime::workerMain( DSL::JitToolchain tool ) {
    bindWorkerThread();

    for ( ;; ) {
        AsyncRequest req;
        {
            std::unique_lock<std::mutex> lk( async_mutex_ );
            async_cv_.wait( lk, [&] { return async_stop_ || !async_queue_.empty(); } );
            if ( async_stop_ && async_queue_.empty() ) return;
            req = std::move( async_queue_.front() );
            async_queue_.pop_front();
        }
        try {
            const auto started = std::chrono::steady_clock::now();
            CompileOutcome res = compileProgram( req.meta, tool, req.dump_asm );
            const auto elapsed_ms = msSince( started );
            if ( req.dump_cuda && !res.from_cache ) dumpKernelCuda( req.key, req.meta, res.aux_source );
            else if ( req.dump_cuda && res.from_cache ) warnWarmCacheDumpOnce();
            if ( req.dump_asm && !res.from_cache ) dumpKernelAsm( req.key, req.meta, res.asm_artifacts );
            else if ( req.dump_asm && res.from_cache ) warnWarmCacheDumpOnce();
            auto ck = makeCompiledKernel( req.full_key, std::move( req.meta ), std::move( res.program ), res.cost );
            std::string note = compileNote( req.key, req.baked )
                               + ( res.from_cache ? " [loaded from cache]" : "" )
                               + ( req.verbose ? " " + std::to_string( elapsed_ms ) + " ms on thread "
                                                     + compileThreadLabel()
                                               : "" );
            {
                std::lock_guard<std::mutex> lk( async_mutex_ );
                async_inflight_.erase( req.full_key );
                async_results_[req.full_key] = AsyncResult{ req.full_key, req.family_geo,
                                                            std::move( ck ), std::move( note ) };
            }
            async_cv_.notify_all();
        } catch ( const std::exception& e ) {
            std::lock_guard<std::mutex> lk( async_mutex_ );
            async_inflight_.erase( req.full_key );
            async_errors_[req.full_key] = e.what();
            async_cv_.notify_all();
        }
    }
}

std::string KernelRuntime::compileNote( const Key& key, bool baked ) const {
    std::ostringstream note;
    note << "JIT compiled " << familyName( key.family ) << " (stage " << key.stage
         << ", baked=" << ( baked ? "yes" : "no" ) << ")";
    return note.str();
}

std::string KernelRuntime::compileThreadLabel() {
    std::ostringstream os;
    os << std::this_thread::get_id();
    return os.str();
}

std::string KernelRuntime::debugDumpDir() const {
    auto& system = solverSystem( solver_ );
    const auto& dbg = system.jit.debug;
    return dbg.path.empty() ? system.filehandler.outputPath + "debug/kernels/" : dbg.path;
}

bool KernelRuntime::debugSelects( const Key& key, const DSL::DslKernel& meta ) const {
    const auto& dbg = solverSystem( solver_ ).jit.debug;
    if ( !dbg.dump_kernels ) return false;
    if ( dbg.filter.empty() ) return true;
    return CLIO::globMatch( dbg.filter, familyName( key.family ) ) || CLIO::globMatch( dbg.filter, meta.entry_name );
}

void KernelRuntime::dumpKernelSource( const Key& key, const std::string& key_str, const DSL::DslKernel& meta ) const {
    if ( !debugSelects( key, meta ) ) return;

    const std::string dir = debugDumpDir();
    std::error_code ec;
    std::filesystem::create_directories( dir, ec );
    if ( ec ) {
        PHOENIX::print::error( "--debug kernels: cannot create '" + dir + "': " + ec.message() );
        return;
    }

    const std::string stem = std::string( familyName( key.family ) ) + "_s" + std::to_string( key.stage )
                             + "_" + meta.entry_name + "_" + DSL::hex64( DSL::fnv1a64( meta.source ) );
    const std::string file = dir + stem + ".slang";
    {
        std::ofstream out( file, std::ios::binary );
        if ( !out ) {
            PHOENIX::print::error( "--debug kernels: cannot write '" + file + "'" );
            return;
        }
        out << meta.source;
    }
    {
        std::ofstream idx( dir + "index.txt", std::ios::app );
        if ( idx ) idx << stem << ".slang\t" << key_str << "\n";
    }

    if ( solverSystem( solver_ ).jit.debug.to_stdout )
        PHOENIX::print::plain( "\n// ===== " + stem + " =====\n" + meta.source );

    PHOENIX::print::debug( "Dumped kernel " + stem + ".slang", PHOENIX::print::Style::Secondary );
}

void KernelRuntime::dumpKernelCuda( const Key& key, const DSL::DslKernel& meta, const std::string& aux_source ) const {
    if ( aux_source.empty() || !debugSelects( key, meta ) ) return;
    const std::string dir = debugDumpDir();
    const std::string stem = std::string( familyName( key.family ) ) + "_s" + std::to_string( key.stage )
                             + "_" + meta.entry_name + "_" + DSL::hex64( DSL::fnv1a64( meta.source ) );
    std::ofstream out( dir + stem + ".cu", std::ios::binary );
    if ( out ) out << aux_source;
}

void KernelRuntime::warnWarmCacheDumpOnce() const {
    if ( warm_dump_warned_.exchange( true ) ) return;
    PHOENIX::print::warn( "--jit debug: the kernel came from the JIT disk cache, so only the .slang source and index.txt were written; "
                          "the CUDA translation (.cu) and assembly (.ptx/.sass, or .spvasm on Vulkan) are only produced by an actual compile. "
                          "Re-run with `--jit alwaysrecompile` (or `--jit nocache`, or a fresh `--jit cache <dir>`) to emit them. "
                          "This warning is printed once per run." );
}

void KernelRuntime::dumpKernelAsm( const Key& key, const DSL::DslKernel& meta,
                                   const std::vector<AsmArtifact>& artifacts ) const {
    if ( artifacts.empty() || !debugSelects( key, meta ) ) return;
    const std::string dir = debugDumpDir();
    const std::string stem = std::string( familyName( key.family ) ) + "_s" + std::to_string( key.stage ) + "_" + meta.entry_name;
    for ( const AsmArtifact& a : artifacts ) {
        if ( a.text.empty() ) continue;
        std::ofstream out( dir + stem + a.ext, std::ios::binary );
        if ( out ) out << a.text;
    }
    PHOENIX::print::debug( "Dumped assembly for " + stem, PHOENIX::print::Style::Secondary );
}

KernelRuntime::ScalarValue KernelRuntime::scalarValue( const std::string& name ) const {
    const auto& sys = solverSystem( solver_ );
    ScalarValue v;
    auto re = [&]( double x ) { v.re = x; return v; };
    auto fromParam = [&]( const ParamValue& value, ScalarValue& out ) -> bool {
        if ( const auto* r = std::get_if<Type::real>( &value ) ) { out.re = (double)*r; return true; }
        if ( const auto* c = std::get_if<Type::complex>( &value ) ) { out.re = c->real(); out.im = c->imag(); return true; }
        if ( const auto* i = std::get_if<int>( &value ) ) { out.re = (double)*i; return true; }
        if ( const auto* b = std::get_if<bool>( &value ) ) { out.re = *b ? 1.0 : 0.0; return true; }
        return false;
    };

    if ( const System::BuiltinScalar* b = System::findBuiltinScalar( name ); b && b->get ) {
        fromParam( b->get( sys ), v );
        return v;
    }

    if ( name == "n_pumps" ) return re( double( solverPumpCount( solver_ ) ) );
    if ( name == "n_pulses" ) return re( double( solverPulseCount( solver_ ) ) );
    if ( name == "n_potentials" ) return re( double( solverPotentialCount( solver_ ) ) );
    if ( name.size() > 2 && name[0] == 'n' && name[1] == '_' ) {
        const std::string slot = name.substr( 2 );
        if ( const Envelope* e = sys.envelopeSlot( slot ) )
            return re( double( e->groupSize() ) );
    }

    if ( name == "lo_init" )
        return re( ceiling() == DSL::PrecisionCeiling::FP64 ? std::numeric_limits<double>::max()
                                                            : std::numeric_limits<float>::max() );
    if ( name == "hi_init" )
        return re( ceiling() == DSL::PrecisionCeiling::FP64 ? std::numeric_limits<double>::lowest()
                                                            : std::numeric_limits<float>::lowest() );

    if ( sys.hasSystemValue( name ) && fromParam( sys.systemValue( name ), v ) ) return v;

    throw std::runtime_error( "KernelRuntime: unknown scalar parameter '" + name + "'" );
}

void KernelRuntime::bakeScalars( const DSL::DslSource& src, DSL::EmitConfig& cfg ) const {
    if ( !solverSystem( solver_ ).bake_parameters ) return;
    for ( const DSL::DeclaredScalar& s : src.scalars ) {
        if ( s.name == "t" || s.name == "dt" || s.name == "t_max" ) continue;
        if ( s.name == "w" ) continue;
        const ScalarValue v = scalarValue( s.name );
        const DSL::VectorType sel = DSL::resolveType( s.types, cfg.ceiling, s.name );
        const bool wide = sel == DSL::VectorType::Float64 || sel == DSL::VectorType::Complex64;
        const std::string suffix = wide ? "lf" : "";
        if ( sel == DSL::VectorType::Complex32 || sel == DSL::VectorType::Complex64 )
            cfg.bake_set[s.name] = literal( v.re ) + suffix + ", " + literal( v.im ) + suffix;
        else
            cfg.bake_set[s.name] = literal( v.re ) + suffix;
    }
}

void KernelRuntime::syncKernelScalars( CompiledKernel& ck, const std::map<std::string, ScalarValue>* overrides ) {
    for ( auto& [type, names] : ck.scalar_slots ) {
        if ( names.empty() ) continue;
        auto& buf = ck.scalar_buffers[type];
        if ( !buf )
            buf = dispatcher_.getBuffer( names.size() * DSL::vectorTypeSize( type ),
                                         BufferPersistence::PersistentDevice,
                                         "jit_scalar_" + ck.meta.entry_name + "_" + DSL::vectorMemberName( type ) );

        std::vector<std::uint8_t> bytes( names.size() * DSL::vectorTypeSize( type ) );
        for ( std::size_t k = 0; k < names.size(); ++k ) {
            ScalarValue v;
            if ( overrides ) {
                const auto it = overrides->find( names[k] );
                v = it != overrides->end() ? it->second : scalarValue( names[k] );
            } else {
                v = scalarValue( names[k] );
            }
            packScalar( type, bytes.data() + k * DSL::vectorTypeSize( type ), v );
        }
        auto& last = ck.last_scalar_bytes[type];
        if ( last == bytes ) continue;
        last = bytes;
        std::memcpy( buf->hostPtr(), bytes.data(), bytes.size() );
        buf->set();
    }
}

void KernelRuntime::syncPlanKernelScalars() {
    for ( const std::string& full_key : plan_kernel_keys_ ) {
        auto it = kernels_.find( full_key );
        if ( it != kernels_.end() )
            syncKernelScalars( *it->second, nullptr );
    }
}

DSL::KernelArgList& KernelRuntime::arglist( CompiledKernel& ck, const MatrixBindings& matrices,
                                            Type::uint32 subgrid ) {
    const std::string kstr = ck.identity + "|mb" + DSL::hex64( bindingHash( matrices ) );
    auto& slot = arglists_[kstr];
    if ( !slot ) slot = std::make_unique<ArgSlot>();
    auto it = slot->by_subgrid.find( subgrid );
    if ( it != slot->by_subgrid.end() ) return *it->second;

    const auto matrix_resolver = [&]( const std::string& name, DSL::SlangBuffer& out ) -> bool {
        auto m = matrices.find( name );
        if ( m == matrices.end() ) return false;
        out = m->second;
        return true;
    };
    const auto vector_resolver = [&]( DSL::VectorType t, DSL::SlangBuffer& out ) -> bool {
        auto b = ck.scalar_buffers.find( t );
        if ( b == ck.scalar_buffers.end() ) return false;
        const DeviceAddress address = b->second->deviceAddress();
        if ( address == 0 ) return false;
        out = { reinterpret_cast<const void*>( address ), b->second->sizeBytes() / DSL::vectorTypeSize( t ) };
        return true;
    };

    auto list = DSL::KernelArgList::make( ck.meta, matrix_resolver, vector_resolver );
    auto emplaced = slot->by_subgrid.emplace( subgrid, std::make_unique<DSL::KernelArgList>( std::move( list ) ) );
    return *emplaced.first->second;
}

void KernelRuntime::recordLaunchCost( const std::string& name, const Key& key, CompiledKernel& ck,
                                      const DSL::KernelArgList& al, const LaunchShape& shape ) const {
    KernelCostStore::Cost cost = ck.cost;

    cost.elements = std::uint64_t( shape.gx ) * shape.bx * shape.gy * shape.by * shape.gz * shape.bz;

    std::size_t used_stages = 0;
    for ( double w : key.weights )
        if ( w != 0.0 ) ++used_stages;

    for ( const auto& nb : al.named() ) {
        if ( nb.is_pointer ) continue;

        const DSL::Binding* decl = nullptr;
        for ( const DSL::Binding& b : ck.meta.bindings )
            if ( b.name == nb.name ) {
                decl = &b;
                break;
            }
        if ( !decl ) continue;

        if ( !decl->used ) continue;

        const std::size_t elem = nb.buffer.actual_elem_bytes ? nb.buffer.actual_elem_bytes
                                                             : DSL::vectorTypeSize( decl->selected );
        std::uint64_t count = std::uint64_t( nb.buffer.count );
        if ( nb.name == "k" && !key.weights.empty() && used_stages < key.weights.size() )
            count = count / key.weights.size() * used_stages;
        const std::uint64_t bytes = count * elem;

        if ( decl->readwrite )
            cost.write_bytes += bytes;
        else
            cost.read_bytes += bytes;
    }

    KernelCostStore::record( name, cost );
    ck.cost_published = true;
}

void KernelRuntime::launch( const Key& key, const MatrixBindings& matrices, Type::uint32 subgrid,
                            LaunchShape shape, const char* prefix, Type::uint32 label_index, StreamHandle stream,
                            const std::map<std::string, ScalarValue>* overrides ) {
    if ( prefetch_ ) {
        prefetchKernel( key );
        return;
    }

    const std::string key_str = key.cacheKey();
    CompiledKernel& ck = kernel( key, key_str );

    if ( stream != nullptr )
        plan_kernel_keys_.insert( ck.identity );

    if ( preparing_ || !capturing_ )
        syncKernelScalars( ck, overrides );

    DSL::KernelArgList& al = arglist( ck, matrices, subgrid );
    if ( preparing_ ) return;

    if ( capture_sink_ ) {
        CapturedLaunch c;
        c.label = prefix;
        if ( label_index ) c.label += std::to_string( label_index );
        c.key = key;
        c.matrices = matrices;
        c.subgrid = subgrid;
        c.shape = shape;
        c.prefix = prefix;
        c.label_index = label_index;
        if ( overrides ) {
            c.overrides = *overrides;
            c.has_overrides = true;
        }
        capture_sink_->push_back( std::move( c ) );
    }

    if ( !ck.cost_published ) {
        std::string name( prefix );
        if ( label_index ) name += std::to_string( label_index );
        recordLaunchCost( name, key, ck, al, shape );
    }

    if ( PHOENIX::Bench::active() ) {
        std::string name( prefix );
        if ( label_index ) name += std::to_string( label_index );
        PHOENIX::Bench::current()->begin( name );
        ck.program->launch( shape, al, stream );
        PHOENIX::Bench::current()->end();
    } else {
        ck.program->launch( shape, al, stream );
    }
}

}


