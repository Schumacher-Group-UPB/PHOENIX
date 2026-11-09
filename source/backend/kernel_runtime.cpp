// KernelRuntime implementation (include/backend/kernel_runtime.hpp).
// Emits + compiles + caches the DSL physics/summation/SSFM kernels, materializes
// the per-kernel scalar buffers and owns the launch argument lists. Host-compiled
// and backend-neutral: it must not reach for any CUDA/NVRTC header; the module/
// launch tail and the toolchain probe are the backend's.

#include "backend/kernel_runtime.hpp"

#include <cstdlib>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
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

std::string unquote( std::string s ) {
    if ( s.size() >= 2 && s.front() == '"' && s.back() == '"' ) s = s.substr( 1, s.size() - 2 );
    return s;
}

// Directory of the running executable, best-effort (empty on failure). This is
// the first place the runtime looks for bundled assets (slangc).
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

bool regularFile( const std::string& p ) {
    if ( p.empty() ) return false;
    std::error_code ec;
    return std::filesystem::is_regular_file( p, ec );
}

// Resolve the `slangc` executable. Precedence (so an extracted bundle "just
// works", and a system install is still honoured):
//   1. beside the executable: <exe_dir>/slangc[.exe], <exe_dir>/bin/slangc[.exe]
//   2. PHOENIX_SLANGC (a file, or a directory containing slangc)
//   3. `slangc` on PATH
//   4. the build-time baked path (in-tree dev fallback)
// Returns an empty string when nothing is found; the caller reports it.
// `bundled` (optional) is set true when the hit came from case 1.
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

    candidates.push_back( { unquote( PHOENIX_SLANGC ), false } ); // baked dev fallback

    for ( const Candidate& c : candidates ) {
        if ( regularFile( c.path ) ) {
            if ( bundled ) *bundled = c.bundled;
            return c.path;
        }
    }
    return {};
}

// NOTE: there is deliberately no `slangc --version` probe here. The CLI does not
// expose a stable version flag across Slang releases (v2026.14.1 rejects
// `--version`), so a probe would be both fragile and noisy. Releases bundle the
// tested Slang, which removes drift; an env/PATH-supplied Slang is the user's
// responsibility.

// Identity of one launch's buffer set. A compiled kernel is SHARED across buffer
// sets (they have identical codegen), but its argument list is not: the arglist
// holds the device pointers themselves, so it must be cached per
// (kernel, subgrid, bindings) and never per (kernel, subgrid) alone. Distinct
// launches can share a Key while binding different buffers, and reusing the
// first one's pointers would silently read unwritten device memory.
//
// MatrixBindings is a std::map, so iteration order — and therefore the hash — is
// deterministic across launches.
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

// Shortest-round-trip decimal literal for baked scalars (w, weights use the
// summation emitter's own 17-digit formatter). snprintf, not ostringstream:
// cacheKey() runs on the per-launch hot path in non-graph (benchmark/adaptive)
// mode.
std::string literal( double value ) {
    char buf[64];
    std::snprintf( buf, sizeof( buf ), "%.17g", value );
    return buf;
}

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

const char* elemText( KernelRuntime::Elem e ) {
    return e == KernelRuntime::Elem::Real ? "r" : "c";
}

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

// The numeric map id the reduce_extrema_blocks DSL body branches on
// (0 = |x|^2, 1 = Re, 2 = Im, 3 = |x|). Deliberately distinct from the enum's
// storage order so the DSL contract is explicit and stable.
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

const char* flagText( bool value ) {
    return value ? "1" : "0";
}

// `$T` expansion for the halo transfer/sync family (halo_sync.dsl,
// halo_to_subgrid.dsl, halo_to_full.dsl). Those bodies only move elements, so
// one source serves both families.
const char* haloElemTypes( KernelRuntime::Elem elem ) {
    return elem == KernelRuntime::Elem::Real ? "float64 | float32 | float16"
                                             : "complex64 | complex32";
}

// Bake the active system's evaluated guard map into every physics/SSFM variant
// as `#define <guard> 0|1`. The map is refreshed on every live edit that can
// flip a guard (see SystemParameters::refreshGuards /
// Solver::refreshGuardsAndReconcile), so a live feature toggle re-emits the
// kernel with the new defines.
void mergeGuardDefines( std::map<std::string, std::string>& defines,
                        const std::map<std::string, int>& guards ) {
    for ( const auto& [name, value] : guards )
        if ( defines.find( name ) == defines.end() )
            defines[name] = std::to_string( value );
}

// Canonical, deterministic serialization of the device-inline envelope specs:
// the codegen identity of a variant that carries inlined envelopes. Used both
// as the memo fingerprint component and the variant-group digest, so a
// cached<->device toggle or a parameter edit can never be served a stale
// inline kernel as its async fallback.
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

long long msSince( std::chrono::steady_clock::time_point start ) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start ).count();
}

void printNote( const std::string& msg ) {
    PHOENIX::print::info( msg, PHOENIX::print::Style::Secondary );
}

} // namespace

std::string KernelRuntime::Key::cacheKey() const {
    std::string s = std::string( familyName( family ) );
    s += "|s" + std::to_string( stage );
    s += "|ch" + std::to_string( ch );
    s += "|w" + literal( w );
    // NOTE: the six legacy feature booleans (tetm/reservoir/pulse/pump/potential/
    // stochastic) are deliberately NOT part of this key. Since C1 the
    // authoritative feature selection is the system document's evaluated guard
    // map, which emitKernel() bakes into the emitted source and folds into the
    // variant group as a define-map hash (the `|fh` field below). The map is
    // refreshed on live edits, so a mid-run toggle yields a new variant here.
    s += "|c" + std::string( flagText( complex_dt ) );
    s += "|rst" + std::string( flagText( reset ) );
    // The declared state component count is part of the codegen identity (the
    // emitted source binds one accessor pair per component).
    s += "|nc" + std::to_string( components );
    s += "|e" + std::string( elemText( elem ) );
    s += "|m" + std::string( mapText( map ) );
    s += "|a" + std::to_string( axis );
    s += "|n" + std::to_string( n );
    // Strided reduce pass-1 domain (0/0 = contiguous).
    s += "|rc" + std::to_string( reduce_cols ) + "," + std::to_string( reduce_stride );
    // Gather region + compact output shape (baked into the emitted body).
    s += "|gg" + std::to_string( gather_x0 ) + "," + std::to_string( gather_y0 ) + ","
         + std::to_string( gather_sx ) + "," + std::to_string( gather_sy ) + ","
         + std::to_string( gather_out_w ) + "," + std::to_string( gather_full_w );
    // halo transfer layout (the matrix's own geometry; part of codegen)
    s += "|g" + std::to_string( grid.full_cols ) + "," + std::to_string( grid.full_rows ) + ","
         + std::to_string( grid.subgrids_columns ) + "," + std::to_string( grid.subgrids_rows ) + ","
         + std::to_string( grid.subgrid_cols ) + "," + std::to_string( grid.subgrid_rows ) + ","
         + std::to_string( grid.halo );
    s += "|wt:";
    for ( std::size_t i = 0; i < weights.size(); ++i ) {
        if ( i ) s += ',';
        s += literal( weights[i] );
    }
    // The summation hook is selected per state component, so the component is
    // part of the codegen identity (empty for every other family).
    if ( !hook_target.empty() ) s += "|h:" + hook_target;
    // EnvelopeFill: one kernel per slot (the body and generated helper differ).
    if ( !env_fill_slot.empty() ) s += "|ef:" + env_fill_slot;
    // FusedRK: the inlined fixed-step plan and the tile shape are baked into the
    // emitted source, so both belong to the codegen identity. Serialize the
    // generated action list compactly (verb/index/abscissa/role/weights).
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
    // Every compiler gets its own scratch directory under one run-unique base:
    // slangc's input file is named after the kernel ENTRY name, which does not
    // include the emitted-source hash, so two baked variants of the same key
    // share a filename. As long as each thread writes into its own directory
    // they cannot corrupt each other's input. `host` belongs to the solver
    // thread (compileInline), `w<i>` to compile worker i.
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path work_base =
        std::filesystem::temp_directory_path() / ( "phoenix_jit_" + std::to_string( stamp ) );
    work_base_ = work_base.string();
    toolchain_.work_dir = ( work_base / "host" ).string();
    std::filesystem::create_directories( toolchain_.work_dir );
    toolchain_.quiet = true;
}

// Second construction phase, run from the concrete backend's constructor so the
// virtual probeToolchain() resolves to the backend override (it cannot be called
// from the base constructor).
void KernelRuntime::startWorkers() {
    // The disk-cache identity needs the running device + driver, and NVRTC may
    // need the toolkit include path — all backend-specific.
    probeToolchain( toolchain_ );

    // --jit cache/nocache/alwaysrecompile. A null cache_ is the "no disk cache"
    // state: JitCompiler::compile() falls straight through to compileSlow when
    // setCache got a nullptr.
    const auto& jit_cfg = solverSystem( solver_ ).jit;
    if ( !jit_cfg.no_cache ) {
        cache_ = jit_cfg.cache_dir.empty() ? std::make_unique<DSL::JitCache>()
                                           : std::make_unique<DSL::JitCache>( jit_cfg.cache_dir );
        // Set before the workers start, so every compile path sees it.
        cache_->setBypassLoad( jit_cfg.always_recompile );
    }

    // --jit workers <n>: 0 means "follow --threads" (the host thread count,
    // whose default is hardware_concurrency() - 1). At least one worker always
    // exists so the async fallback path is never starved.
    const int worker_count = std::max(
        1, jit_cfg.workers > 0 ? jit_cfg.workers : int( solverSystem( solver_ ).omp_max_threads ) );
    for ( int i = 0; i < worker_count; ++i ) {
        DSL::JitToolchain tool = toolchain_;
        tool.work_dir = ( std::filesystem::path( work_base_ ) / ( "w" + std::to_string( i ) ) ).string();
        std::filesystem::create_directories( tool.work_dir );
        workers_.emplace_back( [this, tool] { workerMain( tool ); } );
    }
}

// Stop + join the compile workers. Called from the concrete backend's destructor
// BEFORE the derived part is torn down (a worker may be inside compileProgram),
// and again from ~KernelRuntime as a safety net — joined threads are erased, so
// the second call is a no-op.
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
    // Remove this run's scratch tree (<temp>/phoenix_jit_<stamp>/). The workers
    // are joined above, so nothing can be writing into it any more. Without this
    // every run leaks a directory (and its slangc outputs) into %TEMP%. Pure
    // cleanup: a failure to remove must never abort teardown.
    if ( !work_base_.empty() ) {
        std::error_code ec;
        std::filesystem::remove_all( work_base_, ec );
        (void)ec;
    }
}

void KernelRuntime::invalidate() {
    arglists_.clear();
    // The memoized emissions are dropped too: invalidate() is the explicit "the
    // world changed" seam (autotuner re-shape, backend migration) and re-emitting
    // once per kernel afterwards is cheap.
    emit_memo_.clear();
    // Compiled kernels are kept: the compiled-kernel identity
    // includes a hash of the emitted source, so a baked-value edit yields a new
    // key and the previous variant stays installed as the async fallback until
    // its replacement is ready (installReadyKernels evicts it).
}

void KernelRuntime::beginPrepare() { preparing_ = true; }
void KernelRuntime::endPrepare()   { preparing_ = false; }
void KernelRuntime::beginPrefetch() { prefetch_ = true; }
void KernelRuntime::endPrefetch()   { prefetch_ = false; }
void KernelRuntime::beginCapture() { capturing_ = true; }
void KernelRuntime::endCapture()   { capturing_ = false; }

void KernelRuntime::waitAllCompiles() {
    std::unique_lock<std::mutex> lk( async_mutex_ );
    // Workers erase from async_inflight_ on success AND on failure, so a compile
    // error ends the wait instead of hanging it; it surfaces at the next
    // kernel() call for that key.
    async_cv_.wait( lk, [&] {
        return async_stop_ || ( async_queue_.empty() && async_inflight_.empty() );
    } );
}

DSL::PrecisionCeiling KernelRuntime::ceiling() const {
    // Runtime device-precision ceiling (--precision); the DSL kernels compile
    // for it. Host-side values are always fp64 and are packed down by the
    // DeviceArguments / scalar-buffer path.
    return solverSystem( solver_ ).precision;
}

// Bakes the strided-reduce selectors into `cfg`. Always defines
// PHOENIX_REDUCE_STRIDED (0 = contiguous) so the DSL body's `#if` always
// resolves; cols/stride are only needed (and only emitted) when strided.
static void bakeReduceStride( DSL::EmitConfig& cfg, const KernelRuntime::Key& key ) {
    if ( key.reduce_cols > 0 && key.reduce_stride > 0 ) {
        cfg.flag_defines["PHOENIX_REDUCE_STRIDED"] = "1";
        cfg.flag_defines["PHOENIX_REDUCE_COLS"] = std::to_string( key.reduce_cols );
        cfg.flag_defines["PHOENIX_REDUCE_STRIDE"] = std::to_string( key.reduce_stride );
    } else {
        cfg.flag_defines["PHOENIX_REDUCE_STRIDED"] = "0";
    }
}

// Min/max identity sentinels for the extrema and stats finish kernels. The
// literal must match the element type: Slang lexes an unsuffixed decimal as
// `float`, so DBL_MAX would overflow to inf before the `double(...)` cast — the
// `LF` suffix makes it a double literal. A real value can never exceed
// max()/fall below lowest(), so the sentinel never pollutes the true min/max.
static void bakeRangeSentinels( DSL::EmitConfig& cfg ) {
    const bool wide = cfg.ceiling == DSL::PrecisionCeiling::FP64;
    const std::string lo = literal( wide ? std::numeric_limits<double>::max()
                                         : std::numeric_limits<float>::max() );
    const std::string hi = literal( wide ? std::numeric_limits<double>::lowest()
                                         : std::numeric_limits<float>::lowest() );
    cfg.bake_set["lo_init"] = wide ? lo + "LF" : lo;
    cfg.bake_set["hi_init"] = wide ? hi + "LF" : hi;
}

// `kstr` is the caller's already-built key.cacheKey(); it is passed in rather
// than rebuilt because launch() needs the same string for the arglist lookup and
// cacheKey() formats a dozen doubles every call.
//
// The compiled-kernel identity is `kstr` + the baked geometry (the Key covers
// the codegen inputs except the geometry defines, which are baked into the
// emitted source) + a hash of the emitted source. The source hash is what makes
// a baked-value edit (same flags/geometry, new immediates) a NEW kernel:
// without it the old variant would be served with stale baked constants and the
// disk cache would collide. The identity MINUS that hash is the variant group
// (`family_geo`) that keeps the old variant alive as the async-compile fallback:
// two kernels may replace each other only if they differ in baked values alone.
KernelRuntime::Emitted KernelRuntime::emitKernel( const Key& key, const std::string& kstr ) {
    auto& system = solverSystem( solver_ );

    // The physics/SSFM kernels come from the ACTIVE system document (embedded or
    // external), not from the CMake-embedded .dsl files. `in()`/`out()` accessors
    // are resolved to concrete matrix bindings and the solver scalars are
    // declared from the host catalog.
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

    // Envelope inline specs + geometry: the same slots feed every system-derived
    // family (physics / SSFM / fused). No device slots -> the emitted source is
    // byte-identical to the cached path.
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
            // The summation kernel carries the active system's summation hook
            // for this component (text injected at codegen). The feature-flag
            // defines must be baked so the hook's `#if PHOENIX_USE_*` blocks
            // resolve exactly like the physics body.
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
            // Gate the hook's inputs on the same evaluated guard map the body's
            // `#if` blocks resolve against, so the two can never disagree: a live
            // stochastic/reservoir toggle flips the map (and this re-emit) in one
            // step, and a mismatch would emit a reference to an undeclared matrix.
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
            // One tiled kernel computing the whole fixed-step stage sequence in
            // groupshared memory. The physics body is inlined per stage; the
            // system summation hook is selected per state component. The tile
            // shape and the fixed plan ride on the Key (they are baked into the
            // emitted source), so they are part of the codegen identity.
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
            // The static groupshared ceiling is device-specific (CUDA's static
            // per-block limit vs Vulkan's maxComputeSharedMemorySize), so the fit
            // check must be per backend, not the emitter's 48 KiB default.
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
            // The all-stages-in-shared storage is budgeted; a variant over the
            // static groupshared limit must never reach the compiler. The host
            // probes chooseFusedTile() before it asks for a launch, so this is
            // the loud backstop for a caller that skipped the probe.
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
            // An 'auto' nonlinear block is synthesized from the compute body,
            // which interpolates envelopes over the RK stage abscissa `w`. The
            // SSFM has no stages, so bake w = 0 (the `_amp` value at t), exactly
            // what the hand-written SSFM bodies use.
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
            // The map is already expanded to one entry per copied ELEMENT across
            // every subgrid (buildHaloCopies), so its entry count IS the launch
            // domain — one thread per element, no subgrid multiplier.
            const int halo_num = int( solverHaloMapSize( solver_ ) / kHaloCopyStride );
            cfg.geometry = { halo_num, 1, 0, 0, halo_num,
                             int( system.p.subgrid_N_c ), int( system.p.subgrid_N_r ),
                             int( system.p.subgrids_columns ), int( system.p.subgrids_rows ),
                             int( system.p.halo_size ) };
            cfg.flag_defines = { { "PHOENIX_PERIODIC_X", flagText( system.p.periodic_boundary_x ) },
                                 { "PHOENIX_PERIODIC_Y", flagText( system.p.periodic_boundary_y ) } };
            // Absorber strength: integer permille for the #if gate, plus the same
            // value spelled in the element's scalar type for the arithmetic.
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
            // The MATRIX's own subgrid layout (HaloTransferGeometry in the
            // Key), not the solver's: the 1x1 / halo-0 fft display matrices
            // differ from the solver geometry and must scatter/gather against
            // their own layout.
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
            // Fixed block size for the two-pass reduction (matches the host's
            // launch configuration; PHOENIX_BLOCK_SIZE sizes the groupshared).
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
                    // `$T` is the input field, `$P` the flat real partials
                    // buffer. The complex instantiation never offered float16.
                    cfg.type_aliases = {
                        { "$T", key.elem == Elem::Complex ? "complex64 | complex32" : "float64 | float32 | float16" },
                        { "$P", key.elem == Elem::Complex ? "float64 | float32" : "float64 | float32 | float16" },
                    };
                    // 0=|x|^2, 1=Re, 2=Im, 3=|x|. Baked into the pass-1 body; the
                    // map is already in cacheKey, so each map is its own variant.
                    cfg.flag_defines["PHOENIX_REDUCE_MAP"] =
                        std::to_string( dslReduceMapId( key.map ) );
                    bakeReduceStride( cfg, key );
                    meta = DSL::emitKernel( kDslSource_reduce_extrema_blocks, cfg.kernel_name, cfg );
                    break;
                case Family::ReduceStatsBlocks: {
                    // `$T` is the field, `$P` the interleaved real partials.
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
                default: { // ReduceExtremaFinish
                    bakeRangeSentinels( cfg );
                    meta = DSL::emitKernel( kDslSource_reduce_extrema_finish, cfg.kernel_name, cfg );
                    break;
                }
            }
            break;
        }
        case Family::BandwidthProbe: {
            // Pure linear domain: no halo, no subgrids, just key.n elements.
            cfg.geometry = { key.n, 1, 0, 0, key.n };
            meta = DSL::emitKernel( kDslSource_bandwidth_probe, cfg.kernel_name, cfg );
            break;
        }
        case Family::Gather: {
            // Compact output: one thread per requested element reads the
            // full-grid staging buffer. The region (origin/stride/full row
            // stride) and the output width are baked.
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
            // Device-side envelope fill: materialize the whole cached matrix from
            // the SAME generated helper the inline path uses (single source of
            // truth). Full-grid interior per subgrid; halos are synced after.
            const System::SystemDocument& doc = System::activeDocument();
            const System::MatrixDecl* m = doc.matrix( key.env_fill_slot );
            const Envelope* env = system.envelopeSlot( key.env_fill_slot );
            DSL::EnvSlotSpec spec;
            if ( !m || !env
                 || !System::envelopeComputeSpec( *env, key.env_fill_slot, m->types, ceiling(), spec ) )
                throw std::runtime_error( "EnvelopeFill: slot '" + key.env_fill_slot + "' is not expressible" );
            // Honor the adaptive detector: the layers it has switched to cached
            // must be filled (the inline ones are computed in the physics kernel).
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
            // The fill computes only the layers that are read from the matrix
            // (the cached/static ones); inline layers are computed in the physics
            // kernel and their fill entry is unused. The helper is emitted here
            // (filter = CachedOnly, no cache param) rather than through the
            // generic injection, so env_slots stays empty.
            cfg.env_prelude = DSL::emitEnvelopeFunction( spec, eg, spec.elem, /*with_cache=*/false,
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

    // Geometry is part of the compiled kernel's identity (baked into source).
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
    // The baked block size (PHOENIX_BLOCK_SIZE / numthreads) is part of codegen
    // too. It must be in the variant GROUP (not only the emitted-source hash):
    // a kernel baked for block size X is never a valid fallback for a launch
    // shape requesting Y (occupancy/launch-bounds differ), so two block sizes of
    // the same family+geometry are distinct variants, not interchangeable ones.
    geo += "|bs" + std::to_string( cfg.block_size );
    // The active system is part of the variant GROUP: the physics/SSFM kernels
    // come from the system document, so two different systems with the same
    // Key emit genuinely different kernels and must never serve as each other's
    // async fallback.
    geo += "|sys" + System::activeDocument().name;
    // The evaluated feature/guard define map (the legacy PHOENIX_USE_* names plus
    // arbitrary guard names) is the post-C1 source of truth for which code paths
    // the kernel carries — it replaced the six legacy Key booleans in
    // cacheKey(). Baked into the source, it already separates full_key via the
    // source hash; folding a hash of it into the variant GROUP is what keeps the
    // async fallback honest: a live stochastic/reservoir toggle must never be
    // served a kernel compiled without its inputs. std::map iteration is sorted,
    // so the digest is deterministic.
    {
        std::string defs;
        for ( const auto& [name, value] : cfg.flag_defines ) {
            defs += name; defs += '='; defs += value; defs += ';';
        }
        geo += "|fh" + DSL::hex64( DSL::fnv1a64( defs ) );
    }

    // Device-inline envelopes are part of the variant GROUP: a kernel with
    // `pump` inlined and one that loads the cached `pump` matrix emit different
    // code and must never serve as each other's async fallback. The signature is
    // deterministic, so equal configs group and differing ones do not.
    if ( !cfg.env_slots.empty() )
        geo += "|env" + DSL::hex64( DSL::fnv1a64( envSpecSignature( cfg.env_slots ) ) );

    // The variant group ("family_geo") is the FULL codegen identity minus the
    // baked immediates: kstr (every codegen selector — family, stage, w, elem,
    // map, axis, n, weights, hook target, fused plan) plus the geometry, block
    // size, active system and feature-define digest. Only
    // kernels that differ solely in their baked values may replace each other;
    // grouping any coarser (e.g. on the family name alone) lets genuinely
    // different kernels — the complex and real halo transfers, the reduce maps,
    // the per-stage summations — evict one another and be served as each
    // other's fallback.
    const std::string family_geo = kstr + geo;
    const std::string full_key = family_geo + "|src" + DSL::hex64( DSL::fnv1a64( meta.source ) );
    return Emitted{ std::move( meta ), full_key, family_geo };
}

// Everything an emitted kernel depends on EXCEPT its baked scalar values. The
// key's cacheKey() already carries the family/stage/weights/geometry selectors,
// so this only adds the state emitKernel reads from the live system that the
// key does not. The feature/guard define map is fingerprinted GENERICALLY (the
// system's evaluated guard map, exactly what emitKernel bakes), not as a
// hardcoded list of PHOENIX_USE_* names — a custom system's arbitrary guards
// must invalidate the memo too. Also covered: block size, precision, target,
// active system document, solver geometry, periodic-boundary flags and the
// halo-map size. Conservative by construction: any extra field only causes a
// redundant re-emit, never a stale kernel.
std::string KernelRuntime::emitContextFingerprint( const Key& /*key*/ ) const {
    const auto& system = solverSystem( solver_ );
    const auto& p = system.p;
    std::string fp = "defs";
    // Exactly the map the physics/summation/fused emitters bake.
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
    // Absorber strength is baked into halo_sync, so it must invalidate the memo.
    fp += "|ab" + std::to_string( (double)p.boundary_x.absorber ) + ',' + std::to_string( (double)p.boundary_y.absorber );
    fp += "|hm" + std::to_string( solverHaloMapSize( solver_ ) );
    // Device-inline envelopes: a live parameter edit or a cached<->device toggle
    // changes the emitted helper, so the memoized emission must be discarded.
    fp += "|env" + envSpecSignature( System::inlineEnvelopeSpecs( system, &solverForcedCachedLayers( solver_ ) ) );
    return fp;
}

std::string KernelRuntime::bakedScalarFingerprint( const DSL::DslKernel& meta ) const {
    // Without -bake the emitted source is independent of every parameter value
    // (they travel as scalar-buffer loads). The only baked defines are then the
    // run-invariant ones, so there is nothing parameter-dependent to detect.
    if ( !solverSystem( solver_ ).bake_parameters ) return {};

    // meta.bindings records the declared names and, for a baked scalar, its
    // literal (`baked_value`) and index -1. Re-resolving the current value and
    // hashing it is what detects a live edit under -bake: the values change but
    // cacheKey() does not, so the entry must be discarded and the new baked
    // variant emitted (and compiled) instead of the stale one.
    std::string fp;
    for ( const DSL::Binding& b : meta.bindings ) {
        if ( b.baked_value.empty() ) continue;
        ScalarValue v;
        try {
            v = scalarValue( b.name );
        } catch ( const std::exception& ) {
            // Not a scalar name (a baked weight/type-limit); those are key- or
            // ceiling-derived and already covered by the context/key.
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

// The sync-ish entry point: installed hit returns immediately; otherwise dump
// (debug) and hand the miss to compileKernel, which decides between an async
// compile with fallback and an inline (blocking) first-use compile.
//
// Emission is memoized: building the DSL source is ~1000x the cost of checking
// the fingerprint, and every non-recorded path (--benchmark, adaptive/SSFM,
// the isolated kernel benchmark) launches every step. On a fingerprint match
// the cached emission is used directly; a compiled variant that is still in
// flight resolves through compileKernel, which serves the async fallback.
KernelRuntime::CompiledKernel& KernelRuntime::kernel( const Key& key, const std::string& kstr ) {
    if ( auto memo = emit_memo_.find( kstr ); memo != emit_memo_.end() ) {
        const EmitMemo& m = memo->second;
        if ( m.fingerprint == emitContextFingerprint( key ) + '|' + bakedScalarFingerprint( m.emitted.meta ) ) {
            if ( auto it = kernels_.find( m.emitted.full_key ); it != kernels_.end() )
                return *it->second;
            // Emitted and unchanged, but not installed yet (async compile in
            // flight, or evicted): let the compiler resolve it exactly as the
            // miss path would. compileKernel takes the emission by value, so
            // the memo keeps its copy.
            return compileKernel( key, m.emitted );
        }
    }

    Emitted em = emitKernel( key, kstr );
    // Fingerprint BEFORE handing `em` to compileKernel, which may move its meta
    // into the async queue.
    const std::string fingerprint = emitContextFingerprint( key ) + '|' + bakedScalarFingerprint( em.meta );
    emit_memo_[kstr] = EmitMemo{ em, fingerprint };

    auto it = kernels_.find( em.full_key );
    if ( it != kernels_.end() ) return *it->second;

    // --debug kernels: dump the emitted source BEFORE it reaches the compiler,
    // so what you read is exactly what slangc is handed. Once per distinct
    // kernel (we are on the cache-miss path), never per launch.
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
        // Retire, do not destroy: a recorded graph may still hold this module's
        // CUfunctions, and install() can run inside a capture. installReadyKernels
        // frees the retired set at a safe point. The arglists that reference it
        // are dropped by purgeArgLists at the same point.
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

// Enqueue a compile for `key` on the worker pool without ever compiling inline.
// The prefetch sweep's purpose is to get every first-use variant onto the pool
// at once so the workers compile them concurrently; the real prepare pass then
// finds them installed. A key already installed/queued/failed is skipped: the
// first two would be redundant, the last is surfaced by kernel() later.
void KernelRuntime::prefetchKernel( const Key& key ) {
    const std::string key_str = key.cacheKey();
    Emitted em = emitKernel( key, key_str );
    if ( kernels_.count( em.full_key ) ) return;

    // Dump on the miss path (same as kernel()), so --debug kernels still sees a
    // prefetched kernel exactly once even though the prepare pass hits.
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

// Compile a missed variant. Paths, in order:
//   1. the async worker already finished it (or failed) — install / throw;
//   2. it is being compiled and a fallback may be used — return the last variant,
//      the solver keeps stepping on it until installReadyKernels re-records;
//   3. it is being compiled with no usable fallback — wait for it;
//   4. not in flight — enqueue async if a fallback may be used, else compile
//      inline (the accepted 0.1-2 s first-use budget; disk hits are ms).
//
// "May be used" is the --jit stall policy: under `stall` a superseded variant is
// never served, which turns paths 2 and 4 into 3 and the inline compile. `stall`
// is enforced here rather than in installReadyKernels because it must stop the
// stale kernel from being handed out in the first place; `stallfor` is a
// deadline on an already-running fallback and so lives at the step boundary.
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
            // The enqueue time is simulation time, not wall clock: that is what
            // --jit stallfor <ps> measures against.
            async_inflight_[em.full_key] = system.p.t;
            async_cv_.notify_one();
            return *fb;
        }
    }
    lk.unlock();
    return compileInline( key, std::move( em ) );
}

// First use of a variant with nothing to fall back on: compile on the solver
// thread. The disk cache makes this milliseconds; a genuine miss costs the
// accepted first-use budget.
KernelRuntime::CompiledKernel& KernelRuntime::compileInline( const Key& key, Emitted em ) {
    auto& system = solverSystem( solver_ );
    const bool want_cuda = system.jit.debug.dump_kernels && system.jit.debug.dump_cuda;
    const bool want_asm = system.jit.debug.dump_kernels && system.jit.debug.dump_asm;
    const auto started = std::chrono::steady_clock::now();
    CompileOutcome res = compileProgram( em.meta, toolchain_, want_asm );
    printNote( compileNote( key, system.bake_parameters )
               + ( res.from_cache ? " [loaded from cache]" : "" )
               + ( system.jit.verbose ? " " + std::to_string( msSince( started ) ) + " ms" : "" ) );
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

// Caller holds `lk` (async_mutex_) and the result for full_key is present (and
// not an error). Unlocks, installs and returns the installed kernel.
KernelRuntime::CompiledKernel& KernelRuntime::takeReadyResult( std::unique_lock<std::mutex>& lk,
                                                               const std::string& full_key,
                                                               const std::string& family_geo ) {
    auto ck = std::move( async_results_[full_key].kernel );
    std::string note = std::move( async_results_[full_key].note );
    async_results_.erase( full_key );
    lk.unlock();
    install( full_key, family_geo, std::move( ck ) );
    if ( !note.empty() ) printNote( note ); // the worker never prints; we are the solver thread
    return *kernels_[full_key];
}

std::unique_ptr<KernelRuntime::CompiledKernel> KernelRuntime::makeCompiledKernel(
    const std::string& full_key, DSL::DslKernel meta, std::unique_ptr<KernelProgram> program,
    const KernelCostStore::Cost& cost ) {
    auto ck = std::make_unique<CompiledKernel>( std::move( meta ), std::move( program ) );
    ck->identity = full_key;
    ck->cost = cost;

    // Scalar layout: the unbaked scalars in declaration order, per vector type.
    // `-- Shared --` groupshared arrays are compile-time storage, not scalars.
    for ( const DSL::Binding& b : ck->meta.bindings ) {
        if ( b.is_matrix || b.is_shared || !b.baked_value.empty() ) continue;
        ck->scalar_slots[b.selected].push_back( b.name );
    }
    return ck;
}

// Install every finished async compile and force a re-record. The dispatcher
// calls this at the top of solverSequence, outside any stream capture, so the
// arglist purge below cannot dangle a recorded graph.
void KernelRuntime::installReadyKernels() {
    // Free the variants retired by the previous install round. We are outside any
    // capture here and a full re-record has happened since, so no live graph can
    // still reference their modules.
    retired_.clear();

    // --jit stallfor <ps>: before doing anything else, block on any compile that
    // has been running on a stale fallback for longer than the allowance.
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
        // The worker deliberately does not print; the note is emitted here, on
        // the solver thread, so it cannot interleave with the progress bar.
        if ( !res.note.empty() ) printNote( res.note );
    }
    purgeArgLists();
    solverMarkParametersDirty( solver_ );
    printNote( "JIT kernel ready — re-recording execution plan" );
}

// True when no compile is queued and none is running. See the header for why
// this exists: it is the gate the GUI needs before it may write the two
// DebugConfig strings a compile worker reads. Deliberately a snapshot, not a
// wait — the caller wants to know whether it may touch them RIGHT NOW.
bool KernelRuntime::compileQueueIdle() const {
    std::lock_guard<std::mutex> lk( async_mutex_ );
    // async_inflight_ holds queued AND in-progress requests; the queue check is
    // redundant but free, and keeps the answer correct if that ever changes.
    return async_queue_.empty() && async_inflight_.empty();
}

// --jit stallfor <ps>: a compile queued at simulation time t0 may keep running on
// its stale fallback until t >= t0 + stall_for; after that the solver waits for
// it. Called from installReadyKernels (solver thread, outside any capture), so
// blocking here is safe. Waits for ALL overdue compiles, not just the first: they
// are all overdue and the fallbacks are all stale.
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
    // The workers erase from async_inflight_ on success AND on failure, so a
    // failed compile ends the wait instead of hanging it (the error surfaces at
    // the next kernel() call for that key).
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

// Eagerly queue the standard GPE variant (stage 1 with the solver's feature
// flags) so the first graph capture finds it compiled or compiling. This is a
// WARM-UP, not a promise: the stage abscissa `w` is not known here (it comes
// from the iterator's tableau), so for an iterator whose first stage has w != 0
// the queued variant is not the one the first launch asks for — it then costs
// one extra compile and nothing more. It can never be served in place of the
// real kernel: `w` is part of the variant group (see emitKernel).
void KernelRuntime::prewarm() {
    const auto& sys = solverSystem( solver_ );

    // SSFM (and anything with no halo) has no RK stage to warm; its
    // p.halo_size is 0, so `halo - radius` would be negative.
    if ( sys.p.halo_size == 0 ) return;

    Key key;
    key.family = Family::Physics;
    key.stage = 1;
    key.ch = int( sys.p.halo_size ) - int( sys.stencil_radius ); // currentHaloFor(halo_size, radius)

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

// Synchronously compile (or load from disk cache) the exact kernel variant for
// `key` and install it. The autotuner calls this per candidate launch shape so
// it times the precise variant: `kernel()` would go through compileKernel's
// async path and could hand back a different baked variant as a fallback.
void KernelRuntime::kernelSync( const Key& key ) {
    Emitted em = emitKernel( key, key.cacheKey() );
    if ( kernels_.count( em.full_key ) ) return;
    // dump BEFORE it reaches the compiler (same as the kernel() miss path).
    dumpKernelSource( key, em.full_key, em.meta );
    compileInline( key, std::move( em ) );
}

std::vector<std::pair<int, int>> KernelRuntime::fusedTileCandidates( const Key& key ) {
    const auto& system = solverSystem( solver_ );
    const int sub_c = int( system.p.subgrid_N_c );
    const int sub_r = int( system.p.subgrid_N_r );

    // Descending square candidates: the shared budget is linear in
    // (tile + 2*halo)^2 * components * (stages + 2), so a larger tile amortises
    // the halo read better. Probed emit-only (no compile); the result is reused
    // for every subgrid and by the autotuner's measured sweep, so the candidate
    // space cannot drift between the fit probe and the tuner.
    static const int kCandidates[] = { 64, 48, 32, 24, 16, 12, 8, 6, 4, 2, 1 };
    std::vector<std::pair<int, int>> out;
    for ( int t : kCandidates ) {
        const int tc = std::min( t, sub_c );
        const int tr = std::min( t, sub_r );
        if ( tc < 1 || tr < 1 ) continue;
        // A clamped tile (tile > subgrid) is the same as the next smaller one.
        if ( !out.empty() && out.back() == std::make_pair( tc, tr ) ) continue;
        Key candidate = key;
        candidate.fused_tile_c = tc;
        candidate.fused_tile_r = tr;
        try {
            (void)emitKernel( candidate, candidate.cacheKey() );
            out.emplace_back( tc, tr );
        } catch ( const std::exception& ) {
            // Over budget (or otherwise unemittable): skip this tile.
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

    // Occupancy heuristic: a very large tile can leave most SMs idle on a small
    // subgrid, so prefer the largest tile that still gives the device at least
    // one block per SM. 0 SMs means "unknown" -> no constraint.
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

// A JIT worker: compiles queued variants one at a time on its own thread (on
// CUDA: slangc subprocess + NVRTC + cuModuleLoadData with the primary context),
// so a recompile need not stall the solver. Results are staged in async_results_
// and installed by the solver thread (installReadyKernels). With --jit workers
// <n> several of these run concurrently; `tool` is this worker's own toolchain
// (its own scratch directory) and everything else is guarded by async_mutex_.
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
                               + ( req.verbose ? " " + std::to_string( elapsed_ms ) + " ms" : "" );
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

// --debug kernels

// Where the dumps go: an explicit --debug path, else <--path>/debug/kernels/.
// Matches the --benchmark convention (explicit path is absolute, default hangs
// off the run's data directory).
std::string KernelRuntime::debugDumpDir() const {
    auto& system = solverSystem( solver_ );
    const auto& dbg = system.jit.debug;
    return dbg.path.empty() ? system.filehandler.outputPath + "debug/kernels/" : dbg.path;
}

// A kernel is dumped when the --debug filter matches either its family
// ("gp_scalar", "sum_to_input", ...) or its generated entry name. Matching the
// family is what makes `--debug kernels sum*` behave the way it reads, since the
// entry name carries a content hash the user cannot predict.
bool KernelRuntime::debugSelects( const Key& key, const DSL::DslKernel& meta ) const {
    const auto& dbg = solverSystem( solver_ ).jit.debug;
    if ( !dbg.dump_kernels ) return false;
    if ( dbg.filter.empty() ) return true;
    return CLIO::globMatch( dbg.filter, familyName( key.family ) ) || CLIO::globMatch( dbg.filter, meta.entry_name );
}

// Writes `<dir>/<family>_<stage>_<entry>.slang` plus one line in index.txt
// mapping the file back to the full cache key, which is the only place the
// baked flags/weights are spelled out.
void KernelRuntime::dumpKernelSource( const Key& key, const std::string& key_str, const DSL::DslKernel& meta ) const {
    if ( !debugSelects( key, meta ) ) return;

    const std::string dir = debugDumpDir();
    std::error_code ec;
    std::filesystem::create_directories( dir, ec );
    if ( ec ) {
        PHOENIX::print::error( "--debug kernels: cannot create '" + dir + "': " + ec.message() );
        return;
    }

    // The stem keys on the codegen identity AND the emitted-source hash: a
    // cached and a device-inline variant of the same slot share a cache key but
    // emit different source, and both must be dumped without overwriting.
    const std::string stem = std::string( familyName( key.family ) ) + "_s" + std::to_string( key.stage )
                             + "_" + meta.entry_name + "_" + DSL::hex64( DSL::fnv1a64( meta.source ) );
    const std::string file = dir + stem + ".slang";
    { // exact source, no added header — this file is byte-identical to slangc's input
        std::ofstream out( file, std::ios::binary );
        if ( !out ) {
            PHOENIX::print::error( "--debug kernels: cannot write '" + file + "'" );
            return;
        }
        out << meta.source;
    }
    { // provenance lives beside the source so the source stays compilable as-is
        std::ofstream idx( dir + "index.txt", std::ios::app );
        if ( idx ) idx << stem << ".slang\t" << key_str << "\n";
    }

    if ( solverSystem( solver_ ).jit.debug.to_stdout )
        PHOENIX::print::plain( "\n// ===== " + stem + " =====\n" + meta.source );

    PHOENIX::print::debug( "Dumped kernel " + stem + ".slang", PHOENIX::print::Style::Secondary );
}

// `--debug kernels cuda`: the backend's low-level intermediate, i.e. what the
// device compiler actually sees. On CUDA that is slangc's CUDA C++ translation,
// which NVRTC compiles; the CLI keyword stays `cuda`. Written verbatim, so the
// extension follows the CUDA case.
void KernelRuntime::dumpKernelCuda( const Key& key, const DSL::DslKernel& meta, const std::string& aux_source ) const {
    if ( aux_source.empty() || !debugSelects( key, meta ) ) return;
    const std::string dir = debugDumpDir();
    // Same stem as dumpKernelSource (identity + source hash) so the .cu sits
    // beside the .slang it was translated from.
    const std::string stem = std::string( familyName( key.family ) ) + "_s" + std::to_string( key.stage )
                             + "_" + meta.entry_name + "_" + DSL::hex64( DSL::fnv1a64( meta.source ) );
    std::ofstream out( dir + stem + ".cu", std::ios::binary );
    if ( out ) out << aux_source;
}

// `--jit debug asm`: the backend assembly. On CUDA that is NVRTC's PTX plus the
// SASS disassembled from the same compile's cubin; on Vulkan, the disassembled
// SPIR-V module. The backend renders the text (it owns the disassembler); this
// only writes it, one file per artifact. Like the .cu dump it is skipped on a
// disk-cache hit, where no compile happened.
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
    // A ParamValue as a kernel scalar: complex -> (re, im), bool -> 0/1.
    auto fromParam = [&]( const ParamValue& value, ScalarValue& out ) -> bool {
        if ( const auto* r = std::get_if<Type::real>( &value ) ) { out.re = (double)*r; return true; }
        if ( const auto* c = std::get_if<Type::complex>( &value ) ) { out.re = c->real(); out.im = c->imag(); return true; }
        if ( const auto* i = std::get_if<int>( &value ) ) { out.re = (double)*i; return true; }
        if ( const auto* b = std::get_if<bool>( &value ) ) { out.re = *b ? 1.0 : 0.0; return true; }
        return false;
    };

    // The system-agnostic built-ins (grid geometry, time, constants) come from
    // the one built-in table the scalar catalog is derived from. `w` has no
    // getter: it is baked per stage and never resolved here.
    if ( const System::BuiltinScalar* b = System::findBuiltinScalar( name ); b && b->get ) {
        fromParam( b->get( sys ), v );
        return v;
    }

    if ( name == "n_pumps" ) return re( double( solverPumpCount( solver_ ) ) );
    if ( name == "n_pulses" ) return re( double( solverPulseCount( solver_ ) ) );
    if ( name == "n_potentials" ) return re( double( solverPotentialCount( solver_ ) ) );
    // The parser synthesizes `n_<slot>` per declared `& envelope` matrix. Resolve
    // it from the envelope registry's group size — not from the amp buffer count,
    // which is 0 until the first updateKernelTime().
    if ( name.size() > 2 && name[0] == 'n' && name[1] == '_' ) {
        const std::string slot = name.substr( 2 );
        if ( const Envelope* e = sys.envelopeSlot( slot ) )
            return re( double( e->groupSize() ) );
    }

    // Extrema-reduction sentinels: baked by kernel() into reduce_extrema_finish.dsl;
    // also provided here so the -bake path and the explicit bake agree. Match
    // the ceiling so an fp32 kernel bakes FLT_MAX, not a DBL_MAX that the
    // emitted `float(...)` cast would overflow to inf. A real value can never
    // exceed max()/fall below lowest(), so the sentinel never pollutes the true
    // min/max.
    if ( name == "lo_init" )
        return re( ceiling() == DSL::PrecisionCeiling::FP64 ? std::numeric_limits<double>::max()
                                                            : std::numeric_limits<float>::max() );
    if ( name == "hi_init" )
        return re( ceiling() == DSL::PrecisionCeiling::FP64 ? std::numeric_limits<double>::lowest()
                                                            : std::numeric_limits<float>::lowest() );

    // Every system-declared parameter (base or derived, real or complex)
    // resolves from the generic system-value store, so a system's own scalars
    // reach the emitted kernel without a core-code change.
    if ( sys.hasSystemValue( name ) && fromParam( sys.systemValue( name ), v ) ) return v;

    throw std::runtime_error( "KernelRuntime: unknown scalar parameter '" + name + "'" );
}

// Parameter baking (`-bake`): when enabled, every declared scalar of the
// kernel's source is baked into the emitted source as an immediate — except
// the runtime time params t/dt/t_max and the stage abscissa `w` (already baked
// per stage). Complex scalars bake as `complex<T>(re, im)`. The baked values are
// part of the compiled artifact, so a change recompiles (the emitted source
// hash is part of the kernel identity).
void KernelRuntime::bakeScalars( const DSL::DslSource& src, DSL::EmitConfig& cfg ) const {
    if ( !solverSystem( solver_ ).bake_parameters ) return;
    for ( const DSL::DeclaredScalar& s : src.scalars ) {
        if ( s.name == "t" || s.name == "dt" || s.name == "t_max" ) continue;
        if ( s.name == "w" ) continue;
        const ScalarValue v = scalarValue( s.name );
        const DSL::VectorType sel = DSL::resolveType( s.types, cfg.ceiling, s.name );
        // Slang lexes an unsuffixed decimal as `float`, so a bare `double(0.15)`
        // rounds to fp32 before the cast. The `lf` suffix makes the literal
        // double-precision; fp32 (and fp16) keep the shorter form.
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

        // Pack the current values; skip the device copy when nothing changed
        // (the physics constants are constant, only dt moves per step).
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
    // Re-sync every kernel the recorded plan launches. Their scalar buffers hold
    // the values captured at record time; the plan replays without calling
    // launch(), so without this a per-step change (a dt clamp) would never reach
    // the GPU. syncKernelScalars()' last_scalar_bytes cache skips the copy when
    // nothing changed, so in steady state this is a handful of byte compares.
    for ( const std::string& full_key : plan_kernel_keys_ ) {
        auto it = kernels_.find( full_key );
        if ( it != kernels_.end() )
            syncKernelScalars( *it->second, nullptr );
    }
}

// Cached per (kernel identity, bindings, subgrid). The identity is the kernel's
// full compiled-kernel key (cacheKey + geometry + emitted-source hash), NOT the
// caller's key.cacheKey(): distinct baked variants share a key_str but must
// never share an arglist (an arglist built from the old variant's scalar
// buffers would be passed to the new kernel). The buffers the kernel runs on
// are part of the key too, so the binding hash is folded in — see bindingHash.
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
        // deviceAddress(), not devicePtr(): kernel bindings name allocations by
        // address, and a backend without a flat address space returns null from
        // devicePtr() — which would make every scalar vector look unresolvable.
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

// Bytes one launch of `ck` must move, from the buffers that were ACTUALLY bound.
//
// Reading the arglist rather than the kernel's declared bindings is the point:
// the arglist is what the compiled variant really takes, so a binding the baked
// feature flags compiled out (in_wf_minus outside twin mode, say) is absent by
// construction instead of being guessed at from the flags a second time.
//
// This is COMPULSORY traffic — one pass over each bound array. A stencil that
// reads five neighbours still moves the array once from DRAM if the cache does
// its job, so this is the floor on traffic and therefore the ceiling on speed.
void KernelRuntime::recordLaunchCost( const std::string& name, const Key& key, CompiledKernel& ck,
                                      const DSL::KernelArgList& al, const LaunchShape& shape ) const {
    KernelCostStore::Cost cost = ck.cost; // static op counts from the compile

    // Threads dispatched. Padded up to a whole block, so it slightly overstates
    // the logical element count — by less than one block, which does not move
    // an arithmetic-intensity figure.
    cost.elements = std::uint64_t( shape.gx ) * shape.bx * shape.gy * shape.by * shape.gz * shape.bz;

    // A summation binds the WHOLE K array (`weights.size()` stages) so the same
    // kernel can serve any order, but the emitter skips zero-weight terms at
    // codegen — an RK4 intermediate sum reads exactly ONE stage while its binding
    // spans `weights.size()`. Charging the full binding made the report claim
    // more traffic than the kernel can possibly move (Sum for K2 and K3 showed
    // 8.25/10.31 MB for a 6.19 MB copy, i.e. "721/900 GB/s" on a 518 GB/s
    // device), so scale the K binding by the stages the body really reads.
    std::size_t used_stages = 0;
    for ( double w : key.weights )
        if ( w != 0.0 ) ++used_stages;

    for ( const auto& nb : al.named() ) {
        // A raw device address (the Ptr<Ptr<T>> subgrid array): 8 bytes of
        // pointer, not an array the kernel streams. Counting its `count` as
        // elements would attribute the whole grid to it.
        if ( nb.is_pointer ) continue;

        // Find the declared binding to learn the element type and the
        // direction. The `arguments.*` scalar vectors have no Binding; they are
        // a handful of bytes per launch and are read once into registers, so
        // they are deliberately left out of the traffic figure.
        const DSL::Binding* decl = nullptr;
        for ( const DSL::Binding& b : ck.meta.bindings )
            if ( b.name == nb.name ) {
                decl = &b;
                break;
            }
        if ( !decl ) continue;

        // Declared and bound, but the baked feature flags compiled its only uses
        // out of the body -- the *_minus matrices in a scalar run. The kernel
        // signature still carries them, so this is the ONLY way to tell; without
        // it a scalar gp_scalar was charged for four output arrays instead of two.
        if ( !decl->used ) continue;

        // The buffer's real element size when the binding site supplied it
        // (DeviceMatrix::binding does), else the type the kernel resolved to.
        const std::size_t elem = nb.buffer.actual_elem_bytes ? nb.buffer.actual_elem_bytes
                                                             : DSL::vectorTypeSize( decl->selected );
        std::uint64_t count = std::uint64_t( nb.buffer.count );
        // The K array is bound for the whole `weights.size()` order; only the
        // non-zero terms are in the emitted body (see the note above).
        if ( nb.name == "k" && !key.weights.empty() && used_stages < key.weights.size() )
            count = count / key.weights.size() * used_stages;
        const std::uint64_t bytes = count * elem;

        // An RWStructuredBuffer is the write side. Kernels that read AND write
        // the same buffer through one binding are counted as writes only, which
        // understates them — flagged rather than silently rounded, because the
        // in-place families (AddToInput) are exactly that shape.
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
    // Prefetch sweep: emit + enqueue a missing variant, never compile inline and
    // never touch scalars/arglists (see beginPrefetch).
    if ( prefetch_ ) {
        prefetchKernel( key );
        return;
    }

    // One cacheKey() build per launch, shared by the kernel and arglist lookups.
    const std::string key_str = key.cacheKey();
    CompiledKernel& ck = kernel( key, key_str );

    // Recording this launch into a plan: remember the kernel so the replay path
    // can re-sync its scalars (a replayed plan skips launch() entirely).
    if ( stream != nullptr )
        plan_kernel_keys_.insert( ck.identity );

    // Fill the scalar buffers only outside a stream capture (a synchronous H2D
    // copy is illegal there); in prepare mode this is the allocation+fill pass.
    if ( preparing_ || !capturing_ )
        syncKernelScalars( ck, overrides );

    DSL::KernelArgList& al = arglist( ck, matrices, subgrid );
    if ( preparing_ ) return;

    // Record the descriptor, then fall through and launch normally: capture is
    // observational (see beginLaunchCapture). Placed after the prepare
    // early-return so a prepare pass does not double-capture, and before the
    // launch so the list stays in issue order.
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

    // Publish the kernel's cost model ONCE per compiled variant: the answer
    // cannot change while the variant lives, and a re-compile makes a new one.
    //
    // Deliberately NOT gated on Bench::active(): the cost is a property of the
    // kernel, not of whether the runtime benchmark happens to be sampling. The
    // isolated kernel benchmark reads it straight from KernelCostStore while
    // leaving benchmark.enabled off.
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

} // namespace PHOENIX


