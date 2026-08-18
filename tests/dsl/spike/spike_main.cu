// spike_main.cu — B234 subplan 12: NVRTC pipeline spike harness.
//
// Runs the I1 pipeline end-to-end on one scalar `gp_scalar` variant:
//   Slang body (gp_scalar.slang) -> slangc -> CUDA C++ (build time)
//   -> NVRTC (-arch, -O3) -> PTX -> cuModuleLoadData -> cuModuleGetFunction
//   -> cuLaunchKernel with void** args.
// Verifies (1) cuLaunchKernel kernels capture into a CUDA graph and
// (2) measures baked vs vector-loads vs AOT-struct-args vs production-AOT
// steady-state kernel time — the numbers behind D-27/D-28. Informal per
// D-51: correctness is a printed agreement table (no gate).
//
// Variants (all on identical single-subgrid geometry, halo=1, K1 -> ch=0):
//   baked        NVRTC -O3, geometry + physics folded into immediates (D-46)
//   vector_loads NVRTC -O3, physics read from a device params buffer (D-28)
//   aot_style    NVRTC -O3, physics as by-value kernel params (D-27 same-O)
//   aot_prod     embedded production gp_scalar, struct args, -O0 (reality)
//
// aot_prod is only meaningful in builds where nvcc generates correct device
// field reads into the by-value KernelArguments param. In this Debug/MSVC -O0
// configuration it is miscompiled (the param bytes arrive correctly — verified
// — but typed field accesses can read wrong offsets), so the harness detects
// the disagreement and reports aot_prod as unavailable. See the plan notes.
//
// Usage: PHOENIX_dsl_nvrtc_spike [sizes] [reps] [warmup]
//   sizes  comma-separated interior grid sizes (default 256,1024)
//   reps   timed repetitions per variant (default 300)
//   warmup discarded launches per variant (default 20)

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "dsl/nvrtc/nvrtc.hpp"
#include "spike_aot_reference.hpp"
#include "spike_params.h" // generated: kSpikeParams[7] (physics constants, shared with the baked slangc defines)

namespace NVRTC = PHOENIX::DSL::NVRTC;

// ---------------------------------------------------------------------------
// Slang emitted StructuredBuffer<T> ABI mirror (16 bytes: data ptr + count).
// ---------------------------------------------------------------------------
struct SlangBuffer {
    const void* data = nullptr;
    size_t count = 0;
};

// Plain POD so device buffers can be read as raw bytes; layout-identical to
// thrust::complex<float> / Slang's complex<float> ({r, i}).
struct C2 {
    float re;
    float im;
};

static constexpr int kHalo = 1;
static constexpr int kBlock = 256;
// kSpikeParamCount comes from spike_params.h (generated from the same CMake
// list as the baked slangc defines — single source of truth for the 7 physics
// constants).

// ---------------------------------------------------------------------------
// Variant plumbing
// ---------------------------------------------------------------------------

enum VariantId : int { V_AOT_PROD, V_AOT_STYLE, V_VECTOR, V_BAKED };

struct Variant {
    VariantId id;
    const char* name;
    const NVRTC::CudaModule* module = nullptr; // null for V_AOT_PROD
    CUfunction fn = nullptr;                   // null for V_AOT_PROD
};

struct KernelArgs {
    SlangBuffer in, out, params;
    int geom[5] = {};   // N_c, N_r, halo, ch, row_offset
    float phys[kSpikeParamCount] = {};
    std::array<void*, 15> ptrs{};

    void** get() {
        ptrs[0] = &in;
        ptrs[1] = &out;
        ptrs[2] = &params;
        for ( int i = 0; i < 5; ++i ) ptrs[3 + i] = &geom[i];
        for ( int i = 0; i < kSpikeParamCount; ++i ) ptrs[8 + i] = &phys[i];
        return ptrs.data();
    }
};

// ---------------------------------------------------------------------------
// Per-size device state
// ---------------------------------------------------------------------------

struct SizeBuffers {
    int n = 0;
    size_t padded = 0; // (N+2*halo)^2 complex elements
    C2* in = nullptr;
    C2* out_aot = nullptr;
    C2* out_vec = nullptr;
    C2* out_aotstyle = nullptr;
    C2* out_baked = nullptr;
    C2* out_graph = nullptr;
    float* params = nullptr;
    int grid = 0;
};

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

static void check( cudaError_t r, const char* what ) {
    if ( r != cudaSuccess ) {
        std::fprintf( stderr, "%s: %s\n", what, cudaGetErrorString( r ) );
        std::exit( 1 );
    }
}

static std::string readFile( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    if ( !f ) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string readGenerated( const std::string& name ) {
    std::string path = std::string( SPIKE_GEN_CU_DIR ) + "/" + name;
    std::string src = readFile( path );
    if ( src.empty() ) {
        std::fprintf( stderr, "error: could not read generated source: %s\n", path.c_str() );
        std::exit( 1 );
    }
    return src;
}

// Deterministic pseudo-random complex input on [-1, 1] for re and im.
static void genInput( C2* data, size_t count ) {
    std::srand( 1234 );
    for ( size_t k = 0; k < count; ++k ) {
        data[k].re = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
        data[k].im = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
    }
}

// Interior cells written by the kernels (halo=1, ch=0): i = row*(r+1)+1+c.
// Padded index for interior cell (r, c).
static size_t interiorIndex( int n, int r, int c ) {
    return size_t( n + 2 ) * ( r + 1 ) + 1 + c;
}

// Max relative difference over the interior between two output buffers.
static double maxRelDiff( const C2* a, const C2* b, int n ) {
    double m = 0.0;
    for ( int r = 0; r < n; ++r ) {
        for ( int c = 0; c < n; ++c ) {
            size_t i = interiorIndex( n, r, c );
            double dr = std::fabs( double( a[i].re ) - double( b[i].re ) );
            double di = std::fabs( double( a[i].im ) - double( b[i].im ) );
            double den = std::max( { std::fabs( double( a[i].re ) ), std::fabs( double( a[i].im ) ), 1e-30 } );
            m = std::max( { m, dr / den, di / den } );
        }
    }
    return m;
}

// ---------------------------------------------------------------------------
// Launching
// ---------------------------------------------------------------------------

static void fillArgs( KernelArgs& a, const SizeBuffers& b, bool graph_dummy ) {
    (void)graph_dummy;
    a.in     = { b.in, b.padded };
    a.out    = { b.out_vec, b.padded }; // scratch target updated by caller
    a.params = { b.params, size_t( kSpikeParamCount ) };
    a.geom[0] = b.n;
    a.geom[1] = b.n;
    a.geom[2] = kHalo;
    a.geom[3] = 0; // ch
    a.geom[4] = b.n + 2 * kHalo;
    std::memcpy( a.phys, kSpikeParams, sizeof( float ) * kSpikeParamCount );
}

// Direct launch of a JIT variant into the given output buffer.
static void launchJit( const Variant& v, const SizeBuffers& b, C2* out, void* stream ) {
    KernelArgs a;
    fillArgs( a, b, false );
    a.out = { out, b.padded };
    v.module->launch( v.fn, dim3( b.grid ), dim3( kBlock ), a.get(), static_cast<CUstream>( stream ) );
}

static void launchAot( const PHOENIX::DSL::Spike::AotConfig& cfg, const SizeBuffers& b, C2* out, void* stream ) {
    PHOENIX::DSL::Spike::launchAotReference( cfg, b.in, out, stream );
}

// ---------------------------------------------------------------------------
// CUDA graph capture of a cuLaunchKernel launch (the plan's pass/fail check).
// ---------------------------------------------------------------------------

static bool graphCaptureOk( const Variant& v, const SizeBuffers& b, cudaStream_t stream ) {
    // 1. direct launch reference
    C2* ref = b.out_graph;
    launchJit( v, b, ref, stream );
    check( cudaStreamSynchronize( stream ), "sync (direct)" );
    std::vector<C2> refHost( b.padded );
    check( cudaMemcpy( refHost.data(), ref, b.padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "memcpy ref" );

    // 2. capture the single kernel launch
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check( cudaStreamBeginCapture( stream, cudaStreamCaptureModeGlobal ), "begin capture" );
    launchJit( v, b, b.out_graph, stream );
    check( cudaStreamEndCapture( stream, &graph ), "end capture" );
    check( cudaGraphInstantiate( &exec, graph, nullptr, nullptr, 0 ), "graph instantiate" );

    // 3. wipe the target, replay, compare
    C2* wiped = b.out_graph;
    check( cudaMemset( wiped, 0, b.padded * sizeof( C2 ) ), "memset" );
    check( cudaGraphLaunch( exec, stream ), "graph launch" );
    check( cudaStreamSynchronize( stream ), "sync (graph)" );

    std::vector<C2> graphHost( b.padded );
    check( cudaMemcpy( graphHost.data(), wiped, b.padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "memcpy graph" );

    bool ok = true;
    for ( size_t k = 0; k < b.padded; ++k )
        if ( refHost[k].re != graphHost[k].re || refHost[k].im != graphHost[k].im ) { ok = false; break; }

    cudaGraphExecDestroy( exec );
    cudaGraphDestroy( graph );
    return ok;
}

// ---------------------------------------------------------------------------
// Steady-state timing (median us over reps after warmup).
// ---------------------------------------------------------------------------

static double medianUs( const std::function<void()>& step, int warmup, int reps, cudaStream_t stream ) {
    for ( int i = 0; i < warmup; ++i ) step();
    check( cudaStreamSynchronize( stream ), "sync warmup" );

    cudaEvent_t s, e;
    check( cudaEventCreate( &s ), "event create s" );
    check( cudaEventCreate( &e ), "event create e" );

    std::vector<float> us;
    us.reserve( reps );
    for ( int i = 0; i < reps; ++i ) {
        check( cudaEventRecord( s, stream ), "event record s" );
        step();
        check( cudaEventRecord( e, stream ), "event record e" );
        check( cudaEventSynchronize( e ), "event sync" );
        float ms = 0.0f;
        check( cudaEventElapsedTime( &ms, s, e ), "event elapsed" );
        us.push_back( ms * 1000.0f );
    }
    cudaEventDestroy( s );
    cudaEventDestroy( e );
    std::sort( us.begin(), us.end() );
    return double( us[us.size() / 2] );
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

static int runSpike( int argc, char** argv );

int main( int argc, char** argv ) {
    setvbuf( stdout, nullptr, _IONBF, 0 ); // keep output visible on abort
    try {
        return runSpike( argc, argv );
    } catch ( const std::exception& e ) {
        std::fprintf( stderr, "spike failed: %s\n", e.what() );
        return 1;
    }
}

static int runSpike( int argc, char** argv ) {
    std::vector<int> sizes = { 256, 1024 };
    int reps = 300;
    int warmup = 20;
    if ( argc > 1 ) {
        sizes.clear();
        std::stringstream ss( argv[1] );
        std::string tok;
        while ( std::getline( ss, tok, ',' ) ) sizes.push_back( std::atoi( tok.c_str() ) );
    }
    if ( argc > 2 ) reps = std::atoi( argv[2] );
    if ( argc > 3 ) warmup = std::atoi( argv[3] );

    // --- device setup: primary context current (driver + runtime API mix) ---
    int dev = 0;
    check( cudaSetDevice( dev ), "cudaSetDevice" );
    cudaDeviceProp prop;
    check( cudaGetDeviceProperties( &prop, dev ), "cudaGetDeviceProperties" );
    CUcontext ctx = nullptr;
    if ( cuDevicePrimaryCtxRetain( &ctx, CUdevice( dev ) ) != CUDA_SUCCESS )
        std::fprintf( stderr, "warning: cuDevicePrimaryCtxRetain failed\n" );

    char arch[32];
    std::snprintf( arch, sizeof( arch ), "-arch=sm_%d%d", prop.major, prop.minor );
    // NVRTC has no -O flag: device code is optimized at the -O3-equivalent
    // level by default (matching nvcc's default; the plan's "NVRTC -O3").
    const std::vector<std::string> options = { arch, "-std=c++17" };

    std::printf( "PHOENIX DSL NVRTC pipeline spike (B234 subplan 12)\n" );
    std::printf( "device: %s (CC %d.%d)  sizes: ", prop.name, prop.major, prop.minor );
    for ( size_t k = 0; k < sizes.size(); ++k ) std::printf( "%s%d", k ? "," : "", sizes[k] );
    std::printf( "  reps=%d warmup=%d\n\n", reps, warmup );

    // --- NVRTC compile the three JIT variants (baked is per size) ---
    auto compileModule = [&]( const std::string& src, const std::string& name, double& compile_ms )
                             -> NVRTC::CudaModule {
        auto t0 = std::chrono::steady_clock::now();
        NVRTC::NvrtcProgram prog( src, name, options );
        auto t1 = std::chrono::steady_clock::now();
        compile_ms = std::chrono::duration<double, std::milli>( t1 - t0 ).count();
        return NVRTC::CudaModule( prog.ptx() );
    };

    double vecMs = 0.0, aotMs = 0.0;
    auto vecModule = compileModule( readGenerated( "spike_gp_scalar_vector_generated.cu" ), "spike_vector_loads", vecMs );
    auto aotModule = compileModule( readGenerated( "spike_gp_scalar_aot_generated.cu" ), "spike_aot_style", aotMs );

    struct Baked {
        int n;
        NVRTC::CudaModule module;
        double compileMs;
    };
    std::vector<Baked> baked;
    for ( int n : sizes ) {
        double ms = 0.0;
        auto mod = compileModule( readGenerated( "spike_gp_scalar_baked_" + std::to_string( n ) + "_generated.cu" ),
                                  "spike_baked_" + std::to_string( n ), ms );
        baked.push_back( { n, std::move( mod ), ms } );
    }

    auto vecFn = vecModule.kernel( "spike_gp_scalar" );
    auto aotFn = aotModule.kernel( "spike_gp_scalar" );

    std::printf( "NVRTC compile time (informational): vector_loads %.1f ms, aot_style %.1f ms",
                 vecMs, aotMs );
    for ( const auto& b : baked ) std::printf( ", baked-%d %.1f ms", b.n, b.compileMs );
    std::printf( "\n" );

    // --- per-size run ---
    cudaStream_t stream;
    check( cudaStreamCreate( &stream ), "stream create" );

    PHOENIX::DSL::Spike::AotConfig cfg;
    cfg.N_c = cfg.N_r = sizes[0];
    cfg.halo = kHalo;
    std::memcpy( &cfg.m_eff_scaled, kSpikeParams, sizeof( float ) * kSpikeParamCount );

    for ( int n : sizes ) {
        cfg.N_c = cfg.N_r = n;

        SizeBuffers b;
        b.n = n;
        b.padded = size_t( n + 2 * kHalo ) * ( n + 2 * kHalo );
        b.grid = ( n * n + kBlock - 1 ) / kBlock;

        auto allocBuf = [&]( C2*& p, const char* name ) {
            check( cudaMalloc( reinterpret_cast<void**>( &p ), b.padded * sizeof( C2 ) ), name );
        };
        allocBuf( b.in, "cudaMalloc in" );
        allocBuf( b.out_aot, "cudaMalloc out_aot" );
        allocBuf( b.out_vec, "cudaMalloc out_vec" );
        allocBuf( b.out_aotstyle, "cudaMalloc out_aotstyle" );
        allocBuf( b.out_baked, "cudaMalloc out_baked" );
        allocBuf( b.out_graph, "cudaMalloc out_graph" );
        check( cudaMalloc( reinterpret_cast<void**>( &b.params ), sizeof( float ) * kSpikeParamCount ), "cudaMalloc params" );

        std::vector<C2> hostIn( b.padded );
        genInput( hostIn.data(), b.padded );
        check( cudaMemcpy( b.in, hostIn.data(), b.padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "memcpy in" );
        check( cudaMemcpy( b.params, kSpikeParams, sizeof( float ) * kSpikeParamCount, cudaMemcpyHostToDevice ), "memcpy params" );

        // Variants available for this size.
        std::vector<Variant> variants;
        variants.push_back( { V_AOT_PROD, "aot_prod", nullptr, nullptr } );
        variants.push_back( { V_AOT_STYLE, "aot_style(-O3)", &aotModule, aotFn } );
        variants.push_back( { V_VECTOR, "vector_loads(-O3)", &vecModule, vecFn } );
        for ( const auto& bk : baked )
            if ( bk.n == n )
                variants.push_back( { V_BAKED, "baked(-O3)", &bk.module, bk.module.kernel( "spike_gp_scalar" ) } );

        auto outFor = [&]( const Variant& v ) -> C2* {
            switch ( v.id ) {
                case V_AOT_PROD: return b.out_aot;
                case V_AOT_STYLE: return b.out_aotstyle;
                case V_VECTOR: return b.out_vec;
                case V_BAKED: return b.out_baked;
            }
            return b.out_vec;
        };
        auto runVariant = [&]( const Variant& v, C2* out ) {
            if ( v.id == V_AOT_PROD ) launchAot( cfg, b, out, stream );
            else launchJit( v, b, out, stream );
        };

        // --- correctness: all variants on the same input, pairwise max rel diff ---
        // The embedded aot_prod runs LAST and, in builds where its param reads
        // are miscompiled, can scribble into neighbouring device buffers — so
        // the JIT outputs are pulled to the host BEFORE it runs.
        for ( const auto& v : variants )
            if ( v.id != V_AOT_PROD ) runVariant( v, outFor( v ) );
        check( cudaStreamSynchronize( stream ), "sync correctness (jit)" );

        auto pull = [&]( C2* out ) {
            std::vector<C2> h( b.padded );
            check( cudaMemcpy( h.data(), out, b.padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "memcpy out" );
            return h;
        };
        auto outVec = pull( b.out_vec );
        auto outBaked = pull( b.out_baked );
        auto outAotStyle = pull( b.out_aotstyle );

        for ( const auto& v : variants )
            if ( v.id == V_AOT_PROD ) runVariant( v, outFor( v ) );
        check( cudaStreamSynchronize( stream ), "sync correctness (aot)" );
        auto outAot = pull( b.out_aot );

        // The embedded production kernel (by-value KernelArguments) is broken by
        // the nvcc -O0 Debug field-read miscompile; detect and exclude it.
        const bool aotUsable = maxRelDiff( outAot.data(), outVec.data(), n ) < 1e-3;

        std::printf( "\n=== size %d x %d (interior), padded %d x %d ===\n", n, n, n + 2, n + 2 );
        std::printf( "correctness (max rel diff over interior, informal D-51):\n" );
        if ( !aotUsable )
            std::printf( "  aot_prod   UNUSABLE in this build (nvcc -O0/MSVC Debug miscompiles\n"
                         "              by-value KernelArguments field reads; param bytes arrive\n"
                         "              correctly - verified. Release builds expected OK. Use the\n"
                         "              production --harness tooling for the AOT reference.)\n" );
        else {
            std::printf( "  aot_prod   vs vector_loads : %.3e\n", maxRelDiff( outAot.data(), outVec.data(), n ) );
            std::printf( "  aot_prod   vs aot_style    : %.3e\n", maxRelDiff( outAot.data(), outAotStyle.data(), n ) );
            std::printf( "  aot_prod   vs baked        : %.3e\n", maxRelDiff( outAot.data(), outBaked.data(), n ) );
        }
        std::printf( "  vector_loads vs baked      : %.3e\n", maxRelDiff( outVec.data(), outBaked.data(), n ) );
        std::printf( "  vector_loads vs aot_style  : %.3e\n", maxRelDiff( outVec.data(), outAotStyle.data(), n ) );

        // --- graph capture check on the vector_loads JIT kernel ---
        const Variant* vecVariant = nullptr;
        for ( const auto& v : variants ) if ( v.id == V_VECTOR ) vecVariant = &v;
        bool captureOk = graphCaptureOk( *vecVariant, b, stream );
        std::printf( "graph capture (cuLaunchKernel JIT kernel): %s\n", captureOk ? "OK - replay matches direct" : "FAILED" );

        // --- steady-state perf: variant x {direct, graph} ---
        std::printf( "\n%-18s %10s %10s\n", "variant", "direct us", "graph us" );
        std::printf( "----------------------------------------------------\n" );
        double directUs[4] = {}; // by VariantId
        for ( const auto& v : variants ) {
            if ( v.id == V_AOT_PROD && !aotUsable ) {
                std::printf( "%-18s %10s %10s\n", v.name, "(n/a)", "-" );
                continue;
            }
            auto direct = [&]() { runVariant( v, outFor( v ) ); };
            double d = medianUs( direct, warmup, reps, stream );
            directUs[v.id] = d;

            double g = -1.0;
            if ( v.id != V_AOT_PROD ) {
                // capture once, then replay per rep
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                check( cudaStreamBeginCapture( stream, cudaStreamCaptureModeGlobal ), "begin capture (perf)" );
                runVariant( v, outFor( v ) );
                check( cudaStreamEndCapture( stream, &graph ), "end capture (perf)" );
                check( cudaGraphInstantiate( &exec, graph, nullptr, nullptr, 0 ), "instantiate (perf)" );
                auto replay = [&]() { check( cudaGraphLaunch( exec, stream ), "graph launch (perf)" ); };
                g = medianUs( replay, warmup, reps, stream );
                cudaGraphExecDestroy( exec );
                cudaGraphDestroy( graph );
            }
            if ( g < 0.0 ) std::printf( "%-18s %10.3f %10s\n", v.name, d, "-" );
            else std::printf( "%-18s %10.3f %10.3f\n", v.name, d, g );
        }

        std::printf( "\n  baked/vector_loads ratio       : %.3f  (D-28: does baking beat vector-loads?)\n",
                     directUs[V_BAKED] / directUs[V_VECTOR] );
        std::printf( "  vector_loads/aot_style ratio   : %.3f  (D-27: void**/vector-loads vs struct args, same -O3)\n",
                     directUs[V_VECTOR] / directUs[V_AOT_STYLE] );
        if ( aotUsable )
            std::printf( "  vector_loads/aot_prod ratio    : %.3f  (reality: -O3 JIT vs -O0 AOT, MSVC nvcc constraint)\n",
                         directUs[V_VECTOR] / directUs[V_AOT_PROD] );
        else
            std::printf( "  aot_prod reference unavailable here (Debug -O0 codegen bug; see above).\n" );

        check( cudaFree( b.in ), "free in" );
        check( cudaFree( b.out_aot ), "free out_aot" );
        check( cudaFree( b.out_vec ), "free out_vec" );
        check( cudaFree( b.out_aotstyle ), "free out_aotstyle" );
        check( cudaFree( b.out_baked ), "free out_baked" );
        check( cudaFree( b.out_graph ), "free out_graph" );
        check( cudaFree( b.params ), "free params" );
    }

    check( cudaStreamDestroy( stream ), "stream destroy" );
    std::printf( "\nDone. Correctness = printed agreement only (no gate, D-51).\n" );
    return 0;
}
