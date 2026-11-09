// parser_test_main.cpp — DSL parser + skeleton round-trip test (incl. the
// DeviceArguments param model + KernelArgList).
//
// Exercises the hand-written DSL parser end to end:
//   1. Unit checks (hard PASS/FAIL, exit code): metadata parse, precision
//      resolution (incl. demotion-floor refusal), textually safe substitution,
//      bake-literal validation, binding indices, emitted-source structure,
//      DeviceArguments param model (create/update/read, name -> index,
//      fp32+fp64 coexistence, sync-to-buffer).
//   2. Device round-trips (agreement printed, no physics gate):
//        gp_scalar   DSL -> parser -> emitted Slang -> slangc -> CUDA C++ ->
//                    NVRTC -> cuLaunchKernel, compared bit-exact vs the spike
//                    body reference (baked + unbaked scalars)
//        summation   RK4 tableau -> summation emitter -> same pipeline,
//                    compared vs a host reference (fp32 + fp64 + complex_dt)
//        datatype    int64 + float16 scalar params through the Arguments ABI
//                    (compile + launch check)
//        arguments   DeviceArguments-backed params (fp32 + fp64 + int32) read
//                    by a DSL kernel via index accesses; live setParameter +
//                    sync visible without a re-record (vector-loads)
//
// Compile definitions: PHOENIX_SLANGC, PHOENIX_PRELUDE_DIR, PHOENIX_FIXTURES_DIR,
// PHOENIX_TEST_DIR, PHOENIX_SPIKE_REF_CU (see cmake/target_dsl_parser_test.cmake).

// The device round-trips need the CUDA runtime + driver (NVRTC, cuLaunchKernel).
// They are gated on PHOENIX_BACKEND_CUDA so the host-only unit checks still
// build and run in a Vulkan-only build.
#ifdef PHOENIX_BACKEND_CUDA
    #include <cuda.h>
    #include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dsl/emitter.hpp"
#include "dsl/fused_emitter.hpp"
#include "dsl/jit_cache.hpp"
#include "dsl/kernel_args.hpp"
#include "dsl/parser.hpp"
#include "dsl/slang_frontend.hpp"
#include "dsl/stencil_emitter.hpp"
#include "dsl/substitution.hpp"
#include "dsl/summation_emitter.hpp"
#include "backend/device_arguments.hpp"
#include "backend/reduce_types.hpp"
#include "solver/iterator/step_plan.hpp"
#include "solver/subgrid_geometry.hpp"
#include "system/definition/system_document.hpp"
#include "system/definition/kernel_binding.hpp"
#include "systems_gen.hpp"

#ifdef PHOENIX_BACKEND_CUDA
    #include "backend/cuda/jit_compiler.hpp"
    #include "backend/cuda/nvrtc/nvrtc.hpp"
#endif

namespace fs = std::filesystem;

#ifdef PHOENIX_BACKEND_CUDA
    namespace NVRTC = PHOENIX::DSL::NVRTC;
#endif

// Minimal check harness (hard unit checks -> exit code)

static int g_failures = 0;
static int g_checks = 0;

#define CHECK( cond, msg )                                              \
    do {                                                                \
        ++g_checks;                                                     \
        if ( !( cond ) ) {                                              \
            ++g_failures;                                               \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                               \
    } while ( 0 )

#define CHECK_THROWS( expr, msg )                                       \
    do {                                                                \
        ++g_checks;                                                     \
        bool threw = false;                                             \
        try {                                                           \
            (void)( expr );                                             \
        } catch ( const std::exception& ) {                             \
            threw = true;                                               \
        }                                                               \
        if ( !threw ) {                                                 \
            ++g_failures;                                               \
            std::printf( "FAIL [%s:%d] %s (expected exception)\n", __FILE__, __LINE__, msg ); \
        }                                                               \
    } while ( 0 )

// File / process helpers

static std::string unquote( std::string s ) {
    if ( s.size() >= 2 && s.front() == '"' && s.back() == '"' ) s = s.substr( 1, s.size() - 2 );
    return s;
}

static std::string readFile( const std::string& path ) {
    // Compile definitions carry CMake `="..."` quotes; strip them.
    std::ifstream f( unquote( path ), std::ios::binary );
    if ( !f ) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// CUDA plumbing (runtime API for memory, driver API for the NVRTC pipeline)

static void cudaCheck( cudaError_t r, const char* what ) {
    if ( r != cudaSuccess ) {
        std::fprintf( stderr, "CUDA error %s: %s\n", what, cudaGetErrorString( r ) );
        std::exit( 1 );
    }
}

struct Device {
    int dev = 0;
    int major = 0;
    int minor = 0;
    CUcontext ctx = nullptr;

    std::string archFlag() const { return "-arch=sm_" + std::to_string( major * 10 + minor ); }

    void init() {
        cudaCheck( cudaSetDevice( dev ), "cudaSetDevice" );
        cudaDeviceProp prop;
        cudaCheck( cudaGetDeviceProperties( &prop, dev ), "cudaGetDeviceProperties" );
        major = prop.major;
        minor = prop.minor;
        if ( cuDevicePrimaryCtxRetain( &ctx, CUdevice( dev ) ) != CUDA_SUCCESS
             || cuCtxSetCurrent( ctx ) != CUDA_SUCCESS )
            std::fprintf( stderr, "warning: failed to retain/set the primary context\n" );
    }
};

// Toolchain for the shared JitCompiler: slangc path + prelude dir come from the
// compile definitions (which carry their own CMake quotes), the arch flag from
// the runtime device, the scratch dir from PHOENIX_TEST_DIR.
static PHOENIX::DSL::JitToolchain makeToolchain( const Device& dev ) {
    PHOENIX::DSL::JitToolchain t;
    t.slangc = unquote( PHOENIX_SLANGC );
    // No prelude_dir: the prelude is baked into the emitted source (skeleton.cpp).
    t.work_dir = unquote( PHOENIX_TEST_DIR );
    t.arch_flag = dev.archFlag();
    t.cuda_include = unquote( PHOENIX_CUDA_INCLUDE );
    t.quiet = false;
    fs::create_directories( t.work_dir );
    return t;
}

// Slang-emitted StructuredBuffer<T> ABI mirror (16 bytes: data ptr + count) —
// the reusable DSL::SlangBuffer (include/dsl/kernel_args.hpp).
using SlangBuffer = PHOENIX::DSL::SlangBuffer;

// complex<float> / complex<double> PODs (layout-identical to the emitted
// complex<T> structs).
struct C2 { float re = 0.0f, im = 0.0f; };
struct D2 { double re = 0.0, im = 0.0; };

// Build the void** launch array for an emitted kernel via the library
// KernelArgList. Matrix params map to
// SlangBuffers (resolved by name), the Arguments struct
// to one SlangBuffer per used vector in canonical order. OwnedArgVectors owns
// the cudaMalloc'd per-vector device buffers — KernelArgList itself is a view
// and owns no device memory.
struct OwnedArgVectors {
    std::vector<void*> dev;
    ~OwnedArgVectors() {
        for ( void* p : dev )
            if ( p ) cudaFree( p );
    }
};

static PHOENIX::DSL::KernelArgList makeLaunchPlan(
    const PHOENIX::DSL::DslKernel& k, const std::map<std::string, void*>& matrix_ptrs, size_t matrix_count,
    const std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>>& args_data, OwnedArgVectors& owned ) {
    const auto matrix_resolver = [&]( const std::string& name, SlangBuffer& out ) -> bool {
        auto it = matrix_ptrs.find( name );
        if ( it == matrix_ptrs.end() ) return false;
        out = { it->second, matrix_count };
        return true;
    };
    const auto vector_resolver = [&]( PHOENIX::DSL::VectorType t, SlangBuffer& out ) -> bool {
        auto it = args_data.find( t );
        if ( it == args_data.end() ) return false;
        const std::vector<std::uint8_t>& bytes = it->second;
        void* dev = nullptr;
        const size_t size = std::max<size_t>( bytes.size(), 1 );
        cudaCheck( cudaMalloc( &dev, size ), "cudaMalloc (args vector)" );
        if ( !bytes.empty() )
            cudaCheck( cudaMemcpy( dev, bytes.data(), bytes.size(), cudaMemcpyHostToDevice ), "cudaMemcpy (args vector)" );
        owned.dev.push_back( dev );
        out = { dev, bytes.size() / PHOENIX::DSL::vectorTypeSize( t ) };
        return true;
    };
    return PHOENIX::DSL::KernelArgList::make( k, matrix_resolver, vector_resolver );
}

static void launch( const NVRTC::CudaModule& mod, const char* entry, int grid, void** args, CUstream stream = nullptr ) {
    mod.launch( mod.kernel( entry ), dim3( grid ), dim3( 256 ), args, stream );
}

// Max relative diff over the interior of two complex outputs (padded rows).
template <typename T>
static double maxRelDiffC( const T* a, const T* b, int n, int row_offset ) {
    double m = 0.0;
    for ( int r = 0; r < n; ++r )
        for ( int c = 0; c < n; ++c ) {
            const size_t i = size_t( row_offset ) * ( r + 1 ) + 1 + c;
            const double ar = double( a[i].re ), ai = double( a[i].im );
            const double br = double( b[i].re ), bi = double( b[i].im );
            const double den = std::max( { std::abs( br ), std::abs( bi ), 1e-30 } );
            m = std::max( { m, std::abs( ar - br ) / den, std::abs( ai - bi ) / den } );
        }
    return m;
}

// Unit checks (pure host, no CUDA)

static void unitParser() {
    std::printf( "-- unit: parser --\n" );

    const std::string good = "# comment\n"
                             "-- Input --\n"
                             "in_wf : complex64 | complex32 & matrix\n"
                             "g_c : float64 | float32\n"
                             "gamma_c : float32\n"
                             "-- Output --\n"
                             "out_wf : complex64 | complex32 & matrix\n"
                             "-- Kernel --\n"
                             "    var x = in_wf[i];\n"
                             "    out_wf[i] = x * g_c;\n";
    PHOENIX::DSL::DslSource src;
    CHECK( !( src = PHOENIX::DSL::parseDslSource( good ) ).empty(), "parse valid source" );
    CHECK( src.scalars.size() == 2 && src.scalars[0].name == "g_c" && src.scalars[1].name == "gamma_c",
           "scalar names" );
    CHECK( src.scalars[0].types.size() == 2
               && src.scalars[0].types[0] == PHOENIX::DSL::VectorType::Float64
               && src.scalars[0].types[1] == PHOENIX::DSL::VectorType::Float32,
           "scalar declared range" );
    CHECK( src.inputs.size() == 1 && src.inputs[0].name == "in_wf", "input matrix" );
    CHECK( src.outputs.size() == 1 && src.outputs[0].name == "out_wf", "output matrix" );
    CHECK( src.body.find( "var x = in_wf[i];" ) != std::string::npos, "body stored verbatim" );

    // inout matrix (Input + Output) is allowed and deduped by resolveBindings.
    const std::string inout = "-- Input --\n"
                              "io : complex32 & matrix\n"
                              "-- Output --\n"
                              "io : complex32 & matrix\n"
                              "-- Kernel --\n"
                              "    io[i] = io[i];\n";
    PHOENIX::DSL::ResolvedBindings rb = PHOENIX::DSL::resolveBindings( PHOENIX::DSL::parseDslSource( inout ), PHOENIX::DSL::EmitConfig{} );
    CHECK( rb.matrices.size() == 1 && rb.matrices[0].readwrite, "inout matrix deduped + readwrite" );

    // Error cases.
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : float32\n" ), "missing kernel section" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "x : float32\n-- Kernel --\ny\n" ), "declaration outside section" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : complex64 | float32\n-- Kernel --\ny\n" ), "family mix" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : float32 | float64\n-- Kernel --\ny\n" ), "precision not highest-first" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : float32\nx : float32\n-- Kernel --\ny\n" ), "duplicate scalar" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : int32\n-- Output --\ny : float32\n-- Kernel --\ny\n" ), "scalar in output section" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\narguments : float32\n-- Kernel --\ny\n" ), "reserved name" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : quantum\n-- Kernel --\ny\n" ), "unknown datatype" );
}

static void unitPrecision() {
    std::printf( "-- unit: precision resolution --\n" );
    using namespace PHOENIX::DSL;
    const std::vector<VectorType> f64f32 = { VectorType::Float64, VectorType::Float32 };
    const std::vector<VectorType> f32f16 = { VectorType::Float32, VectorType::Float16 };
    CHECK( resolveType( f64f32, PrecisionCeiling::FP64 ) == VectorType::Float64, "fp64 ceiling -> fp64" );
    CHECK( resolveType( f64f32, PrecisionCeiling::FP32 ) == VectorType::Float32, "fp32 ceiling -> fp32 (demotion allowed)" );
    CHECK( resolveType( f32f16, PrecisionCeiling::FP16 ) == VectorType::Float16, "fp16 ceiling -> fp16" );
    CHECK( resolveType( f32f16, PrecisionCeiling::FP64 ) == VectorType::Float32, "highest declared <= ceiling" );
    CHECK( resolveType( { VectorType::Int32, VectorType::Int64 }, PrecisionCeiling::FP32 ) == VectorType::Int64,
           "ints ignore the fp ceiling, pick highest" );
    CHECK( resolveType( { VectorType::Complex64, VectorType::Complex32 }, PrecisionCeiling::FP32 )
               == VectorType::Complex32, "complex follows the ceiling" );
    // Demotion floor: the ceiling is a MAX, the declaration is a FLOOR. When
    // every declared type exceeds the ceiling, the lowest declared type wins
    // (an "always fp64" buffer stays fp64 even under an fp32 ceiling).
    CHECK( resolveType( { VectorType::Float64 }, PrecisionCeiling::FP32 ) == VectorType::Float64,
           "fp64-only clamps to fp64 (declaration floor)" );
    CHECK( resolveType( { VectorType::Float32 }, PrecisionCeiling::FP16 ) == VectorType::Float32,
           "fp32-only clamps to fp32 (declaration floor)" );
    CHECK( resolveType( f64f32, PrecisionCeiling::FP16 ) == VectorType::Float32,
           "fp16 ceiling + float32 floor -> float32" );
    CHECK( resolveType( { VectorType::Complex64, VectorType::Complex32 }, PrecisionCeiling::FP16 )
               == VectorType::Complex32, "complex has no fp16 -> complex32 floor" );
}

static void unitBakeLiterals() {
    std::printf( "-- unit: bake-literal validation --\n" );
    using namespace PHOENIX::DSL;
    CHECK( isValidBakedLiteral( "3e-06" ), "exponent literal" );
    CHECK( isValidBakedLiteral( "0.15" ), "decimal literal" );
    CHECK( isValidBakedLiteral( "0.15f" ), "float suffix" );
    CHECK( isValidBakedLiteral( "0.16666666666666666lf" ), "double suffix" );
    CHECK( isValidBakedLiteral( "-1.5" ), "negative literal" );
    CHECK( isValidBakedLiteral( "42" ), "integer literal" );
    CHECK( isValidBakedLiteral( "1.0h" ), "half suffix" );
    CHECK( isValidBakedLiteral( "0x1.8p1" ), "hex float" );
    CHECK( isValidBakedLiteral( "0, 0.5" ), "complex pair" );
    CHECK( isValidBakedLiteral( "-1.0,0.25" ), "complex pair signed, no spaces" );
    CHECK( isValidBakedLiteral( "1.0f, -0.5" ), "complex pair mixed suffix" );
    CHECK( !isValidBakedLiteral( "1.0\n#include \"x\"" ), "newline breakout" );
    CHECK( !isValidBakedLiteral( "1/*\n*/" ), "comment breakout" );
    CHECK( !isValidBakedLiteral( "1//c" ), "line-comment breakout" );
    CHECK( !isValidBakedLiteral( "\"1\"" ), "string breakout" );
    CHECK( !isValidBakedLiteral( "1#2" ), "hash breakout" );
    CHECK( !isValidBakedLiteral( "" ), "empty literal" );
}

static void unitSubstitution() {
    std::printf( "-- unit: substitution --\n" );
    using namespace PHOENIX::DSL;

    const std::string src_text = "-- Input --\n"
                                 "g_c : float64 | float32\n"
                                 "gamma_c : float32\n"
                                 "-- Output --\n"
                                 "out : complex32 & matrix\n"
                                 "-- Kernel --\n"
                                 "    // g_c inside a comment stays g_c\n"
                                 "    float v = g_c + gamma_c; /* g_c */\n"
                                 "    out[i] = v; // g_c\n";
    EmitConfig cfg;
    cfg.kernel_name = "t";
    cfg.ceiling = PrecisionCeiling::FP32;
    cfg.geometry = { 8, 8, 1, 0, 10 };
    const DslKernel k = emitKernel( src_text, "t", cfg );

    // Unbaked scalars -> arguments.float32[index] in declaration order.
    int g_c_idx = -1, gamma_idx = -1;
    for ( const Binding& b : k.bindings )
        if ( b.name == "g_c" ) g_c_idx = b.index;
        else if ( b.name == "gamma_c" ) gamma_idx = b.index;
    CHECK( g_c_idx == 0 && gamma_idx == 1, "per-vector indices in declaration order" );

    CHECK( k.used_vectors.size() == 1 && k.used_vectors[0] == VectorType::Float32, "used vectors canonical" );
    CHECK( k.source.find( "arguments.float32[0]" ) != std::string::npos, "name -> arguments index" );
    CHECK( k.source.find( "// g_c inside a comment stays g_c" ) != std::string::npos, "comment untouched" );
    CHECK( k.source.find( "/* g_c */" ) != std::string::npos, "block comment untouched" );
    CHECK( k.source.find( "float v = arguments.float32[0] + arguments.float32[1];" ) != std::string::npos,
           "body rewritten with indices" );
    CHECK( k.source.find( "RWStructuredBuffer<complex<float>> out" ) != std::string::npos, "output matrix RW" );
    CHECK( k.source.find( "#include \"complex.slang\"" ) == std::string::npos, "prelude not #included" );
    CHECK( k.source.find( "cmi_conjugate" ) != std::string::npos, "prelude baked into source" );
    CHECK( k.source.find( "PHOENIX_GEOM_ROW_OFFSET 10" ) != std::string::npos, "geometry baked" );
    CHECK( k.params.size() == 2 && k.params[0].name == "out" && k.params[1].is_arguments, "params order" );
    // The Arguments struct param must carry the explicit `uniform` modifier:
    // Slang otherwise warns E38040 (implicit uniform) for this struct.
    CHECK( k.source.find( "uniform Arguments arguments," ) != std::string::npos, "Arguments param explicitly uniform" );

    // Baked scalars keep their name, consume no index, and add a define.
    EmitConfig cfg_baked = cfg;
    cfg_baked.bake_set["g_c"] = "3e-06";
    cfg_baked.bake_set["gamma_c"] = "0.15";
    const DslKernel kb = emitKernel( src_text, "tb", cfg_baked );
    CHECK( kb.source.find( "#define g_c float(3e-06)" ) != std::string::npos, "baked define with cast" );
    CHECK( kb.source.find( "#define gamma_c float(0.15)" ) != std::string::npos, "baked define 2" );
    CHECK( kb.source.find( "float v = g_c + gamma_c;" ) != std::string::npos, "baked names kept" );
    CHECK( kb.used_vectors.empty(), "no vectors when all scalars baked" );
    CHECK( kb.source.find( "struct Arguments" ) == std::string::npos, "no Arguments struct when fully baked" );

    // Bake safety: an invalid literal is refused at emit time.
    EmitConfig cfg_bad = cfg;
    cfg_bad.bake_set["g_c"] = "1/*break*/";
    CHECK_THROWS( emitKernel( src_text, "tbad", cfg_bad ), "invalid baked literal refused" );

    // Dot-member accesses are never substituted (arguments.g_c would stay whole).
    const std::string dot_src = "-- Input --\ng_c : float32\n-- Output --\nout : complex32 & matrix\n-- Kernel --\n    out[i] = arguments.g_c + g_c;\n";
    const DslKernel kd = emitKernel( dot_src, "tdot", cfg );
    CHECK( kd.source.find( "arguments.g_c + arguments.float32[0]" ) != std::string::npos,
           "member access untouched, standalone replaced" );
}

static void unitFlagDefines() {
    std::printf( "-- unit: feature-flag defines --\n" );
    using namespace PHOENIX::DSL;

    // The body selects variants with #if PHOENIX_USE_*; the flags are baked via
    // EmitConfig.flag_defines so the emitted source carries the baked booleans
    // ahead of the body. The parser must leave the #if lines untouched.
    const std::string src_text = "-- Input --\n"
                                 "in_wf : complex32 & matrix\n"
                                 "w : float64 | float32\n"
                                 "-- Output --\n"
                                 "out_wf : complex32 & matrix\n"
                                 "-- Kernel --\n"
                                 "#if PHOENIX_USE_TETM\n"
                                 "    out_wf[i] = in_wf[i] + w;\n"
                                 "#else\n"
                                 "    out_wf[i] = in_wf[i] - w;\n"
                                 "#endif\n";
    EmitConfig cfg;
    cfg.kernel_name = "tflags";
    cfg.ceiling = PrecisionCeiling::FP32;
    cfg.geometry = { 8, 8, 1, 0, 10 };
    cfg.flag_defines["PHOENIX_USE_TETM"] = "1";
    const DslKernel k = emitKernel( src_text, "tflags", cfg );

    CHECK( k.source.find( "#define PHOENIX_USE_TETM 1" ) != std::string::npos, "flag define baked" );
    CHECK( k.source.find( "#if PHOENIX_USE_TETM" ) != std::string::npos, "#if block passed through" );
    CHECK( k.source.find( "#else" ) != std::string::npos, "#else passed through" );
    CHECK( k.defines.at( "PHOENIX_USE_TETM" ) == "1", "flag recorded in the bake set" );
    // The body's scalars are still rewritten (w -> arguments.float32[0]).
    CHECK( k.source.find( "in_wf[i] + arguments.float32[0];" ) != std::string::npos, "unbaked scalar rewritten" );

    // Invalid flag literals are refused like baked scalars.
    EmitConfig cfg_bad = cfg;
    cfg_bad.flag_defines["PHOENIX_USE_TETM"] = "1 /*break*/";
    CHECK_THROWS( emitKernel( src_text, "tflags_bad", cfg_bad ), "invalid flag literal refused" );
}

// Backend-specialized sections: the target is baked as
// PHOENIX_TARGET_CUDA/VULKAN and the host-side usage analysis must resolve the
// same branch the compiler will, so bindings that only a non-selected branch
// references are marked unused (and dropped from the Arguments struct).
static void unitBackendSections() {
    std::printf( "-- unit: backend-specialized sections --\n" );
    using namespace PHOENIX::DSL;

    const std::string src_text = "-- Input --\n"
                                 "in_cuda : complex32 & matrix\n"
                                 "in_vk : complex32 & matrix\n"
                                 "in_common : complex32 & matrix\n"
                                 "g_c : float32\n"
                                 "-- Output --\n"
                                 "out_wf : complex32 & matrix\n"
                                 "-- Kernel --\n"
                                 "#if PHOENIX_TARGET_CUDA\n"
                                 "    out_wf[i] = in_cuda[i] * g_c;\n"
                                 "#elif PHOENIX_TARGET_VULKAN\n"
                                 "    out_wf[i] = in_vk[i] + g_c;\n"
                                 "#else\n"
                                 "    out_wf[i] = in_common[i];\n"
                                 "#endif\n";

    EmitConfig cfg;
    cfg.kernel_name = "target_sections";
    cfg.ceiling = PrecisionCeiling::FP32;
    cfg.geometry = { 8, 8, 1, 0, 10 };

    const auto usedOf = []( const DslKernel& k, const std::string& n ) {
        for ( const Binding& b : k.bindings )
            if ( b.name == n ) return b.used;
        return false;
    };

    // Default target is CUDA: the #if branch wins, #elif/#else are dead.
    const DslKernel kc = emitKernel( src_text, "target_sections", cfg );
    CHECK( kc.source.find( "#define PHOENIX_TARGET_CUDA 1" ) != std::string::npos, "CUDA target define = 1" );
    CHECK( kc.source.find( "#define PHOENIX_TARGET_VULKAN 0" ) != std::string::npos, "Vulkan target define = 0" );
    CHECK( usedOf( kc, "in_cuda" ), "CUDA branch binding used under CUDA" );
    CHECK( !usedOf( kc, "in_vk" ), "Vulkan branch binding unused under CUDA" );
    CHECK( !usedOf( kc, "in_common" ), "else branch binding unused under CUDA" );

    // Vulkan target: the #elif branch wins.
    EmitConfig vk = cfg;
    vk.target = DslTarget::Vulkan;
    const DslKernel kv = emitKernel( src_text, "target_sections", vk );
    CHECK( kv.source.find( "#define PHOENIX_TARGET_VULKAN 1" ) != std::string::npos, "Vulkan target define = 1" );
    CHECK( usedOf( kv, "in_vk" ), "Vulkan branch binding used under Vulkan" );
    CHECK( !usedOf( kv, "in_cuda" ), "CUDA branch binding unused under Vulkan" );
    CHECK( !usedOf( kv, "in_common" ), "else branch binding unused under Vulkan" );

    // #else is taken when every earlier branch is false (unknown symbol = false).
    const std::string else_src = "-- Input --\n"
                                 "in_cuda : complex32 & matrix\n"
                                 "in_vk : complex32 & matrix\n"
                                 "in_common : complex32 & matrix\n"
                                 "-- Output --\n"
                                 "out_wf : complex32 & matrix\n"
                                 "-- Kernel --\n"
                                 "#if PHOENIX_TARGET_CUDA\n"
                                 "    out_wf[i] = in_cuda[i];\n"
                                 "#elif PHOENIX_NOT_A_TARGET\n"
                                 "    out_wf[i] = in_vk[i];\n"
                                 "#else\n"
                                 "    out_wf[i] = in_common[i];\n"
                                 "#endif\n";
    const DslKernel ke = emitKernel( else_src, "target_else", vk ); // Vulkan: #if false, #elif unknown false
    CHECK( usedOf( ke, "in_common" ), "#else taken when all branches false" );
    CHECK( !usedOf( ke, "in_cuda" ) && !usedOf( ke, "in_vk" ), "unselected branches are dead" );

    // Nested blocks inside a disabled branch stay disabled.
    const std::string nested_src = "-- Input --\n"
                                   "a : complex32 & matrix\n"
                                   "b : complex32 & matrix\n"
                                   "c : complex32 & matrix\n"
                                   "-- Output --\n"
                                   "out_wf : complex32 & matrix\n"
                                   "-- Kernel --\n"
                                   "#if PHOENIX_TARGET_CUDA\n"
                                   "    #if PHOENIX_USE_TETM\n"
                                   "        out_wf[i] = a[i];\n"
                                   "    #else\n"
                                   "        out_wf[i] = b[i];\n"
                                   "    #endif\n"
                                   "#else\n"
                                   "    out_wf[i] = c[i];\n"
                                   "#endif\n";
    EmitConfig nested = cfg;
    nested.flag_defines["PHOENIX_USE_TETM"] = "1";
    const DslKernel kn = emitKernel( nested_src, "target_nested", nested );
    CHECK( usedOf( kn, "a" ) && !usedOf( kn, "b" ) && !usedOf( kn, "c" ), "nested #if inside active CUDA branch" );
    EmitConfig nested_vk = nested;
    nested_vk.target = DslTarget::Vulkan;
    const DslKernel knv = emitKernel( nested_src, "target_nested", nested_vk );
    CHECK( usedOf( knv, "c" ) && !usedOf( knv, "a" ) && !usedOf( knv, "b" ), "nested block dead under Vulkan" );
}

static void unitSummation() {
    std::printf( "-- unit: summation emitter --\n" );
    using namespace PHOENIX::DSL;

    SummationOptions opts;
    opts.weights = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
    opts.mode = SummationMode::SumToInput;
    const SummationSpec spec = emitSummationSource( opts );
    CHECK( spec.baked_weights.size() == 4, "four baked weights" );
    CHECK( spec.baked_weights.at( "w0" ) == "0.16666666666666666lf", "weight literal double suffix" );

    EmitConfig cfg;
    cfg.kernel_name = "sum_to_input";
    cfg.ceiling = PrecisionCeiling::FP32;
    cfg.geometry = { 8, 8, 1, 0, 10 };
    cfg.bake_set = spec.baked_weights;
    const DslKernel k = emitKernel( spec.source, cfg );

    CHECK( k.source.find( "var res = w0 * k[i + 0 * stage_stride]" ) != std::string::npos, "sum term 0" );
    CHECK( k.source.find( "w3 * k[i + 3 * stage_stride]" ) != std::string::npos, "sum term 3" );
    // dt is an unbaked scalar -> arguments.float32[0]; weights stay named (baked defines).
    CHECK( k.source.find( "out[i] = in[i] + arguments.float32[0] * res;" ) != std::string::npos, "real-dt update" );
    CHECK( k.source.find( "#define w0 float(0.16666666666666666lf)" ) != std::string::npos, "weight baked with cast" );
    CHECK( k.source.find( "StructuredBuffer<complex<float>> in" ) != std::string::npos, "input matrix complex32" );

    // complex_dt path uses cmi_conjugate (bitwise the AOT `complex(0,-dt)*res`).
    SummationOptions oc = opts;
    oc.complex_dt = true;
    const DslKernel kc = emitKernel( emitSummationSource( oc ).source, cfg );
    CHECK( kc.source.find( "cmi_conjugate(arguments.float32[0] * res)" ) != std::string::npos, "complex-dt update" );

    // Error mode writes a real buffer (rk_error is real, RW).
    SummationOptions oe = opts;
    oe.mode = SummationMode::Error;
    const DslKernel ke = emitKernel( emitSummationSource( oe ).source, cfg );
    CHECK( ke.source.find( "rk_error[i] = cabs2(arguments.float32[0] * res);" ) != std::string::npos, "error reset" );
    CHECK( ke.source.find( "RWStructuredBuffer<float> rk_error" ) != std::string::npos, "error buffer is real RW" );
    CHECK( ke.source.find( "RWStructuredBuffer<complex<float>> rk_error" ) == std::string::npos, "error buffer not complex" );

    // Multi-element: the vectorized body loops over a flat domain index, bakes
    // PHOENIX_EPT, and the prologue does not declare `i`.
    SummationOptions ov = opts;
    ov.elements_per_thread = kSummationElementsPerThread;
    const SummationSpec specv = emitSummationSource( ov );
    EmitConfig cfgv = cfg;
    cfgv.elements_per_thread = ov.elements_per_thread;
    cfgv.bake_set = specv.baked_weights;
    const DslKernel kv = emitKernel( specv.source, cfgv );
    const std::string ept_lit = std::to_string( kSummationElementsPerThread );
    CHECK( kv.source.find( "#define PHOENIX_EPT " + ept_lit ) != std::string::npos, "EPT define baked" );
    CHECK( kv.source.find( "phx_tidx * PHOENIX_EPT" ) != std::string::npos, "vectorized loop over the flat index" );
    CHECK( kv.source.find( "phx_domain" ) != std::string::npos, "domain bound present" );
    CHECK( kv.source.find( "const int i = phx_row_offset" ) == std::string::npos, "vectorized prologue does not declare i" );
    // The classic (EPT=1) source keeps the single-element prologue and no loop.
    CHECK( k.source.find( "const int i = phx_row_offset" ) != std::string::npos, "classic prologue declares i" );
    CHECK( k.source.find( "PHOENIX_EPT" ) == std::string::npos, "classic source has no EPT define" );

    CHECK_THROWS( emitSummationSource( SummationOptions{} ), "no weights refused" );
}

// The system `-- Summation Hook --` is injected into the single
// per-component summation kernel. The GP hook must reproduce the reference
// `dwTerm()` arithmetic exactly, the reservoir read must gate on the baked
// feature flags, and a per-component slice must not leak another component's
// statement.
static void unitSummationHook() {
    std::printf( "-- unit: summation hook (system document -> emitter) --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::DSL;
    using namespace PHOENIX::System;

    const SystemParseResult gp = parseSystemSource( kSystemSource_gpscalar, "gpscalar" );
    CHECK( gp.ok() && gp.document.summation.has_value(), "gpscalar hook present" );
    if ( !gp.ok() || !gp.document.summation ) return;

    const ScalarCatalog& cat = solverScalarCatalog();

    const auto usedOf = []( const DslKernel& k, const std::string& n ) {
        for ( const Binding& b : k.bindings )
            if ( b.name == n ) return b.used;
        return false;
    };

    const auto emitFor = [&]( const SystemDocument& doc, const std::string& component,
                              bool reservoir, bool stochastic ) {
        SummationOptions opts;
        opts.weights = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
        opts.mode = SummationMode::SumToInput;
        const std::map<std::string, int> guards = { { "PHOENIX_USE_RESERVOIR", reservoir ? 1 : 0 },
                                                    { "PHOENIX_USE_STOCHASTIC", stochastic ? 1 : 0 } };
        applySummationHook( doc, cat, guards, component, opts );
        const SummationSpec spec = emitSummationSource( opts );
        EmitConfig cfg;
        cfg.kernel_name = "hook_test";
        cfg.ceiling = PrecisionCeiling::FP32;
        cfg.geometry = { 8, 8, 1, 0, 10 };
        cfg.bake_set = spec.baked_weights;
        // Bake the hook's scalars so the emitted arithmetic reads with names
        // (an unbaked scalar is rewritten to `arguments.float32[n]`).
        cfg.bake_set["R"] = "1.0";
        cfg.bake_set["gamma_c"] = "0.15";
        cfg.bake_set["dV"] = "0.01";
        cfg.flag_defines = { { "PHOENIX_USE_RESERVOIR", reservoir ? "1" : "0" },
                             { "PHOENIX_USE_STOCHASTIC", stochastic ? "1" : "0" } };
        return emitKernel( spec.source, cfg );
    };

    // Stochastic + reservoir: the exact reference dwTerm() expression, with `dW`
    // in place of `random_number` and `in(n)` in place of `reservoir_plus`.
    const DslKernel k = emitFor( gp.document, "psi", true, true );
    CHECK( k.source.find( "w_sum * dW[i] * csqrt((R * in_n[i] + gamma_c) / (4.0 * dV))" ) != std::string::npos,
           "hook reproduces the dwTerm arithmetic" );
    CHECK( k.source.find( "StructuredBuffer<complex<float>> dW" ) != std::string::npos, "hook declares dW input" );
    CHECK( k.source.find( "StructuredBuffer<complex<float>> in_n" ) != std::string::npos, "hook declares in_n input" );
    CHECK( usedOf( k, "dW" ) && usedOf( k, "in_n" ), "reservoir+stochastic hook uses dW and in_n" );

    // Stochastic without reservoir: the no-reservoir branch; `in_n` is absent.
    const DslKernel knr = emitFor( gp.document, "psi", false, true );
    CHECK( knr.source.find( "w_sum * dW[i] * sqrt(gamma_c / (4.0 * dV))" ) != std::string::npos,
           "no-reservoir branch injected" );
    // The `#if` block is retained textually (the downstream compiler resolves
    // it); the reservoir input is not declared/used when the guard is off.
    CHECK( !usedOf( knr, "in_n" ), "no in_n when the reservoir is off" );

    // Stochastic off: the hook is dead, so no dW binding is declared/used.
    const DslKernel koff = emitFor( gp.document, "psi", true, false );
    CHECK( !usedOf( koff, "dW" ), "no dW when stochastic is off" );

    // gptetm: the per-component slice keeps only its own statement, and the
    // minus slice reads the MINUS reservoir (a copy-paste bug read n_plus).
    const SystemParseResult te = parseSystemSource( kSystemSource_gptetm, "gptetm" );
    CHECK( te.ok() && te.document.summation.has_value(), "gptetm hook present" );
    if ( te.ok() && te.document.summation ) {
        const DslKernel kte = emitFor( te.document, "psi_minus", true, true );
        CHECK( kte.source.find( "out[i] = out[i] + w_sum * dW[i] * csqrt((R * in_n_minus[i] + gamma_c) / (4.0 * dV));" )
                   != std::string::npos,
               "gptetm minus slice binds in_n_minus" );
        CHECK( kte.source.find( "psi_plus" ) == std::string::npos, "gptetm minus slice drops the plus statement" );
    }
}

// DeviceArguments unit checks — host-only, in-memory Buffer.

// In-memory Buffer for the host-side DeviceArguments semantics checks. Mirrors
// BufferCUDA's persistence behavior but needs no CUDA runtime.
class FakeBuffer : public PHOENIX::Buffer {
   public:
    FakeBuffer( size_t bytes, PHOENIX::BufferPersistence flags, const std::string& name )
        : bytes_( bytes ), flags_( flags ), name_( name ), dev_( bytes, 0 ), host_( bytes, 0 ) {}

    void* devicePtr() override { return dev_.data(); }
    void* hostPtr() override { return host_.data(); }
    void get() override { host_ = dev_; }
    void set() override { dev_ = host_; }
    PHOENIX::DeviceAddress deviceAddress() override { return reinterpret_cast<PHOENIX::DeviceAddress>( dev_.data() ); }
    void copyIn( size_t offset, size_t bytes, const void* src ) override {
        std::memcpy( dev_.data() + offset, src, bytes );
    }
    void copyOut( size_t offset, size_t bytes, void* dst ) override {
        std::memcpy( dst, dev_.data() + offset, bytes );
    }
    void zeroDevice() override { dev_.assign( bytes_, 0 ); }
    bool persistentHost() const override { return flags_ == PHOENIX::BufferPersistence::PersistentHost || flags_ == PHOENIX::BufferPersistence::PersistentBoth; }
    bool persistentDevice() const override { return flags_ == PHOENIX::BufferPersistence::PersistentDevice || flags_ == PHOENIX::BufferPersistence::PersistentBoth; }
    size_t sizeBytes() const override { return bytes_; }
    void freeDevice() override { dev_.assign( bytes_, 0 ); }
    void freeHost() override { host_.assign( bytes_, 0 ); }

   private:
    size_t bytes_;
    PHOENIX::BufferPersistence flags_;
    std::string name_;
    std::vector<std::uint8_t> dev_, host_;
};

static void unitDeviceArguments() {
    std::printf( "-- unit: DeviceArguments param model --\n" );
    using namespace PHOENIX::DSL;

    auto fakeFactory = []( size_t bytes, PHOENIX::BufferPersistence flags, const std::string& name ) {
        return std::make_unique<FakeBuffer>( bytes, flags, name );
    };
    PHOENIX::DeviceArguments params( fakeFactory );

    // createParameter: per-type indices, names, duplicate rejection.
    CHECK( params.createParameter( "g_c", VectorType::Float32, 3e-6 ) == 0, "float32 param index 0" );
    CHECK( params.createParameter( "gamma", VectorType::Float64, 0.15 ) == 0, "float64 param index 0" );
    CHECK( params.createParameter( "iters", VectorType::Int32, 5 ) == 0, "int32 param index 0" );
    CHECK( params.createParameter( "omega", VectorType::Float32, 1.5 ) == 1, "second float32 param index 1" );
    CHECK( params.createParameter( "alpha", VectorType::Complex64, 1.5 ) == 0, "complex64 param index 0" );
    CHECK_THROWS( params.createParameter( "g_c", VectorType::Float32 ), "duplicate param refused" );

    // has / lookup (name -> type + index).
    CHECK( params.has( "g_c" ) && !params.has( "nope" ), "has()" );
    VectorType t;
    PHOENIX::DeviceArguments::Index idx = 999;
    CHECK( params.lookup( "g_c", t, idx ) && t == VectorType::Float32 && idx == 0, "lookup g_c" );
    CHECK( params.lookup( "omega", t, idx ) && t == VectorType::Float32 && idx == 1, "lookup omega" );
    CHECK( params.lookup( "gamma", t, idx ) && t == VectorType::Float64 && idx == 0, "lookup gamma" );
    CHECK( !params.lookup( "nope", t, idx ), "lookup unknown" );

    // get/set round-trips (host mirror authoritative).
    CHECK( params.getParameter( "g_c" ) == 3e-6, "initial g_c" );
    params.setParameter( "g_c", 4e-6 );
    CHECK( params.getParameter( "g_c" ) == 4e-6, "set/get g_c" );
    params.setParameter( "alpha", 1.0, -2.5 );
    CHECK( params.getParameter( "alpha" ) == 1.0, "complex re stored" );
    CHECK_THROWS( params.setParameter( "g_c", 1.0, 2.0 ), "re/im setter refused for non-complex" );
    CHECK_THROWS( params.getParameter( "nope" ), "getParameter unknown refused" );
    CHECK_THROWS( params.setParameter( "nope", 1.0 ), "setParameter unknown refused" );

    // Precision flexibility: fp32 + fp64 + int slots coexist.
    CHECK( params.count( VectorType::Float32 ) == 2, "float32 vector has 2 slots" );
    CHECK( params.count( VectorType::Float64 ) == 1, "float64 vector has 1 slot" );
    CHECK( params.count( VectorType::Int32 ) == 1, "int32 vector has 1 slot" );
    CHECK( params.count( VectorType::Complex64 ) == 1, "complex64 vector has 1 slot" );
    CHECK( params.count( VectorType::Float16 ) == 0, "float16 not stored" );
    CHECK( params.devicePtr( VectorType::Float16 ) == nullptr, "no float16 device buffer" );

    // syncToDevice packs the typed bytes into the (fake) device side.
    params.syncToDevice();
    const float* f32 = static_cast<const float*>( params.devicePtr( VectorType::Float32 ) );
    CHECK( f32 && f32[0] == 4e-6f && f32[1] == 1.5f, "float32 bytes synced (packed as float)" );
    const double* f64 = static_cast<const double*>( params.devicePtr( VectorType::Float64 ) );
    CHECK( f64 && f64[0] == 0.15, "float64 bytes synced" );
    const std::int32_t* i32 = static_cast<const std::int32_t*>( params.devicePtr( VectorType::Int32 ) );
    CHECK( i32 && i32[0] == 5, "int32 bytes synced" );
    const double* c64 = static_cast<const double*>( params.devicePtr( VectorType::Complex64 ) );
    CHECK( c64 && c64[0] == 1.0 && c64[1] == -2.5, "complex64 re/im synced" );

    // A second sync pushes only the updated values.
    params.setParameter( "omega", 9.0 );
    params.syncToDevice();
    CHECK( static_cast<const float*>( params.devicePtr( VectorType::Float32 ) )[1] == 9.0f, "re-sync picks up the update" );
}

static void unitJitCache() {
    std::printf( "-- unit: JitCache disk cache --\n" );
    using namespace PHOENIX::DSL;

    const std::string dir = ( fs::temp_directory_path()
                              / ( "phoenix_cache_test_" + std::to_string( g_checks ) ) ).string();

    // Deterministic key: identical source+toolchain, differs on either.
    const std::string tag = jitToolchainTag( "cuda", "-arch=sm_86", "RTX 3070 Ti", "12040" );
    const std::string k1 = JitCache::keyFor( "some emitted source", tag );
    CHECK( k1 == JitCache::keyFor( "some emitted source", tag ), "cache key deterministic" );
    CHECK( JitCache::keyFor( "other source", tag ) != k1, "source is part of the key" );
    CHECK( JitCache::keyFor( "some emitted source", jitToolchainTag( "cuda", "-arch=sm_80", "RTX 3070 Ti", "12040" ) ) != k1,
           "arch is part of the key" );
    CHECK( JitCache::keyFor( "some emitted source", jitToolchainTag( "cuda", "-arch=sm_86", "RTX 4090", "12040" ) ) != k1,
           "device is part of the key" );
    CHECK( JitCache::keyFor( "some emitted source", jitToolchainTag( "cuda", "-arch=sm_86", "RTX 3070 Ti", "11000" ) ) != k1,
           "driver is part of the key" );

    // miss -> store -> hit round-trip, plus a corrupt (empty) entry == miss.
    JitCache cache( dir );
    std::string ptx;
    CHECK( !cache.load( k1, ptx ), "cache miss before store" );
    cache.store( k1, "some ptx bytes" );
    CHECK( cache.load( k1, ptx ) && ptx == "some ptx bytes", "cache hit round-trip" );
    cache.store( k1, "" );
    CHECK( !cache.load( k1, ptx ), "empty entry treated as a miss" );

    fs::remove_all( dir );
    CHECK( true, "cache test cleanup" );
}

// Device round-trips
#ifdef PHOENIX_BACKEND_CUDA
// Emit -> slangc -> NVRTC a DSL source into a module + entry.
struct CompiledKernel {
    std::string cu_source;
    NVRTC::CudaModule module;
    std::string entry;
    PHOENIX::DSL::DslKernel meta;
};

// The compile pipeline (slangc -> CUDA C++ -> NVRTC -> CudaModule) is the
// shared PHOENIX::DSL::JitCompiler; this is the only thin test-side wrapper.
// `already_cuda` skips the slangc round-trip (build-time emitted CUDA
// references are compiled by NVRTC directly).
static CompiledKernel compileKernel( const Device& dev, const PHOENIX::DSL::DslKernel& k,
                                     const std::string& tag, bool already_cuda = false ) {
    PHOENIX::DSL::JitCompiler compiler;
    const PHOENIX::DSL::JitToolchain tool = makeToolchain( dev );
    if ( already_cuda ) {
        const bool needs_half = std::find( k.used_vectors.begin(), k.used_vectors.end(),
                                           PHOENIX::DSL::VectorType::Float16 ) != k.used_vectors.end();
        NVRTC::CudaModule module = compiler.compileCu( k.source, tag, needs_half, tool ).module;
        return CompiledKernel{ k.source, std::move( module ), k.entry_name, k };
    }
    PHOENIX::DSL::JitCompiler::Result res = compiler.compile( k, tool );
    return CompiledKernel{ std::move( res.ptx ), std::move( res.module ), k.entry_name, k };
}

// Regression gate: the emitted source must also compile to SPIR-V.
//
// The Vulkan backend reuses the DSL bodies and the skeleton verbatim — measured
// to work for every kernel family, with slangc mapping StructuredBuffer params
// onto descriptor slots in declaration order and the `Ptr<Ptr<T>>` halo param
// onto a buffer-device-address uniform. This check exists so a future edit to a
// body or to the skeleton cannot silently break that sharing and fork the two
// backends. It only compiles — there is no Vulkan device involved.
static void checkSpirV( const Device& dev, const PHOENIX::DSL::DslKernel& k, const std::string& label ) {
    try {
        const PHOENIX::DSL::SlangOutput out =
            PHOENIX::DSL::runSlang( k, makeToolchain( dev ), PHOENIX::DSL::SlangTarget::SpirV );
        CHECK( !out.spirv.empty(), ( label + " emits SPIR-V" ).c_str() );
    } catch ( const std::exception& e ) {
        const std::string m = label + " SPIR-V: " + e.what();
        CHECK( false, m.c_str() );
    }
}

static void roundTripGpScalar( const Device& dev, const PHOENIX::DSL::DslKernel& k_unbaked,
                               const PHOENIX::DSL::DslKernel& k_baked, int n ) {
    std::printf( "-- device: gp_scalar round-trip (N=%d) --\n", n );
    const int halo = 1;
    const size_t padded = size_t( n + 2 * halo ) * ( n + 2 * halo );
    const int grid = ( n * n + 255 ) / 256;

    CompiledKernel ck_unbaked = compileKernel( dev, k_unbaked, "parser_gp_scalar_unbaked" );
    CompiledKernel ck_baked = compileKernel( dev, k_baked, "parser_gp_scalar_baked" );
    PHOENIX::DSL::DslKernel ref_meta;
    ref_meta.entry_name = "spike_gp_scalar";
    ref_meta.source = readFile( PHOENIX_SPIKE_REF_CU );
    CompiledKernel ck_ref = compileKernel( dev, ref_meta, "parser_ref_gp_scalar", /*already_cuda=*/true );

    // Device buffers: input, three outputs, params.
    void* in_dev = nullptr;
    void* out_unbaked = nullptr;
    void* out_baked = nullptr;
    void* out_ref = nullptr;
    void* params_dev = nullptr;
    cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
    cudaCheck( cudaMalloc( &out_unbaked, padded * sizeof( C2 ) ), "malloc out_unbaked" );
    cudaCheck( cudaMalloc( &out_baked, padded * sizeof( C2 ) ), "malloc out_baked" );
    cudaCheck( cudaMalloc( &out_ref, padded * sizeof( C2 ) ), "malloc out_ref" );
    cudaCheck( cudaMalloc( &params_dev, 7 * sizeof( float ) ), "malloc params" );

    const float kParams[7] = { 1.0f, -0.5f, 1.0f, 1.0f, 1.0f, 3e-06f, 0.15f };
    std::vector<C2> host_in( padded );
    std::srand( 1234 );
    for ( C2& c : host_in ) {
        c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
        c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
    }
    cudaCheck( cudaMemcpy( in_dev, host_in.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );
    cudaCheck( cudaMemcpy( params_dev, kParams, 7 * sizeof( float ), cudaMemcpyHostToDevice ), "copy params" );

    // Arguments: the 7 physics constants in declaration order (float32 vector).
    std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
    {
        std::vector<std::uint8_t> bytes( sizeof( float ) * 7 );
        std::memcpy( bytes.data(), kParams, sizeof( float ) * 7 );
        args[PHOENIX::DSL::VectorType::Float32] = std::move( bytes );
    }

    OwnedArgVectors owned_unbaked, owned_baked;
    auto plan_unbaked = makeLaunchPlan( k_unbaked, { { "in_wf", in_dev }, { "out_wf", out_unbaked } }, padded, args, owned_unbaked );
    launch( ck_unbaked.module, ck_unbaked.entry.c_str(), grid, plan_unbaked.pointers() );

    auto plan_baked = makeLaunchPlan( k_baked, { { "in_wf", in_dev }, { "out_wf", out_baked } }, padded, {}, owned_baked );
    launch( ck_baked.module, ck_baked.entry.c_str(), grid, plan_baked.pointers() );

    // Reference (spike, vector_loads): 3 buffers + 5 geom ints + 7 phys floats.
    int geom[5] = { n, n, halo, 0, n + 2 * halo };
    float phys[7];
    std::memcpy( phys, kParams, sizeof( phys ) );
    std::vector<void*> ref_ptrs;
    SlangBuffer sbin{ in_dev, padded }, sbout{ out_ref, padded }, sbparams{ params_dev, 7 };
    ref_ptrs = { &sbin, &sbout, &sbparams, &geom[0], &geom[1], &geom[2], &geom[3], &geom[4],
                 &phys[0], &phys[1], &phys[2], &phys[3], &phys[4], &phys[5], &phys[6] };
    launch( ck_ref.module, "spike_gp_scalar", grid, ref_ptrs.data() );

    cudaCheck( cudaDeviceSynchronize(), "sync round-trip" );
    cudaCheck( cudaMemcpy( host_in.data(), out_unbaked, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull unbaked" );
    std::vector<C2> host_baked( padded ), host_ref( padded );
    cudaCheck( cudaMemcpy( host_baked.data(), out_baked, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull baked" );
    cudaCheck( cudaMemcpy( host_ref.data(), out_ref, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull ref" );

    const double d_ub = maxRelDiffC( host_in.data(), host_ref.data(), n, n + 2 * halo );
    const double d_bk = maxRelDiffC( host_baked.data(), host_ref.data(), n, n + 2 * halo );
    const double d_bb = maxRelDiffC( host_in.data(), host_baked.data(), n, n + 2 * halo );
    std::printf( "  parser(unbaked)  vs spike-reference : %.3e\n", d_ub );
    std::printf( "  parser(baked)    vs spike-reference : %.3e\n", d_bk );
    std::printf( "  parser(baked)    vs parser(unbaked) : %.3e\n", d_bb );
    CHECK( d_ub < 1e-6, "unbaked parser kernel matches the reference" );
    CHECK( d_bk < 1e-6, "baked parser kernel matches the reference" );

    cudaFree( in_dev );
    cudaFree( out_unbaked );
    cudaFree( out_baked );
    cudaFree( out_ref );
    cudaFree( params_dev );
}

// Tolerance for "same math, independently written CUDA" comparisons. Exact bit
// equality is not achievable across two separately authored formulations even when
// both go through NVRTC: the compiler is free to contract `a*b + c` into an FMA in
// one and not the other, which is worth up to ~1 ULP per rounding. fp32 eps is
// 1.19e-7; 4 ULP leaves headroom for a couple of contraction differences while still
// catching any real algebraic divergence, which shows up orders of magnitude larger.
static constexpr double kAotUlpTol = 4.0 * 1.1920929e-7;

// Hand-written CUDA reference implementing the AOT scalar branch
// (kernel_gp_compute.cuh gp_scalar, scalar non-reservoir path) bit-for-bit,
// including GENERATE_SUBGRID_INDEX for an arbitrary current halo `ch`. Checks
// the DSL skeleton/body at every K-stage halo (ch = halo-Index), which
// the spike (ch=0 only) never covered.
static const char* kRefScalarCu = R"CUF(struct C2f { float re; float im; };
extern "C" __global__ void ref_scalar( int /*i*/, int N_c, int N_r, int halo, int ch, int row_offset,
    const C2f* __restrict__ in, C2f* __restrict__ out,
    float m_eff_scaled, float m2_over_dx2_p_dy2, float one_over_dy2, float one_over_dx2,
    float one_over_h_bar_s, float g_c, float gamma_c ) {
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i0 >= ( N_c + 2 * ch ) * ( N_r + 2 * ch ) ) return;
    int r = i0 / ( N_c + 2 * ch );
    int c = i0 % ( N_c + 2 * ch );
    int i = row_offset * ( r + halo - ch ) + ( halo - ch ) + c;

    const C2f wf = in[i];
    const C2f wf_mi = { wf.im, -wf.re };
    const float norm = wf.re * wf.re + wf.im * wf.im;

    // hamiltonian = ((m2*wf + vert*one_over_dy2) + horiz*one_over_dx2) * m_eff_scaled
    C2f h;
    h.re = m2_over_dx2_p_dy2 * wf.re;
    h.im = m2_over_dx2_p_dy2 * wf.im;
    h.re += ( in[i + row_offset].re + in[i - row_offset].re ) * one_over_dy2;
    h.im += ( in[i + row_offset].im + in[i - row_offset].im ) * one_over_dy2;
    h.re += ( in[i + 1].re + in[i - 1].re ) * one_over_dx2;
    h.im += ( in[i + 1].im + in[i - 1].im ) * one_over_dx2;
    h.re *= m_eff_scaled;
    h.im *= m_eff_scaled;

    C2f wf_plus = { h.im, -h.re }; // mi_conjugate
    wf_plus.re *= one_over_h_bar_s;
    wf_plus.im *= one_over_h_bar_s;
    const float nl = one_over_h_bar_s * g_c * norm;
    wf_plus.re += wf_mi.re * nl;
    wf_plus.im += wf_mi.im * nl;
    const float damp = 0.5f * gamma_c;
    wf_plus.re -= wf.re * damp;
    wf_plus.im -= wf.im * damp;
    out[i] = wf_plus;
}
)CUF";

// DSL gp_scalar (fixture, scalar branch) vs the AOT-exact reference at every
// current-halo stage (ch = halo - Index, i.e. 3,2,1,0 for RK4). Both are
// NVRTC-compiled so this isolates the DSL body + skeleton addressing from any
// compiler-codegen difference. Random O(1) data so the math is exercised.
static void roundTripGpScalarCh( const Device& dev, int n, int halo ) {
    std::printf( "-- device: gp_scalar vs AOT-exact reference per stage --\n" );
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;

    const std::string src_text = readFile( PHOENIX_FIXTURES_DIR "/gp_scalar.dsl" );
    const float kParams[7] = { 1.0f, -0.5f, 1.0f, 1.0f, 1.0f, 3e-06f, 0.15f };
    std::srand( 777 );
    std::vector<C2> host_in( padded );
    for ( C2& c : host_in ) {
        c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
        c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
    }

    for ( int ch = halo; ch >= 0; --ch ) {
        PHOENIX::DSL::EmitConfig cfg;
        cfg.kernel_name = "gp_scalar_ch" + std::to_string( ch );
        cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
        cfg.geometry = { n, n, halo, ch, row_offset };
        const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( src_text, cfg.kernel_name, cfg );
        CompiledKernel ck = compileKernel( dev, k, cfg.kernel_name );

        PHOENIX::DSL::DslKernel ref_meta;
        ref_meta.entry_name = "ref_scalar";
        ref_meta.source = kRefScalarCu;
        CompiledKernel ref = compileKernel( dev, ref_meta, "ref_scalar_ch" + std::to_string( ch ), /*already_cuda=*/true );

        void* in_dev = nullptr;
        void* out_dsl = nullptr;
        void* out_ref = nullptr;
        cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
        cudaCheck( cudaMalloc( &out_dsl, padded * sizeof( C2 ) ), "malloc out dsl" );
        cudaCheck( cudaMalloc( &out_ref, padded * sizeof( C2 ) ), "malloc out ref" );
        // Poison with distinct patterns: a cell neither kernel writes must not be able
        // to compare equal by accident (fresh cudaMalloc often hands back zeroed or
        // recycled memory, which silently turns an unwritten cell into a pass).
        cudaCheck( cudaMemset( out_dsl, 0x5A, padded * sizeof( C2 ) ), "poison out dsl" );
        cudaCheck( cudaMemset( out_ref, 0x3C, padded * sizeof( C2 ) ), "poison out ref" );
        cudaCheck( cudaMemcpy( in_dev, host_in.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );

        std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
        std::vector<std::uint8_t> bytes( sizeof( float ) * 7 );
        std::memcpy( bytes.data(), kParams, sizeof( float ) * 7 );
        args[PHOENIX::DSL::VectorType::Float32] = std::move( bytes );

        OwnedArgVectors owned;
        auto plan = makeLaunchPlan( k, { { "in_wf", in_dev }, { "out_wf", out_dsl } }, padded, args, owned );
        const int grid = ( ( n + 2 * ch ) * ( n + 2 * ch ) + 255 ) / 256;
        launch( ck.module, ck.entry.c_str(), grid, plan.pointers() );

        std::vector<void*> ref_ptrs;
        int i_dummy = 0;
        int geom[5] = { n, n, halo, ch, row_offset };
        float phys[7];
        std::memcpy( phys, kParams, sizeof( phys ) );
        SlangBuffer sbin{ in_dev, padded }, sbout{ out_ref, padded };
        ref_ptrs = { &i_dummy, &geom[0], &geom[1], &geom[2], &geom[3], &geom[4], &sbin, &sbout,
                     &phys[0], &phys[1], &phys[2], &phys[3], &phys[4], &phys[5], &phys[6] };
        launch( ref.module, "ref_scalar", grid, ref_ptrs.data() );

        cudaCheck( cudaDeviceSynchronize(), "sync per-ch" );
        std::vector<C2> hd( padded ), hr( padded );
        cudaCheck( cudaMemcpy( hd.data(), out_dsl, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull dsl" );
        cudaCheck( cudaMemcpy( hr.data(), out_ref, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull ref" );

        // Compare the true interior (rows/cols halo..halo+n-1). Both kernels write it at
        // every ch; anything outside is written only for larger ch, so a fixed offset of
        // 1 (as opposed to `halo`) would compare poisoned memory at ch < halo.
        double max_rel = 0.0;
        for ( int r = 0; r < n; ++r )
            for ( int c = 0; c < n; ++c ) {
                const size_t idx = size_t( row_offset ) * ( r + halo ) + halo + c;
                const double den = std::max( { std::abs( (double)hr[idx].re ), std::abs( (double)hr[idx].im ), 1e-30 } );
                const double rel = std::max( std::abs( (double)hd[idx].re - (double)hr[idx].re ) / den,
                                             std::abs( (double)hd[idx].im - (double)hr[idx].im ) / den );
                max_rel = std::max( max_rel, rel );
            }
        std::printf( "  ch=%d : maxRel %.3e\n", ch, max_rel );
        CHECK( max_rel <= kAotUlpTol, ( "gp_scalar matches AOT reference within tolerance at ch=" + std::to_string( ch ) ).c_str() );

        cudaFree( in_dev );
        cudaFree( out_dsl );
        cudaFree( out_ref );
    }
}

// Hand-written CUDA reference mirroring the `runge_sum_to_input_kw` AOT kernel
// (right-associative `w0*K0 + (w1*K1 + (w2*K2 + w3*K3))`, `out = in + dt*res`).
static const char* kRefSumCu = R"CUF(
struct C2f { float re; float im; };
extern "C" __global__ void ref_sum( int /*i*/, int N_c, int N_r, int halo, int ch, int row_offset,
    const C2f* __restrict__ in, const C2f* __restrict__ k, C2f* __restrict__ out,
    float dt, float w0, float w1, float w2, float w3 ) {
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i0 >= ( N_c + 2 * ch ) * ( N_r + 2 * ch ) ) return;
    int r = i0 / ( N_c + 2 * ch );
    int c = i0 % ( N_c + 2 * ch );
    int i = row_offset * ( r + halo - ch ) + ( halo - ch ) + c;
    int stride = row_offset * ( N_r + 2 * halo );
    C2f res = { w3 * k[i + 3 * stride].re, w3 * k[i + 3 * stride].im };
    res = { w2 * k[i + 2 * stride].re + res.re, w2 * k[i + 2 * stride].im + res.im };
    res = { w1 * k[i + 1 * stride].re + res.re, w1 * k[i + 1 * stride].im + res.im };
    res = { w0 * k[i + 0 * stride].re + res.re, w0 * k[i + 0 * stride].im + res.im };
    out[i] = { in[i].re + dt * res.re, in[i].im + dt * res.im };
}
)CUF";

// DSL SumToInput (RK4 tableau) vs the AOT-exact reference, per stage. Both
// NVRTC-compiled; isolates the summation emitter + skeleton from codegen.
static void roundTripSummationAot( const Device& dev, int n, int halo ) {
    std::printf( "-- device: summation vs AOT-exact reference per stage --\n" );
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const double weights[4] = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
    const float dt = 0.001f;
    const float kWeights[4] = { float( 1.0 / 6.0 ), float( 1.0 / 3.0 ), float( 1.0 / 3.0 ), float( 1.0 / 6.0 ) };

    for ( int ch = halo; ch >= 0; --ch ) {
        PHOENIX::DSL::SummationOptions opts;
        opts.weights.assign( weights, weights + 4 );
        opts.mode = PHOENIX::DSL::SummationMode::SumToInput;
        const PHOENIX::DSL::SummationSpec spec = PHOENIX::DSL::emitSummationSource( opts );

        PHOENIX::DSL::EmitConfig cfg;
        cfg.kernel_name = "sum_ch" + std::to_string( ch );
        cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
        cfg.geometry = { n, n, halo, ch, row_offset };
        cfg.bake_set = spec.baked_weights;
        const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( spec.source, cfg );
        CompiledKernel ck = compileKernel( dev, k, cfg.kernel_name );

        PHOENIX::DSL::DslKernel ref_meta;
        ref_meta.entry_name = "ref_sum";
        ref_meta.source = kRefSumCu;
        CompiledKernel ref = compileKernel( dev, ref_meta, "ref_sum_ch" + std::to_string( ch ), /*already_cuda=*/true );

        std::srand( 4242 + ch );
        std::vector<C2> hk( 4 * padded ), hin( padded );
        for ( C2& c : hk ) { c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f; c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f; }
        for ( C2& c : hin ) { c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f; c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f; }

        void* k_dev = nullptr; void* in_dev = nullptr; void* out_dsl = nullptr; void* out_ref = nullptr;
        cudaCheck( cudaMalloc( &k_dev, 4 * padded * sizeof( C2 ) ), "malloc k" );
        cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
        cudaCheck( cudaMalloc( &out_dsl, padded * sizeof( C2 ) ), "malloc out dsl" );
        cudaCheck( cudaMalloc( &out_ref, padded * sizeof( C2 ) ), "malloc out ref" );
        cudaCheck( cudaMemset( out_dsl, 0x5A, padded * sizeof( C2 ) ), "poison out dsl" );
        cudaCheck( cudaMemset( out_ref, 0x3C, padded * sizeof( C2 ) ), "poison out ref" );
        cudaCheck( cudaMemcpy( k_dev, hk.data(), 4 * padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy k" );
        cudaCheck( cudaMemcpy( in_dev, hin.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );

        std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
        std::vector<std::uint8_t> bytes( sizeof( float ) );
        std::memcpy( bytes.data(), &dt, sizeof( float ) );
        args[PHOENIX::DSL::VectorType::Float32] = std::move( bytes );

        OwnedArgVectors owned;
        auto plan = makeLaunchPlan( k, { { "k", k_dev }, { "in", in_dev }, { "out", out_dsl } }, padded, args, owned );
        const int grid = ( ( n + 2 * ch ) * ( n + 2 * ch ) + 255 ) / 256;
        launch( ck.module, ck.entry.c_str(), grid, plan.pointers() );

        std::vector<void*> ref_ptrs;
        int i_dummy = 0;
        int geom[5] = { n, n, halo, ch, row_offset };
        float dtf = dt, wf[4];
        std::memcpy( wf, kWeights, sizeof( wf ) );
        SlangBuffer sbin{ in_dev, padded }, sbk{ k_dev, 4 * padded }, sbout{ out_ref, padded };
        ref_ptrs = { &i_dummy, &geom[0], &geom[1], &geom[2], &geom[3], &geom[4], &sbin, &sbk, &sbout,
                     &dtf, &wf[0], &wf[1], &wf[2], &wf[3] };
        launch( ref.module, "ref_sum", grid, ref_ptrs.data() );

        cudaCheck( cudaDeviceSynchronize(), "sync sum per-ch" );
        std::vector<C2> hd( padded ), hr( padded );
        cudaCheck( cudaMemcpy( hd.data(), out_dsl, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull dsl" );
        cudaCheck( cudaMemcpy( hr.data(), out_ref, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull ref" );

        double max_rel = 0.0;
        for ( int r = 0; r < n; ++r )
            for ( int c = 0; c < n; ++c ) {
                const size_t idx = size_t( row_offset ) * ( r + halo ) + halo + c;
                const double den = std::max( { std::abs( (double)hr[idx].re ), std::abs( (double)hr[idx].im ), 1e-30 } );
                const double rel = std::max( std::abs( (double)hd[idx].re - (double)hr[idx].re ) / den,
                                             std::abs( (double)hd[idx].im - (double)hr[idx].im ) / den );
                max_rel = std::max( max_rel, rel );
            }
        std::printf( "  sum ch=%d : maxRel %.3e\n", ch, max_rel );
        CHECK( max_rel <= kAotUlpTol, ( "summation matches AOT reference within tolerance at ch=" + std::to_string( ch ) ).c_str() );

        cudaFree( k_dev ); cudaFree( in_dev ); cudaFree( out_dsl ); cudaFree( out_ref );
    }
}

// Regression guard: the summation emitter maps weight n to K stage n
// POSITIONALLY, so a caller that wants a later stage pads with leading zeros.
// Here: weights {0, 0.5} must produce `in + dt*0.5*K1`, reading stage 1 and NOT stage 0.
static void roundTripSummationStageOffset( const Device& dev, int n ) {
    std::printf( "-- device: summation stage selection via leading zeros --\n" );
    const int halo = 1;
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const double weights[2] = { 0.0, 0.5 };
    const float dt = 0.001f;

    PHOENIX::DSL::SummationOptions opts;
    opts.weights.assign( weights, weights + 2 );
    opts.mode = PHOENIX::DSL::SummationMode::SumToInput;
    const PHOENIX::DSL::SummationSpec spec = PHOENIX::DSL::emitSummationSource( opts );

    // The zero weight must not survive into the emitted body at all -- that is what
    // makes the leading-zero convention free rather than an extra global load.
    CHECK( spec.source.body.find( "0 * stage_stride" ) == std::string::npos,
           "zero weight is skipped: stage 0 is not loaded" );
    CHECK( spec.source.body.find( "1 * stage_stride" ) != std::string::npos,
           "non-zero weight 1 loads stage 1" );

    PHOENIX::DSL::EmitConfig cfg;
    cfg.kernel_name = "sum_stage_offset";
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    cfg.geometry = { n, n, halo, 0, row_offset };
    cfg.bake_set = spec.baked_weights;
    const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( spec.source, cfg );
    CompiledKernel ck = compileKernel( dev, k, cfg.kernel_name );

    // K0 is poisoned with a value that would wreck the result if it were read.
    std::srand( 9001 );
    std::vector<C2> hk( 2 * padded ), hin( padded );
    for ( size_t j = 0; j < padded; ++j ) hk[j] = C2{ 1e6f, -1e6f };
    for ( size_t j = padded; j < hk.size(); ++j ) {
        hk[j].re = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
        hk[j].im = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
    }
    for ( C2& c : hin ) { c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f; c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f; }

    void* k_dev = nullptr; void* in_dev = nullptr; void* out_dev = nullptr;
    cudaCheck( cudaMalloc( &k_dev, 2 * padded * sizeof( C2 ) ), "malloc k" );
    cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
    cudaCheck( cudaMalloc( &out_dev, padded * sizeof( C2 ) ), "malloc out" );
    cudaCheck( cudaMemset( out_dev, 0x5A, padded * sizeof( C2 ) ), "poison out" );
    cudaCheck( cudaMemcpy( k_dev, hk.data(), 2 * padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy k" );
    cudaCheck( cudaMemcpy( in_dev, hin.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );

    std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
    std::vector<std::uint8_t> bytes( sizeof( float ) );
    std::memcpy( bytes.data(), &dt, sizeof( float ) );
    args[PHOENIX::DSL::VectorType::Float32] = std::move( bytes );

    OwnedArgVectors owned;
    auto plan = makeLaunchPlan( k, { { "k", k_dev }, { "in", in_dev }, { "out", out_dev } }, padded, args, owned );
    launch( ck.module, ck.entry.c_str(), ( n * n + 255 ) / 256, plan.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync stage offset" );

    std::vector<C2> hd( padded );
    cudaCheck( cudaMemcpy( hd.data(), out_dev, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull out" );

    double max_rel = 0.0;
    for ( int r = 0; r < n; ++r )
        for ( int c = 0; c < n; ++c ) {
            const size_t idx = size_t( row_offset ) * ( r + halo ) + halo + c;
            const double want_re = (double)hin[idx].re + (double)dt * 0.5 * (double)hk[padded + idx].re;
            const double want_im = (double)hin[idx].im + (double)dt * 0.5 * (double)hk[padded + idx].im;
            const double den = std::max( { std::abs( want_re ), std::abs( want_im ), 1e-30 } );
            max_rel = std::max( max_rel, std::max( std::abs( (double)hd[idx].re - want_re ) / den,
                                                   std::abs( (double)hd[idx].im - want_im ) / den ) );
        }
    std::printf( "  stage-offset maxRel %.3e\n", max_rel );
    CHECK( max_rel <= kAotUlpTol, "weights {0, 0.5} sum K stage 1, not stage 0" );

    cudaFree( k_dev ); cudaFree( in_dev ); cudaFree( out_dev );
}

static void roundTripSummation( const Device& dev, int n ) {
    std::printf( "-- device: summation round-trip (RK4 tableau, N=%d) --\n", n );
    const int halo = 1;
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const int grid = ( n * n + 255 ) / 256;

    const double weights[4] = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };

    struct Case {
        const char* tag;
        PHOENIX::DSL::PrecisionCeiling ceiling;
        bool complex_dt;
        double tol;
        PHOENIX::DSL::SummationMode mode;
    };
    const Case cases[] = {
        { "sum_fp32", PHOENIX::DSL::PrecisionCeiling::FP32, false, 1e-5, PHOENIX::DSL::SummationMode::SumToInput },
        { "sum_fp64", PHOENIX::DSL::PrecisionCeiling::FP64, false, 1e-13, PHOENIX::DSL::SummationMode::SumToInput },
        { "sum_cdt", PHOENIX::DSL::PrecisionCeiling::FP32, true, 1e-5, PHOENIX::DSL::SummationMode::SumToInput },
        { "err_fp32", PHOENIX::DSL::PrecisionCeiling::FP32, false, 1e-4, PHOENIX::DSL::SummationMode::Error },
    };

    for ( const auto& tc : cases ) {
        const bool is_error = tc.mode == PHOENIX::DSL::SummationMode::Error;
        PHOENIX::DSL::SummationOptions opts;
        opts.weights.assign( weights, weights + 4 );
        opts.mode = tc.mode;
        opts.complex_dt = tc.complex_dt;
        opts.buffer_types = { PHOENIX::DSL::VectorType::Complex32, PHOENIX::DSL::VectorType::Complex64 };
        const PHOENIX::DSL::SummationSpec spec = PHOENIX::DSL::emitSummationSource( opts );

        PHOENIX::DSL::EmitConfig cfg;
        cfg.kernel_name = "sum_to_input";
        cfg.ceiling = tc.ceiling;
        cfg.geometry = { n, n, halo, 0, row_offset };
        cfg.bake_set = spec.baked_weights;
        const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( spec.source, cfg );
        CompiledKernel ck = compileKernel( dev, k, tc.tag  );

        const bool is64 = tc.ceiling == PHOENIX::DSL::PrecisionCeiling::FP64;
        const size_t elem = is64 ? sizeof( D2 ) : sizeof( C2 );
        const size_t real_elem = is64 ? sizeof( double ) : sizeof( float );
        const double dt = 0.001;

        // Deterministic host data (interleaved re/im pairs; mirrors C2/D2 layout).
        std::vector<double> hk_re( 4 * padded ), hk_im( 4 * padded ), hin_re( padded ), hin_im( padded );
        std::srand( 4321 );
        for ( size_t s = 0; s < 4; ++s )
            for ( size_t i = 0; i < padded; ++i ) {
                hk_re[s * padded + i] = double( std::rand() % 10001 ) / 5000.0 - 1.0;
                hk_im[s * padded + i] = double( std::rand() % 10001 ) / 5000.0 - 1.0;
            }
        for ( size_t i = 0; i < padded; ++i ) {
            hin_re[i] = double( std::rand() % 10001 ) / 5000.0 - 1.0;
            hin_im[i] = double( std::rand() % 10001 ) / 5000.0 - 1.0;
        }

        // Pack to the device element width.
        auto pack = [&]( std::vector<std::uint8_t>& bytes, double re, double im ) {
            if ( is64 ) {
                D2 d{ re, im };
                bytes.insert( bytes.end(), reinterpret_cast<std::uint8_t*>( &d ), reinterpret_cast<std::uint8_t*>( &d ) + sizeof( D2 ) );
            } else {
                C2 c{ float( re ), float( im ) };
                bytes.insert( bytes.end(), reinterpret_cast<std::uint8_t*>( &c ), reinterpret_cast<std::uint8_t*>( &c ) + sizeof( C2 ) );
            }
        };
        std::vector<std::uint8_t> hk_bytes, hin_bytes;
        for ( size_t s = 0; s < 4; ++s )
            for ( size_t i = 0; i < padded; ++i ) pack( hk_bytes, hk_re[s * padded + i], hk_im[s * padded + i] );
        for ( size_t i = 0; i < padded; ++i ) pack( hin_bytes, hin_re[i], hin_im[i] );

        void* k_dev = nullptr;
        void* in_dev = nullptr;
        void* out_dev = nullptr;
        cudaCheck( cudaMalloc( &k_dev, 4 * padded * elem ), "malloc k" );
        cudaCheck( cudaMemcpy( k_dev, hk_bytes.data(), hk_bytes.size(), cudaMemcpyHostToDevice ), "copy k" );
        std::map<std::string, void*> matrix_ptrs = { { "k", k_dev } };
        if ( is_error ) {
            // Error mode writes a real rk_error buffer: |dt*sum|^2.
            cudaCheck( cudaMalloc( &out_dev, padded * real_elem ), "malloc err" );
            matrix_ptrs.emplace( "rk_error", out_dev );
        } else {
            cudaCheck( cudaMalloc( &in_dev, padded * elem ), "malloc in" );
            cudaCheck( cudaMalloc( &out_dev, padded * elem ), "malloc out" );
            cudaCheck( cudaMemcpy( in_dev, hin_bytes.data(), hin_bytes.size(), cudaMemcpyHostToDevice ), "copy in" );
            matrix_ptrs.emplace( "in", in_dev );
            matrix_ptrs.emplace( "out", out_dev );
        }

        // Arguments: dt in the float32/float64 vector.
        std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
        {
            std::vector<std::uint8_t> bytes( is64 ? 8 : 4 );
            if ( is64 ) std::memcpy( bytes.data(), &dt, 8 );
            else { const float dtf = float( dt ); std::memcpy( bytes.data(), &dtf, 4 ); }
            args[is64 ? PHOENIX::DSL::VectorType::Float64 : PHOENIX::DSL::VectorType::Float32] = std::move( bytes );
        }
        OwnedArgVectors owned;
        auto plan = makeLaunchPlan( k, matrix_ptrs, padded, args, owned );
        launch( ck.module, ck.entry.c_str(), grid, plan.pointers() );
        cudaCheck( cudaDeviceSynchronize(), "sync summation" );

        std::vector<std::uint8_t> hout( is_error ? padded * real_elem : padded * elem );
        cudaCheck( cudaMemcpy( hout.data(), out_dev, hout.size(), cudaMemcpyDeviceToHost ), "pull out" );

        // Host reference (double math), compared per interior cell.
        double max_rel = 0.0;
        for ( int r = 0; r < n; ++r )
            for ( int c = 0; c < n; ++c ) {
                const size_t idx = size_t( row_offset ) * ( r + 1 ) + 1 + c;
                double res_re = 0.0, res_im = 0.0;
                for ( int s = 0; s < 4; ++s ) {
                    res_re += weights[s] * hk_re[size_t( s ) * padded + idx];
                    res_im += weights[s] * hk_im[size_t( s ) * padded + idx];
                }
                double ref = 0.0;
                if ( is_error ) {
                    ref = dt * dt * ( res_re * res_re + res_im * res_im ); // |dt * sum|^2
                } else {
                    double ore = hin_re[idx], oim = hin_im[idx];
                    if ( tc.complex_dt ) {
                        ore += dt * res_im; // -i * (dt * res)
                        oim -= dt * res_re;
                    } else {
                        ore += dt * res_re;
                        oim += dt * res_im;
                    }
                    double dre = 0.0, dim = 0.0;
                    const std::uint8_t* p = hout.data() + idx * elem;
                    if ( is64 ) {
                        D2 d; std::memcpy( &d, p, sizeof( D2 ) );
                        dre = d.re; dim = d.im;
                    } else {
                        C2 c2; std::memcpy( &c2, p, sizeof( C2 ) );
                        dre = c2.re; dim = c2.im;
                    }
                    const double den = std::max( { std::abs( ore ), std::abs( oim ), 1e-30 } );
                    max_rel = std::max( { max_rel, std::abs( dre - ore ) / den, std::abs( dim - oim ) / den } );
                    continue;
                }
                double got = 0.0;
                const std::uint8_t* p = hout.data() + idx * real_elem;
                if ( is64 ) std::memcpy( &got, p, sizeof( double ) );
                else { float f; std::memcpy( &f, p, sizeof( float ) ); got = f; }
                const double den = std::max( std::abs( ref ), 1e-30 );
                max_rel = std::max( max_rel, std::abs( got - ref ) / den );
            }

        std::printf( "  %-10s vs host reference: maxRel %.3e (tol %.1e)\n", tc.tag, max_rel, tc.tol );
        CHECK( max_rel < tc.tol, tc.tag );

        cudaFree( k_dev );
        cudaFree( in_dev );
        cudaFree( out_dev );
    }
}

// Multi-element summation: the vectorized kernel must visit every domain
// element exactly once and produce the host reference. Both the loop and the
// index mapping are what is under test here.
static void roundTripSummationVectorized( const Device& dev, int n ) {
    std::printf( "-- device: vectorized summation (EPT=%d) --\n", PHOENIX::DSL::kSummationElementsPerThread );
    const int halo = 1;
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const double weights[4] = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
    const float dt = 0.001f;

    PHOENIX::DSL::SummationOptions opts;
    opts.weights.assign( weights, weights + 4 );
    opts.mode = PHOENIX::DSL::SummationMode::SumToInput;
    opts.elements_per_thread = PHOENIX::DSL::kSummationElementsPerThread;
    const PHOENIX::DSL::SummationSpec spec = PHOENIX::DSL::emitSummationSource( opts );

    PHOENIX::DSL::EmitConfig cfg;
    cfg.kernel_name = "sum_vec";
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    cfg.geometry = { n, n, halo, 0, row_offset };
    cfg.bake_set = spec.baked_weights;
    cfg.elements_per_thread = opts.elements_per_thread;
    const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( spec.source, cfg );
    CHECK( k.source.find( "PHOENIX_EPT" ) != std::string::npos, "vectorized summation bakes EPT" );
    CompiledKernel ck = compileKernel( dev, k, cfg.kernel_name );

    std::srand( 5150 );
    std::vector<C2> hk( 4 * padded ), hin( padded );
    for ( C2& c : hk ) { c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f; c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f; }
    for ( C2& c : hin ) { c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f; c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f; }

    void* k_dev = nullptr; void* in_dev = nullptr; void* out_dev = nullptr;
    cudaCheck( cudaMalloc( &k_dev, 4 * padded * sizeof( C2 ) ), "malloc k" );
    cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
    cudaCheck( cudaMalloc( &out_dev, padded * sizeof( C2 ) ), "malloc out" );
    cudaCheck( cudaMemset( out_dev, 0x5A, padded * sizeof( C2 ) ), "poison out" );
    cudaCheck( cudaMemcpy( k_dev, hk.data(), 4 * padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy k" );
    cudaCheck( cudaMemcpy( in_dev, hin.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );

    std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
    std::vector<std::uint8_t> bytes( sizeof( float ) );
    std::memcpy( bytes.data(), &dt, sizeof( float ) );
    args[PHOENIX::DSL::VectorType::Float32] = std::move( bytes );

    OwnedArgVectors owned;
    auto plan = makeLaunchPlan( k, { { "k", k_dev }, { "in", in_dev }, { "out", out_dev } }, padded, args, owned );
    const int domain = n * n;
    const int ept = PHOENIX::DSL::kSummationElementsPerThread;
    const int threads = ( domain + ept - 1 ) / ept;
    const int grid = ( threads + 255 ) / 256;
    launch( ck.module, ck.entry.c_str(), grid, plan.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync vectorized sum" );

    std::vector<C2> hd( padded );
    cudaCheck( cudaMemcpy( hd.data(), out_dev, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull out" );

    double max_rel = 0.0;
    for ( int r = 0; r < n; ++r )
        for ( int c = 0; c < n; ++c ) {
            const size_t idx = size_t( row_offset ) * ( r + 1 ) + 1 + c;
            double rr = 0.0, ri = 0.0;
            for ( int s = 0; s < 4; ++s ) {
                rr += weights[s] * hk[size_t( s ) * padded + idx].re;
                ri += weights[s] * hk[size_t( s ) * padded + idx].im;
            }
            const double ore = (double)hin[idx].re + (double)dt * rr;
            const double oim = (double)hin[idx].im + (double)dt * ri;
            const double den = std::max( { std::abs( ore ), std::abs( oim ), 1e-30 } );
            max_rel = std::max( { max_rel, std::abs( (double)hd[idx].re - ore ) / den,
                                  std::abs( (double)hd[idx].im - oim ) / den } );
        }
    std::printf( "  vectorized sum maxRel %.3e\n", max_rel );
    CHECK( max_rel < 1e-5, "vectorized summation matches host reference (every element visited once)" );

    cudaFree( k_dev ); cudaFree( in_dev ); cudaFree( out_dev );
}

static void roundTripDatatypeSmoke( const Device& dev ) {
    std::printf( "-- device: datatype smoke (int64 + float16 scalars) --\n" );
    const int n = 8;
    const int halo = 1;
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const int grid = ( n * n + 255 ) / 256;

    const std::string dsl = readFile( std::string( PHOENIX_FIXTURES_DIR ) + "/datatype_smoke.dsl" );
    PHOENIX::DSL::EmitConfig cfg;
    cfg.kernel_name = "datatype_smoke";
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    cfg.geometry = { n, n, halo, 0, row_offset };
    const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( dsl, "datatype_smoke", cfg );
    CompiledKernel ck = compileKernel( dev, k, "datatype_smoke"  );

    void* out_dev = nullptr;
    cudaCheck( cudaMalloc( &out_dev, padded * sizeof( float ) ), "malloc out" );

    std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
    {
        const int64_t a = 7;
        std::vector<std::uint8_t> b64( sizeof( a ) );
        std::memcpy( b64.data(), &a, sizeof( a ) );
        args[PHOENIX::DSL::VectorType::Int64] = std::move( b64 );

        const std::uint16_t half_15 = 0x3E00; // 1.5h
        std::vector<std::uint8_t> bh( sizeof( half_15 ) );
        std::memcpy( bh.data(), &half_15, sizeof( half_15 ) );
        args[PHOENIX::DSL::VectorType::Float16] = std::move( bh );
    }
    OwnedArgVectors owned;
    auto plan = makeLaunchPlan( k, { { "out", out_dev } }, padded, args, owned );
    launch( ck.module, ck.entry.c_str(), grid, plan.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync smoke" );

    std::vector<float> hout( padded );
    cudaCheck( cudaMemcpy( hout.data(), out_dev, padded * sizeof( float ), cudaMemcpyDeviceToHost ), "pull out" );
    bool ok = true;
    for ( int r = 0; r < n && ok; ++r )
        for ( int c = 0; c < n && ok; ++c ) {
            const size_t idx = size_t( row_offset ) * ( r + 1 ) + 1 + c;
            if ( hout[idx] != 8.5f ) ok = false;
        }
    CHECK( ok, "int64+float16 arguments produce expected output" );

    cudaFree( out_dev );
}

// DeviceArguments device round-trip: real CUDA buffers behind the Buffer
// factory, DSL kernel reading params via index accesses (vector-loads).

// Minimal cudaMalloc-backed Buffer for the DeviceArguments device round-trip
// (the test cannot link the main binary's BufferCUDA).
class CudaTestBuffer : public PHOENIX::Buffer {
   public:
    CudaTestBuffer( size_t bytes, PHOENIX::BufferPersistence flags, const std::string& name )
        : bytes_( bytes ), flags_( flags ), name_( name ) {}

    ~CudaTestBuffer() override {
        freeDevice();
        freeHost();
    }

    void* devicePtr() override {
        if ( !dev_ && bytes_ ) cudaCheck( cudaMalloc( &dev_, bytes_ ), "cudaMalloc (DeviceArguments buffer)" );
        return dev_;
    }
    void* hostPtr() override {
        if ( !host_ && bytes_ ) host_ = std::malloc( bytes_ );
        return host_;
    }
    void get() override {
        if ( !bytes_ || !dev_ || !host_ ) return;
        cudaCheck( cudaMemcpy( host_, dev_, bytes_, cudaMemcpyDeviceToHost ), "cudaMemcpy D2H (DeviceArguments buffer)" );
    }
    void set() override {
        if ( !bytes_ || !host_ ) return;
        cudaCheck( cudaMemcpy( devicePtr(), host_, bytes_, cudaMemcpyHostToDevice ), "cudaMemcpy H2D (DeviceArguments buffer)" );
    }
    // On CUDA the device address is the device pointer value.
    PHOENIX::DeviceAddress deviceAddress() override { return reinterpret_cast<PHOENIX::DeviceAddress>( devicePtr() ); }
    void copyIn( size_t offset, size_t bytes, const void* src ) override {
        if ( !bytes ) return;
        cudaCheck( cudaMemcpy( static_cast<unsigned char*>( devicePtr() ) + offset, src, bytes, cudaMemcpyHostToDevice ),
                   "cudaMemcpy H2D (Buffer::copyIn)" );
    }
    void copyOut( size_t offset, size_t bytes, void* dst ) override {
        if ( !bytes || !dev_ ) return;
        cudaCheck( cudaMemcpy( dst, static_cast<const unsigned char*>( dev_ ) + offset, bytes, cudaMemcpyDeviceToHost ),
                   "cudaMemcpy D2H (Buffer::copyOut)" );
    }
    void zeroDevice() override {
        if ( !bytes_ || !dev_ ) return;
        cudaCheck( cudaMemset( dev_, 0, bytes_ ), "cudaMemset (Buffer::zeroDevice)" );
    }
    bool persistentHost() const override { return flags_ == PHOENIX::BufferPersistence::PersistentHost || flags_ == PHOENIX::BufferPersistence::PersistentBoth; }
    bool persistentDevice() const override { return flags_ == PHOENIX::BufferPersistence::PersistentDevice || flags_ == PHOENIX::BufferPersistence::PersistentBoth; }
    size_t sizeBytes() const override { return bytes_; }
    void freeDevice() override {
        if ( dev_ ) {
            cudaFree( dev_ );
            dev_ = nullptr;
        }
    }
    void freeHost() override {
        std::free( host_ );
        host_ = nullptr;
    }

   private:
    size_t bytes_;
    PHOENIX::BufferPersistence flags_;
    std::string name_;
    void* dev_ = nullptr;
    void* host_ = nullptr;
};

// True when `out` equals `in` with `re_shift` added to the real part and the
// imag unchanged, over the interior cells (kernels do not write the halo).
static bool matchesShifted( const std::vector<C2>& out, const std::vector<C2>& in,
                            int n, int row_offset, float re_shift ) {
    for ( int r = 1; r <= n; ++r )
        for ( int c = 1; c <= n; ++c ) {
            const size_t i = size_t( row_offset ) * r + c;
            if ( out[i].re != in[i].re + re_shift || out[i].im != in[i].im ) return false;
        }
    return true;
}

static void roundTripDeviceArguments( const Device& dev ) {
    std::printf( "-- device: DeviceArguments -> DSL kernel round-trip --\n" );
    const int n = 64;
    const int halo = 1;
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const int grid = ( n * n + 255 ) / 256;

    const std::string dsl = readFile( std::string( PHOENIX_FIXTURES_DIR ) + "/arguments.dsl" );
    CHECK( !dsl.empty(), "arguments.dsl readable" );

    const auto cudaFactory = []( size_t bytes, PHOENIX::BufferPersistence flags, const std::string& name ) {
        return std::make_unique<CudaTestBuffer>( bytes, flags, name );
    };

    // fp32 run: a, b on the float32 vector (indices 0, 1); scale on int32.
    PHOENIX::DeviceArguments params_fp32( cudaFactory );
    params_fp32.createParameter( "a", PHOENIX::DSL::VectorType::Float32, 1.0 );
    params_fp32.createParameter( "b", PHOENIX::DSL::VectorType::Float32, 2.0 );
    params_fp32.createParameter( "scale", PHOENIX::DSL::VectorType::Int32, 3 );
    params_fp32.syncToDevice();

    // fp64 run: same names, but `a` lives on the float64 vector (runtime
    // datatype flexibility) — b/scale on float32/int32 as before.
    PHOENIX::DeviceArguments params_fp64( cudaFactory );
    params_fp64.createParameter( "a", PHOENIX::DSL::VectorType::Float64, 1.5 );
    params_fp64.createParameter( "b", PHOENIX::DSL::VectorType::Float32, 2.0 );
    params_fp64.createParameter( "scale", PHOENIX::DSL::VectorType::Int32, 3 );
    params_fp64.syncToDevice();

    // Metadata: the parser maps a/b to the float vector at 0/1 (fp32 ceiling)
    // and scale to the int vector at 0 — name -> index through the full stack.
    PHOENIX::DSL::EmitConfig cfg;
    cfg.kernel_name = "arguments";
    cfg.geometry = { n, n, halo, 0, row_offset };
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    const PHOENIX::DSL::DslKernel k_fp32 = PHOENIX::DSL::emitKernel( dsl, "arguments", cfg );
    int a_idx = -1, b_idx = -1, scale_idx = -1;
    for ( const PHOENIX::DSL::Binding& b : k_fp32.bindings ) {
        if ( b.name == "a" ) a_idx = b.index;
        else if ( b.name == "b" ) b_idx = b.index;
        else if ( b.name == "scale" ) scale_idx = b.index;
    }
    CHECK( a_idx == 0 && b_idx == 1, "a/b on the float32 vector at 0/1" );
    CHECK( scale_idx == 0, "scale on the int32 vector at 0" );
    CHECK( k_fp32.used_vectors.size() == 2, "float32 + int32 vectors used" );
    CompiledKernel ck_fp32 = compileKernel( dev, k_fp32, "arguments_fp32" );

    PHOENIX::DSL::EmitConfig cfg64 = cfg;
    cfg64.ceiling = PHOENIX::DSL::PrecisionCeiling::FP64;
    const PHOENIX::DSL::DslKernel k_fp64 = PHOENIX::DSL::emitKernel( dsl, "arguments", cfg64 );
    CompiledKernel ck_fp64 = compileKernel( dev, k_fp64, "arguments_fp64" );

    void* in_dev = nullptr;
    void* out_dev = nullptr;
    cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
    cudaCheck( cudaMalloc( &out_dev, padded * sizeof( C2 ) ), "malloc out" );
    std::vector<C2> host_in( padded ), host_out( padded );
    std::srand( 2026 );
    for ( C2& c : host_in ) {
        c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
        c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
    }
    cudaCheck( cudaMemcpy( in_dev, host_in.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );

    const auto matrix_resolver = [&]( const std::string& name, SlangBuffer& out ) -> bool {
        if ( name != "in_wf" && name != "out_wf" ) return false;
        out = { name == "in_wf" ? in_dev : out_dev, padded };
        return true;
    };
    const auto vector_resolver = []( PHOENIX::DeviceArguments& params ) {
        return [&params]( PHOENIX::DSL::VectorType t, SlangBuffer& out ) -> bool {
            if ( params.count( t ) == 0 ) return false;
            out = { params.devicePtr( t ), params.count( t ) };
            return true;
        };
    };

    // fp32 kernel: out = in + (a + b + scale) = in + 6.0.
    auto plan_fp32 = PHOENIX::DSL::KernelArgList::make( k_fp32, matrix_resolver, vector_resolver( params_fp32 ) );
    launch( ck_fp32.module, ck_fp32.entry.c_str(), grid, plan_fp32.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync fp32" );
    cudaCheck( cudaMemcpy( host_out.data(), out_dev, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull fp32" );
    CHECK( matchesShifted( host_out, host_in, n, row_offset, 6.0f ), "fp32 kernel output matches host reference (a+b+scale)" );

    // fp64 kernel: same names but a on float64 -> out = in + 6.5.
    auto plan_fp64 = PHOENIX::DSL::KernelArgList::make( k_fp64, matrix_resolver, vector_resolver( params_fp64 ) );
    launch( ck_fp64.module, ck_fp64.entry.c_str(), grid, plan_fp64.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync fp64" );
    cudaCheck( cudaMemcpy( host_out.data(), out_dev, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull fp64" );
    CHECK( matchesShifted( host_out, host_in, n, row_offset, 6.5f ), "fp64 kernel output matches host reference (float64 param)" );

    // Live update: push new values, re-launch the SAME recorded-arg plan — the
    // kernel reads through pointer indirection, so no re-record is needed
    // (vector-loads). out = in + (1.0 + 2.5 + 10) = in + 13.5.
    params_fp32.setParameter( "b", 2.5 );
    params_fp32.setParameter( "scale", 10 );
    params_fp32.syncToDevice();
    CHECK( params_fp32.getParameter( "b" ) == 2.5 && params_fp32.getParameter( "scale" ) == 10.0, "host mirror updated" );
    float host_f32[2];
    cudaCheck( cudaMemcpy( host_f32, params_fp32.devicePtr( PHOENIX::DSL::VectorType::Float32 ), 2 * sizeof( float ), cudaMemcpyDeviceToHost ), "pull updated float32" );
    std::int32_t host_i32 = 0;
    cudaCheck( cudaMemcpy( &host_i32, params_fp32.devicePtr( PHOENIX::DSL::VectorType::Int32 ), sizeof( std::int32_t ), cudaMemcpyDeviceToHost ), "pull updated int32" );
    CHECK( host_f32[0] == 1.0f && host_f32[1] == 2.5f, "updated float32 bytes on device" );
    CHECK( host_i32 == 10, "updated int32 bytes on device" );
    launch( ck_fp32.module, ck_fp32.entry.c_str(), grid, plan_fp32.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync fp32 update" );
    cudaCheck( cudaMemcpy( host_out.data(), out_dev, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull fp32 update" );
    CHECK( matchesShifted( host_out, host_in, n, row_offset, 13.5f ), "updated params visible without re-record (live vector-loads)" );

    cudaFree( in_dev );
    cudaFree( out_dev );
}

// Every utility kernel must emit AND compile through the real pipeline
// (parser -> emitter -> slangc -> NVRTC). Hard checks: a failed compile is a
// failure. No device launch (the solver-side A/B lives in the smoke matrix +
// manual physics comparison).

static void emitCompileUtilityKernels( const Device& dev ) {
    std::printf( "-- device: utility-kernel emission + compile --\n" );
    const PHOENIX::DSL::PrecisionCeiling fp32 = PHOENIX::DSL::PrecisionCeiling::FP32;

    auto check = [&]( const std::string& name, const PHOENIX::DSL::EmitConfig& cfg ) {
        // `name` is the .dsl FILE; cfg.kernel_name is the instantiation. Since
        // the halo / extrema families merged their complex and real variants
        // into one file, several instantiations share a file — the label names
        // both so a failure still points at the right one.
        std::string label = "s16 " + name + " (" + cfg.kernel_name + ")";
        const std::string src = readFile( std::string( PHOENIX_KERNELS_DIR ) + "/" + name + ".dsl" );
        if ( src.empty() ) {
            CHECK( false, ( label + ".dsl readable" ).c_str() );
            return;
        }
        try {
            const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( src, name, cfg );
            (void)compileKernel( dev, k, "s16_" + name );
            CHECK( true, ( label + " emits + compiles" ).c_str() );
            // The emitted source must also reach SPIR-V — that is
            // what lets the Vulkan backend share the DSL bodies and the
            // skeleton with CUDA instead of forking them. The Vulkan TARGET
            // variant is emitted separately so a backend-specialized body is
            // checked in the branch Vulkan actually compiles.
            PHOENIX::DSL::EmitConfig vk = cfg;
            vk.target = PHOENIX::DSL::DslTarget::Vulkan;
            const PHOENIX::DSL::DslKernel kv = PHOENIX::DSL::emitKernel( src, name, vk );
            checkSpirV( dev, kv, label + " [vk]" );
        } catch ( const std::exception& e ) {
            std::string m = label + ": " + e.what();
            CHECK( false, m.c_str() );
        }
    };

    const PHOENIX::DSL::GridGeometry full = { 96, 96, 0, 0, 96 };
    const PHOENIX::DSL::GridGeometry linear = { 4096, 1, 0, 0, 4096 };
    const PHOENIX::DSL::GridGeometry halo_geom = { 4 * 8 * 2 * 2, 1, 0, 0, 4 * 8 * 2 * 2,
                                                   48, 48, 2, 2, 2 };
    const PHOENIX::DSL::GridGeometry scatter_geom = { 96, 96, 0, 0, 96, 48, 48, 2, 2, 2 };

    // FFT shift / mask (full-grid).
    check( "fft_mask", { .kernel_name = "fft_mask", .ceiling = fp32, .geometry = full } );
    check( "fft_shift", { .kernel_name = "fft_shift", .ceiling = fp32, .geometry = full } );

    // The halo family is ONE source per kernel; the element type comes from the
    // caller's `$T` alias, so both instantiations must still emit and compile.
    const std::map<std::string, std::string> halo_c = { { "$T", "complex64 | complex32" } };
    const std::map<std::string, std::string> halo_r = { { "$T", "float64 | float32 | float16" } };

    // Halo sync (whole-grid, both element types, both periodicity combos).
    check( "halo_sync",
           { .kernel_name = "halo_sync_complex", .ceiling = fp32, .geometry = halo_geom,
             .flag_defines = { { "PHOENIX_PERIODIC_X", "0" }, { "PHOENIX_PERIODIC_Y", "0" } },
             .type_aliases = halo_c } );
    check( "halo_sync",
           { .kernel_name = "halo_sync_real", .ceiling = fp32, .geometry = halo_geom,
             .flag_defines = { { "PHOENIX_PERIODIC_X", "1" }, { "PHOENIX_PERIODIC_Y", "1" } },
             .type_aliases = halo_r } );

    // Full grid <-> subgrid scatter/gather.
    check( "halo_to_subgrid", { .kernel_name = "halo_to_subgrid_complex", .ceiling = fp32, .geometry = scatter_geom, .type_aliases = halo_c } );
    check( "halo_to_subgrid", { .kernel_name = "halo_to_subgrid_real", .ceiling = fp32, .geometry = scatter_geom, .type_aliases = halo_r } );
    check( "halo_to_full", { .kernel_name = "halo_to_full_complex", .ceiling = fp32, .geometry = scatter_geom, .type_aliases = halo_c } );
    check( "halo_to_full", { .kernel_name = "halo_to_full_real", .ceiling = fp32, .geometry = scatter_geom, .type_aliases = halo_r } );
    // The 1x1 / halo-0 display matrices (fft_display_*) must also compile: the
    // subgrid-halo define is emitted as 0 (the body always references it).
    check( "halo_to_subgrid",
           { .kernel_name = "halo_to_subgrid_complex_h0", .ceiling = fp32, .geometry = { 96, 96, 0, 0, 96, 96, 96, 1, 1, 0 }, .type_aliases = halo_c } );
    check( "halo_to_full",
           { .kernel_name = "halo_to_full_complex_h0", .ceiling = fp32, .geometry = { 96, 96, 0, 0, 96, 96, 96, 1, 1, 0 }, .type_aliases = halo_c } );

    // Reductions (Linear shape, fixed 256 block).
    PHOENIX::DSL::EmitConfig reduce = { .kernel_name = "reduce_blocks_real", .ceiling = fp32, .geometry = linear, .block_size = 256, .kind = PHOENIX::DSL::SkeletonKind::Linear };
    check( "reduce_blocks_real", reduce );
    reduce.flag_defines = { { "PHOENIX_REDUCE_ABS2", "1" } };
    check( "reduce_blocks_real", reduce ); // abs2 flavor (flag path)
    reduce.flag_defines = { { "PHOENIX_REDUCE_ABS", "1" } };
    check( "reduce_blocks_real", reduce ); // |x| flavor (mean magnitude)
    reduce.flag_defines = { { "PHOENIX_REDUCE_ABS2", "1" } };
    check( "reduce_blocks_sum_complex", reduce );
    check( "reduce_blocks_abs2_complex", reduce );
    check( "reduce_blocks_abs_complex", reduce ); // sum of |z|
    PHOENIX::DSL::EmitConfig finish = { .kernel_name = "reduce_finish_real", .ceiling = fp32, .geometry = linear, .block_size = 256, .kind = PHOENIX::DSL::SkeletonKind::Linear };
    check( "reduce_finish_real", finish );
    check( "reduce_finish_complex", finish );
    // One source, two instantiations: `$T` is the field, `$P` the flat real
    // partials buffer (the complex variant deliberately omits float16 there).
    PHOENIX::DSL::EmitConfig extrema_blocks = finish;
    extrema_blocks.kernel_name = "reduce_extrema_blocks_real";
    extrema_blocks.type_aliases = { { "$T", "float64 | float32 | float16" },
                                    { "$P", "float64 | float32 | float16" } };
    check( "reduce_extrema_blocks", extrema_blocks );
    extrema_blocks.kernel_name = "reduce_extrema_blocks_complex";
    extrema_blocks.type_aliases = { { "$T", "complex64 | complex32" },
                                    { "$P", "float64 | float32" } };
    check( "reduce_extrema_blocks", extrema_blocks );
    // Pre-reduction map variants (1=Re, 2=Im, 3=|x|) for both element families.
    for ( int m = 1; m <= 3; ++m ) {
        auto ec = extrema_blocks;
        ec.kernel_name = "reduce_extrema_blocks_complex_map" + std::to_string( m );
        ec.flag_defines = { { "PHOENIX_REDUCE_MAP", std::to_string( m ) } };
        check( "reduce_extrema_blocks", ec );
    }
    {
        auto er = extrema_blocks;
        er.kernel_name = "reduce_extrema_blocks_real_map1";
        er.type_aliases = { { "$T", "float64 | float32 | float16" },
                            { "$P", "float64 | float32 | float16" } };
        er.flag_defines = { { "PHOENIX_REDUCE_MAP", "1" } };
        check( "reduce_extrema_blocks", er );
    }
    PHOENIX::DSL::EmitConfig extrema_finish = finish;
    extrema_finish.bake_set = { { "lo_init", "3.4028234663852886e+38" }, { "hi_init", "-3.4028234663852886e+38" } };
    check( "reduce_extrema_finish", extrema_finish );

    // Fused stats reduction (E1 D-E1-3): one pass-1 kernel emits the 7-channel
    // partials, one pass-2 kernel folds them. Both element families (the partial
    // type is `$P`: a complex field never offers float16 there).
    PHOENIX::DSL::EmitConfig stats_blocks = finish;
    stats_blocks.flag_defines = { { "PHOENIX_REDUCE_STRIDED", "0" } };
    stats_blocks.kernel_name = "reduce_stats_blocks_complex";
    stats_blocks.type_aliases = { { "$T", "complex64 | complex32" }, { "$P", "float64 | float32" } };
    check( "reduce_stats_blocks", stats_blocks );
    stats_blocks.kernel_name = "reduce_stats_blocks_real";
    stats_blocks.type_aliases = { { "$T", "float64 | float32 | float16" }, { "$P", "float64 | float32 | float16" } };
    check( "reduce_stats_blocks", stats_blocks );
    PHOENIX::DSL::EmitConfig stats_finish = finish;
    stats_finish.bake_set = { { "lo_init", "3.4028234663852886e+38" }, { "hi_init", "-3.4028234663852886e+38" } };
    stats_finish.kernel_name = "reduce_stats_finish_complex";
    stats_finish.type_aliases = { { "$P", "float64 | float32" } };
    check( "reduce_stats_finish", stats_finish );
    stats_finish.kernel_name = "reduce_stats_finish_real";
    stats_finish.type_aliases = { { "$P", "float64 | float32 | float16" } };
    check( "reduce_stats_finish", stats_finish );

    // Gather: compact region/point/line extraction from a full-grid buffer.
    {
        PHOENIX::DSL::EmitConfig g = { .kernel_name = "gather_region", .ceiling = fp32, .geometry = linear,
                                       .block_size = 256, .kind = PHOENIX::DSL::SkeletonKind::Linear };
        g.type_aliases = { { "$T", "complex64 | complex32" } };
        g.bake_set = { { "out_w", "4" }, { "full_w", "8" }, { "x0", "1" }, { "y0", "0" }, { "sx", "2" }, { "sy", "1" } };
        check( "gather_region", g );
        g.kernel_name = "gather_region_real";
        g.type_aliases = { { "$T", "float64 | float32 | float16" } };
        check( "gather_region", g );
    }

    // Philox RNG + noise kernels (full-grid over the buffer).
    check( "rng_gaussian", { .kernel_name = "rng_gaussian", .ceiling = fp32, .geometry = linear } );
    check( "rng_uniform", { .kernel_name = "rng_uniform", .ceiling = fp32, .geometry = linear } );
    PHOENIX::DSL::EmitConfig conv = { .kernel_name = "noise_convolve", .ceiling = fp32, .geometry = linear };
    conv.flag_defines = { { "PHOENIX_CONVOLVE_AXIS", "0" } };
    check( "noise_convolve", conv );
    conv.flag_defines = { { "PHOENIX_CONVOLVE_AXIS", "1" } };
    check( "noise_convolve", conv );
    check( "noise_scale", { .kernel_name = "noise_scale", .ceiling = fp32, .geometry = linear } );

    // fp16 matrix buffer: a real buffer declared float64|float32|float16 resolves
    // to float16 under an fp16 ceiling (host fp64 -> fp16 demotion path) and the
    // StructuredBuffer<half> body emits + NVRTC-compiles (the scalar-level half
    // path is proven by datatype_smoke; this covers the matrix-buffer element).
    {
        std::string label = "s18 fp16 matrix buffer";
        const std::string src = readFile( std::string( PHOENIX_FIXTURES_DIR ) + "/fp16_matrix.dsl" );
        try {
            PHOENIX::DSL::EmitConfig cfg = { .kernel_name = "fp16_matrix",
                                             .ceiling = PHOENIX::DSL::PrecisionCeiling::FP16,
                                             .geometry = full };
            const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( src, "fp16_matrix", cfg );
            CHECK( k.source.find( "StructuredBuffer<half>" ) != std::string::npos,
                   ( label + ": matrix resolves to half" ).c_str() );
            (void)compileKernel( dev, k, "s18_fp16_matrix" );
            CHECK( true, ( label + " emits + compiles" ).c_str() );
        } catch ( const std::exception& e ) {
            CHECK( false, ( label + ": " + e.what() ).c_str() );
        }
    }

    // fp16 full physics body: the real GP computations (reservoir + pump) with a
    // half-precision pump/potential buffer must emit + compile through the real
    // pipeline. The bodies come from the embedded system documents, so this also
    // gates the production path (gpscalar = scalar, gptetm = TE/TM twins).
    {
        using namespace PHOENIX::System;
        const ScalarCatalog& cat = solverScalarCatalog();
        struct Fp16System {
            const char* name;
            const char* text;
        };
        const Fp16System fp16_systems[] = {
            { "gpscalar", kSystemSource_gpscalar },
            { "gptetm", kSystemSource_gptetm },
        };
        for ( const Fp16System& sys : fp16_systems ) {
            const std::string label = std::string( "s18 " ) + sys.name + " fp16";
            try {
                const SystemParseResult r = parseSystemSource( sys.text, sys.name );
                CHECK( r.ok(), ( label + ": system parses" ).c_str() );
                if ( !r.ok() ) continue;
                const KernelBlock* block = r.document.kernel( KernelKind::Compute );
                CHECK( block != nullptr, ( label + ": has a compute block" ).c_str() );
                if ( !block ) continue;
                const PHOENIX::DSL::DslSource src = dslSourceFromKernelBlock( r.document, *block, cat );
                PHOENIX::DSL::EmitConfig cfg = { .kernel_name = std::string( sys.name ) + "_fp16",
                                                 .ceiling = PHOENIX::DSL::PrecisionCeiling::FP16,
                                                 .geometry = { 96, 96, 1, 0, 98 } };
                cfg.flag_defines = { { "PHOENIX_USE_RESERVOIR", "1" }, { "PHOENIX_USE_PUMP", "1" } };
                const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( src, cfg );
                CHECK( k.source.find( "StructuredBuffer<half>" ) != std::string::npos,
                       ( label + ": pump resolves to half" ).c_str() );
                (void)compileKernel( dev, k, "s18_" + std::string( sys.name ) + "_fp16" );
                CHECK( true, ( label + " emits + compiles" ).c_str() );
            } catch ( const std::exception& e ) {
                CHECK( false, ( label + ": " + e.what() ).c_str() );
            }
        }
    }
}

// Halo family A/B: the DSL halo_sync / halo_to_subgrid / halo_to_full kernels
// vs host references implementing the AOT semantics (kernel_halo.cuh) exactly —
// pure data movement, so the comparison is bit-exact. Covers a 2x3 subgrid layout
// with non-periodic and periodic boundaries.

static bool sameC2( const C2& a, const C2& b ) {
    return a.re == b.re && a.im == b.im;
}

// Port of Solver::initializeHaloMap (row-span form: dir/src_off/dst_off/len) —
// must stay in sync with buildHaloMap; the DSL kernel reads this map unchanged.
static std::vector<int> buildHaloMapHost( int subgrid_cols, int subgrid_rows, int halo ) {
    std::vector<int> map;
    const int width = subgrid_cols + 2 * halo;
    for ( int dr = -1; dr <= 1; ++dr ) {
        for ( int dc = -1; dc <= 1; ++dc ) {
            if ( dc == 0 && dr == 0 ) continue;
            const auto d = []( int a, int b ) { return a == b ? 1 : 0; };
            const int fr0 = d( -1, dr ) * subgrid_rows + ( 1 - d( -1, dr ) ) * halo;
            const int fr1 = ( d( 0, dr ) + d( -1, dr ) ) * subgrid_rows + halo + d( dr, 1 ) * halo;
            const int fc0 = d( -1, dc ) * subgrid_cols + ( 1 - d( -1, dc ) ) * halo;
            const int fc1 = ( d( 0, dc ) + d( -1, dc ) ) * subgrid_cols + halo + d( dc, 1 ) * halo;
            const int tr0 = d( 1, dr ) * subgrid_rows + ( 1 - d( -1, dr ) ) * halo;
            const int tc0 = d( 1, dc ) * subgrid_cols + ( 1 - d( -1, dc ) ) * halo;
            const int dir = ( dr + 1 ) * 3 + ( dc + 1 );
            const int len = fc1 - fc0;
            for ( int i = 0; i < fr1 - fr0; ++i ) {
                map.push_back( dir );
                map.push_back( ( fr0 + i ) * width + fc0 ); // src_off
                map.push_back( ( tr0 + i ) * width + tc0 ); // dst_off
                map.push_back( len );
            }
        }
    }
    return map;
}

// ---- Host references (exact AOT kernel semantics) ----

// full_grid_to_halo_grid: full grid -> subgrid interiors.
static void refFullGridToHalos( const std::vector<C2>& full, std::vector<std::vector<C2>>& subgrids,
                                int full_cols, int full_rows, int subgrids_columns, int subgrids_rows,
                                int subgrid_cols, int subgrid_rows, int halo ) {
    const int W = subgrid_cols + 2 * halo;
    for ( int i = 0; i < full_cols * full_rows; ++i ) {
        const int r = i / full_cols;
        const int c = i % full_cols;
        const int R = r / subgrid_rows;
        const int C = c / subgrid_cols;
        const int sg = R * subgrids_columns + C;
        const int rs = halo + r % subgrid_rows;
        const int cs = halo + c % subgrid_cols;
        subgrids[sg][rs * W + cs] = full[i];
    }
}

// synchronize_halos: cross-subgrid halo copy (uint32-wrapped neighbour index),
// span form (dir/src_off/dst_off/len).
static void refSyncHalos( std::vector<std::vector<C2>>& subgrids, const std::vector<int>& map,
                          int subgrids_columns, int subgrids_rows, int subgrid_cols, int subgrid_rows,
                          int halo, bool periodic_x, bool periodic_y ) {
    const int halo_num = (int)map.size() / 4;
    for ( int sg = 0; sg < subgrids_rows * subgrids_columns; ++sg ) {
        const int R = sg / subgrids_columns;
        const int C = sg % subgrids_columns;
        for ( int e = 0; e < halo_num; ++e ) {
            const int s = e * 4;
            const int dir = map[s];
            const int src_off = map[s + 1], dst_off = map[s + 2], len = map[s + 3];
            const int dr = dir / 3 - 1;
            const int dc = dir % 3 - 1;
            if ( ( !periodic_x && ( C + dc < 0 || C + dc >= subgrids_columns ) ) ||
                 ( !periodic_y && ( R + dr < 0 || R + dr >= subgrids_rows ) ) ) {
                for ( int k = 0; k < len; ++k ) subgrids[sg][dst_off + k] = C2{ 0.0f, 0.0f };
            } else {
                const unsigned int r_new = (unsigned int)( R + dr ) % (unsigned int)subgrids_rows;
                const unsigned int c_new = (unsigned int)( C + dc ) % (unsigned int)subgrids_columns;
                for ( int k = 0; k < len; ++k )
                    subgrids[sg][dst_off + k] = subgrids[r_new * subgrids_columns + c_new][src_off + k];
            }
        }
    }
}

// halo_grid_to_full_grid: subgrid interiors -> full grid.
static void refHaloGridToFull( const std::vector<std::vector<C2>>& subgrids, std::vector<C2>& full,
                               int full_cols, int full_rows, int subgrids_columns, int subgrids_rows,
                               int subgrid_cols, int subgrid_rows, int halo ) {
    const int W = subgrid_cols + 2 * halo;
    for ( int i = 0; i < full_cols * full_rows; ++i ) {
        const int r = i / full_cols;
        const int c = i % full_cols;
        const int R = r / subgrid_rows;
        const int C = c / subgrid_cols;
        const int sg = R * subgrids_columns + C;
        const int rs = halo + r % subgrid_rows;
        const int cs = halo + c % subgrid_cols;
        full[i] = subgrids[sg][rs * W + cs];
    }
}

// Device: the strided (interior-only) reduce must skip the halo padding, so its
// result equals the host sum over the subgrid interior only. Halos are filled
// with huge garbage, so a halo-inclusive kernel would fail loudly.
static void roundTripStridedReduce( const Device& dev ) {
    std::printf( "-- device: strided interior reduce (excludes halo) --\n" );
    const int subgrid_cols = 4, subgrid_rows = 4, halo = 1;
    const int W = subgrid_cols + 2 * halo;             // 6
    const int padded = W * ( subgrid_rows + 2 * halo ); // 36
    const int count = subgrid_rows * subgrid_cols;      // 16
    const int block = 256;
    const int num_blocks = ( count + block - 1 ) / block; // 1

    std::vector<C2> host( padded );
    for ( int i = 0; i < padded; ++i ) host[i] = C2{ 1e6f, -1e6f };
    double expect = 0.0;
    for ( int r = 0; r < subgrid_rows; ++r )
        for ( int c = 0; c < subgrid_cols; ++c ) {
            const float v = float( r * subgrid_cols + c + 1 );
            host[( halo + r ) * W + ( halo + c )] = C2{ v, -0.5f * v };
            expect += double( v ) * v + double( 0.5f * v ) * ( 0.5f * v );
        }

    PHOENIX::DSL::EmitConfig cfg;
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    cfg.kind = PHOENIX::DSL::SkeletonKind::Linear;
    cfg.block_size = block;
    cfg.geometry = { count, 1, 0, 0, count };
    cfg.flag_defines = { { "PHOENIX_REDUCE_STRIDED", "1" },
                         { "PHOENIX_REDUCE_COLS", std::to_string( subgrid_cols ) },
                         { "PHOENIX_REDUCE_STRIDE", std::to_string( W ) } };
    cfg.kernel_name = "reduce_blocks_abs2_complex";
    const PHOENIX::DSL::DslKernel kBlocks = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/reduce_blocks_abs2_complex.dsl" ), "reduce_blocks_abs2_complex", cfg );

    PHOENIX::DSL::EmitConfig fcfg;
    fcfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    fcfg.kind = PHOENIX::DSL::SkeletonKind::Linear;
    fcfg.block_size = block;
    fcfg.geometry = { num_blocks, 1, 0, 0, num_blocks };
    fcfg.kernel_name = "reduce_finish_real";
    const PHOENIX::DSL::DslKernel kFinish = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/reduce_finish_real.dsl" ), "reduce_finish_real", fcfg );

    CompiledKernel ckBlocks = compileKernel( dev, kBlocks, "s19_reduce_blocks_strided" );
    CompiledKernel ckFinish = compileKernel( dev, kFinish, "s19_reduce_finish_strided" );

    void* data_dev = nullptr;
    void* part_dev = nullptr;
    cudaCheck( cudaMalloc( &data_dev, padded * sizeof( C2 ) ), "malloc reduce data" );
    cudaCheck( cudaMalloc( &part_dev, num_blocks * sizeof( float ) ), "malloc reduce partials" );
    cudaCheck( cudaMemcpy( data_dev, host.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy reduce data" );

    // The kernel indexes from the interior origin: pass a pointer offset by
    // halo rows + halo columns (in elements).
    void* interior = reinterpret_cast<void*>( reinterpret_cast<char*>( data_dev ) + ( halo * W + halo ) * sizeof( C2 ) );

    OwnedArgVectors owned1, owned2;
    auto p1 = makeLaunchPlan( kBlocks, { { "data", interior }, { "partials", part_dev } }, count, {}, owned1 );
    launch( ckBlocks.module, ckBlocks.entry.c_str(), num_blocks, p1.pointers() );
    auto p2 = makeLaunchPlan( kFinish, { { "partials", part_dev }, { "out", part_dev } }, num_blocks, {}, owned2 );
    launch( ckFinish.module, ckFinish.entry.c_str(), 1, p2.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync strided reduce" );

    float result = 0.0f;
    cudaCheck( cudaMemcpy( &result, part_dev, sizeof( float ), cudaMemcpyDeviceToHost ), "pull reduce partial" );
    const double rel = std::abs( double( result ) - expect ) / std::max( 1.0, std::abs( expect ) );
    CHECK( rel < 1e-4, "strided reduce excludes halos and matches host interior sum" );

    cudaFree( data_dev );
    cudaFree( part_dev );
}

// Device: the fused stats reduction must match a host reference and the
// separate min/max/|z| reductions the old stats path issued (E1 D-E1-3).
static void roundTripFusedStats( const Device& dev ) {
    std::printf( "-- device: fused stats reduction A/B --\n" );
    const int count = 1024;
    const int block = 256;
    const int num_blocks = ( count + block - 1 ) / block;
    constexpr int kCh = PHOENIX::Reduce::kStatsChannelCount;
    const int partial_count = num_blocks * kCh;

    std::vector<C2> host( count );
    for ( int i = 0; i < count; ++i )
        host[i] = C2{ std::sin( 0.1f * i ) * ( 1.0f + 0.01f * i ),
                      std::cos( 0.07f * i ) * ( 0.5f - 0.002f * i ) };

    double e_abs2_min = 1e300, e_abs2_max = -1e300;
    double e_re_min = 1e300, e_re_max = -1e300;
    double e_im_min = 1e300, e_im_max = -1e300, e_abs_sum = 0.0;
    for ( const C2& z : host ) {
        const double a2 = double( z.re ) * z.re + double( z.im ) * z.im;
        e_abs2_min = std::min( e_abs2_min, a2 ); e_abs2_max = std::max( e_abs2_max, a2 );
        e_re_min = std::min( e_re_min, double( z.re ) ); e_re_max = std::max( e_re_max, double( z.re ) );
        e_im_min = std::min( e_im_min, double( z.im ) ); e_im_max = std::max( e_im_max, double( z.im ) );
        e_abs_sum += std::sqrt( a2 );
    }

    void* data_dev = nullptr;
    void* part_dev = nullptr;
    cudaCheck( cudaMalloc( &data_dev, count * sizeof( C2 ) ), "malloc stats data" );
    cudaCheck( cudaMalloc( &part_dev, partial_count * sizeof( float ) ), "malloc stats partials" );
    cudaCheck( cudaMemcpy( data_dev, host.data(), count * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy stats data" );

    const auto linearCfg = [&]( const char* name, int row ) {
        PHOENIX::DSL::EmitConfig c;
        c.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
        c.kind = PHOENIX::DSL::SkeletonKind::Linear;
        c.block_size = block;
        c.geometry = { row, 1, 0, 0, row };
        c.kernel_name = name;
        return c;
    };
    const std::string kernels_dir = std::string( PHOENIX_KERNELS_DIR ) + "/";

    // New fused path.
    PHOENIX::DSL::EmitConfig bcfg = linearCfg( "reduce_stats_blocks_complex", count );
    bcfg.type_aliases = { { "$T", "complex64 | complex32" }, { "$P", "float64 | float32" } };
    bcfg.flag_defines = { { "PHOENIX_REDUCE_STRIDED", "0" } };
    const PHOENIX::DSL::DslKernel kStatsBlocks = PHOENIX::DSL::emitKernel(
        readFile( kernels_dir + "reduce_stats_blocks.dsl" ), "reduce_stats_blocks", bcfg );
    PHOENIX::DSL::EmitConfig fcfg = linearCfg( "reduce_stats_finish_complex", num_blocks );
    fcfg.type_aliases = { { "$P", "float64 | float32" } };
    fcfg.bake_set = { { "lo_init", "3.4028234663852886e+38" }, { "hi_init", "-3.4028234663852886e+38" } };
    const PHOENIX::DSL::DslKernel kStatsFinish = PHOENIX::DSL::emitKernel(
        readFile( kernels_dir + "reduce_stats_finish.dsl" ), "reduce_stats_finish", fcfg );
    CompiledKernel ckSB = compileKernel( dev, kStatsBlocks, "s20_stats_blocks" );
    CompiledKernel ckSF = compileKernel( dev, kStatsFinish, "s20_stats_finish" );
    {
        OwnedArgVectors o1, o2;
        auto p1 = makeLaunchPlan( kStatsBlocks, { { "data", data_dev }, { "partials", part_dev } }, count, {}, o1 );
        launch( ckSB.module, ckSB.entry.c_str(), num_blocks, p1.pointers() );
        auto p2 = makeLaunchPlan( kStatsFinish, { { "partials", part_dev }, { "out", part_dev } }, num_blocks, {}, o2 );
        launch( ckSF.module, ckSF.entry.c_str(), 1, p2.pointers() );
    }
    cudaCheck( cudaDeviceSynchronize(), "sync fused stats" );
    float fused[kCh] = {};
    cudaCheck( cudaMemcpy( fused, part_dev, sizeof( fused ), cudaMemcpyDeviceToHost ), "pull fused stats" );

    // Old separate extrema reductions (one shared finish kernel).
    PHOENIX::DSL::EmitConfig ef = linearCfg( "reduce_extrema_finish", num_blocks );
    ef.bake_set = { { "lo_init", "3.4028234663852886e+38" }, { "hi_init", "-3.4028234663852886e+38" } };
    const PHOENIX::DSL::DslKernel kExtFinish = PHOENIX::DSL::emitKernel(
        readFile( kernels_dir + "reduce_extrema_finish.dsl" ), "reduce_extrema_finish", ef );
    CompiledKernel ckExtF = compileKernel( dev, kExtFinish, "s20_extrema_finish" );
    const auto runExtrema = [&]( int map_id ) -> std::pair<double, double> {
        PHOENIX::DSL::EmitConfig ec = linearCfg( ( "reduce_extrema_blocks_complex_map" + std::to_string( map_id ) ).c_str(), count );
        ec.type_aliases = { { "$T", "complex64 | complex32" }, { "$P", "float64 | float32" } };
        ec.flag_defines = { { "PHOENIX_REDUCE_STRIDED", "0" }, { "PHOENIX_REDUCE_MAP", std::to_string( map_id ) } };
        const PHOENIX::DSL::DslKernel kb = PHOENIX::DSL::emitKernel(
            readFile( kernels_dir + "reduce_extrema_blocks.dsl" ), "reduce_extrema_blocks", ec );
        CompiledKernel cb = compileKernel( dev, kb, "s20_extrema_blocks" + std::to_string( map_id ) );
        void* ext_part = nullptr;
        cudaCheck( cudaMalloc( &ext_part, 2u * num_blocks * sizeof( float ) ), "malloc extrema partials" );
        {
            OwnedArgVectors o1, o2;
            auto p1 = makeLaunchPlan( kb, { { "data", data_dev }, { "partials", ext_part } }, count, {}, o1 );
            launch( cb.module, cb.entry.c_str(), num_blocks, p1.pointers() );
            auto p2 = makeLaunchPlan( kExtFinish, { { "partials", ext_part }, { "out", ext_part } }, num_blocks, {}, o2 );
            launch( ckExtF.module, ckExtF.entry.c_str(), 1, p2.pointers() );
        }
        cudaCheck( cudaDeviceSynchronize(), "sync extrema" );
        float pair[2] = { 0.0f, 0.0f };
        cudaCheck( cudaMemcpy( pair, ext_part, sizeof( pair ), cudaMemcpyDeviceToHost ), "pull extrema pair" );
        cudaFree( ext_part );
        return { double( pair[0] ), double( pair[1] ) };
    };
    const auto [o_abs2_lo, o_abs2_hi] = runExtrema( 0 );
    const auto [o_re_lo, o_re_hi]     = runExtrema( 1 );
    const auto [o_im_lo, o_im_hi]     = runExtrema( 2 );
    (void)o_abs2_lo;

    // Old separate |z| sum.
    PHOENIX::DSL::EmitConfig acfg = linearCfg( "reduce_blocks_abs_complex", count );
    acfg.flag_defines = { { "PHOENIX_REDUCE_STRIDED", "0" } };
    const PHOENIX::DSL::DslKernel kAbs = PHOENIX::DSL::emitKernel(
        readFile( kernels_dir + "reduce_blocks_abs_complex.dsl" ), "reduce_blocks_abs_complex", acfg );
    PHOENIX::DSL::EmitConfig af = linearCfg( "reduce_finish_real", num_blocks );
    const PHOENIX::DSL::DslKernel kAbsFinish = PHOENIX::DSL::emitKernel(
        readFile( kernels_dir + "reduce_finish_real.dsl" ), "reduce_finish_real", af );
    CompiledKernel ckAbs = compileKernel( dev, kAbs, "s20_abs_blocks" );
    CompiledKernel ckAbsF = compileKernel( dev, kAbsFinish, "s20_abs_finish" );
    void* abs_part = nullptr;
    cudaCheck( cudaMalloc( &abs_part, num_blocks * sizeof( float ) ), "malloc abs partials" );
    {
        OwnedArgVectors o1, o2;
        auto p1 = makeLaunchPlan( kAbs, { { "data", data_dev }, { "partials", abs_part } }, count, {}, o1 );
        launch( ckAbs.module, ckAbs.entry.c_str(), num_blocks, p1.pointers() );
        auto p2 = makeLaunchPlan( kAbsFinish, { { "partials", abs_part }, { "out", abs_part } }, num_blocks, {}, o2 );
        launch( ckAbsF.module, ckAbsF.entry.c_str(), 1, p2.pointers() );
    }
    cudaCheck( cudaDeviceSynchronize(), "sync abs" );
    float old_abs_sum = 0.0f;
    cudaCheck( cudaMemcpy( &old_abs_sum, abs_part, sizeof( float ), cudaMemcpyDeviceToHost ), "pull abs sum" );
    cudaFree( abs_part );

    const auto close = []( double a, double b ) { return std::abs( a - b ) <= 1e-4 * std::max( 1.0, std::abs( b ) ); };
    CHECK( close( fused[0], e_abs2_min ), "fused stats abs2 min matches host reference" );
    CHECK( close( fused[1], e_abs2_max ), "fused stats abs2 max matches host reference" );
    CHECK( close( fused[2], e_re_min ),   "fused stats Re min matches host reference" );
    CHECK( close( fused[3], e_re_max ),   "fused stats Re max matches host reference" );
    CHECK( close( fused[4], e_im_min ),   "fused stats Im min matches host reference" );
    CHECK( close( fused[5], e_im_max ),   "fused stats Im max matches host reference" );
    CHECK( close( fused[6], e_abs_sum ),  "fused stats sum|z| matches host reference" );
    CHECK( close( fused[1], o_abs2_hi ),  "fused stats abs2 max matches the extrema reduction" );
    CHECK( close( fused[2], o_re_lo ) && close( fused[3], o_re_hi ), "fused stats Re range matches the extrema reduction" );
    CHECK( close( fused[4], o_im_lo ) && close( fused[5], o_im_hi ), "fused stats Im range matches the extrema reduction" );
    CHECK( close( fused[6], double( old_abs_sum ) ), "fused stats sum|z| matches the abs reduction" );

    cudaFree( data_dev );
    cudaFree( part_dev );
}

// Host-only: the span map must tile the halo ring exactly once for every
// layout/halo, and its entry count must match haloMapSpanCount's closed form.
static void unitHaloMapSpans() {
    std::printf( "-- host: halo span map coverage (layouts x halo) --\n" );
    const struct { int cols, rows, halo; } cases[] = {
        { 5, 1, 1 }, { 1, 5, 1 }, { 2, 3, 1 }, { 3, 3, 2 }, { 4, 2, 3 }, { 8, 8, 1 },
    };
    for ( const auto& c : cases ) {
        const int subgrid_cols = c.cols, subgrid_rows = c.rows, halo = c.halo;
        const int W = subgrid_cols + 2 * halo;
        const int padded = W * ( subgrid_rows + 2 * halo );
        const std::string tag = std::to_string( c.cols ) + "x" + std::to_string( c.rows ) + " h" + std::to_string( halo );
        const std::vector<int> map = buildHaloMapHost( subgrid_cols, subgrid_rows, halo );
        const int spans = (int)map.size() / 4;
        CHECK( spans == 2 * subgrid_rows + 6 * halo, ( "halo span count " + tag ).c_str() );

        std::vector<int> cover( padded, 0 );
        bool in_bounds = true;
        for ( int e = 0; e < spans; ++e ) {
            const int s = e * 4;
            const int dir = map[s];
            const int src_off = map[s + 1], dst_off = map[s + 2], len = map[s + 3];
            if ( dir < 0 || dir > 8 || dir == 4 ) in_bounds = false;
            for ( int k = 0; k < len; ++k ) {
                if ( dst_off + k < 0 || dst_off + k >= padded ) in_bounds = false;
                else cover[dst_off + k]++;
                if ( src_off + k < 0 || src_off + k >= padded ) in_bounds = false;
            }
        }
        CHECK( in_bounds, ( "halo span offsets in bounds " + tag ).c_str() );

        int bad = 0;
        for ( int i = 0; i < padded; ++i ) {
            const int r = i / W, col = i % W;
            const bool interior = r >= halo && r < halo + subgrid_rows && col >= halo && col < halo + subgrid_cols;
            if ( !interior && cover[i] != 1 ) ++bad;
            if ( interior && cover[i] != 0 ) ++bad;
        }
        CHECK( bad == 0, ( "halo ring tiled exactly once " + tag ).c_str() );
    }
}

static void roundTripHalo( const Device& dev ) {
    std::printf( "-- device: halo A/B round-trip (2x3 subgrids, periodic + non-periodic) --\n" );

    const int full_cols = 12, full_rows = 8;
    const int subgrids_columns = 3, subgrids_rows = 2;
    const int subgrid_cols = full_cols / subgrids_columns; // 4
    const int subgrid_rows = full_rows / subgrids_rows;    // 4
    const int halo = 1;
    const int W = subgrid_cols + 2 * halo;            // 6
    const int padded = W * ( subgrid_rows + 2 * halo ); // 36
    const int full_n = full_cols * full_rows;         // 96
    const int S = subgrids_columns * subgrids_rows;   // 6
    const std::vector<int> map = buildHaloMapHost( subgrid_cols, subgrid_rows, halo );
    const int halo_num = (int)map.size() / 4;
    // The DEVICE map is the per-element expansion the production code uploads;
    // `map` (the span form) stays the reference's input, so the A/B below proves
    // the expansion + kernel together still match the span semantics.
    const std::vector<int> copies = PHOENIX::buildHaloCopies( subgrid_rows, subgrid_cols, halo,
                                                              subgrids_columns, subgrids_rows );
    const int copy_num = (int)copies.size() / PHOENIX::kHaloCopyStride;
    {
        int span_elems = 0;
        for ( int e = 0; e < halo_num; ++e ) span_elems += map[e * 4 + 3];
        CHECK( copy_num == span_elems * S, "halo copy list covers every span element of every subgrid" );
    }

    // Inputs: full grid filled with a linear pattern; subgrids filled with a
    // per-subgrid pattern so any misplaced copy is immediately visible.
    std::vector<C2> full( full_n );
    for ( int i = 0; i < full_n; ++i ) full[i] = C2{ float( i ), float( -i ) };
    auto makeSubgrids = [&]() {
        std::vector<std::vector<C2>> sg( S, std::vector<C2>( padded ) );
        for ( int g = 0; g < S; ++g )
            for ( int i = 0; i < padded; ++i ) sg[g][i] = C2{ float( g * 1000 + i ), float( -( g * 1000 + i ) ) };
        return sg;
    };

    // ---- Phase 1: full grid -> subgrid interiors (halo_to_subgrid) ----
    auto refA = makeSubgrids();
    refFullGridToHalos( full, refA, full_cols, full_rows, subgrids_columns, subgrids_rows, subgrid_cols, subgrid_rows, halo );

    // Emit the DSL kernels (fp32).
    PHOENIX::DSL::EmitConfig cfg;
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    // The halo sources are element-type generic; this round-trip exercises the
    // complex instantiation.
    cfg.type_aliases = { { "$T", "complex64 | complex32" } };
    cfg.kernel_name = "halo_to_subgrid";
    cfg.geometry = { full_cols, full_rows, 0, 0, full_cols, subgrid_cols, subgrid_rows, subgrids_columns, subgrids_rows, halo };
    const PHOENIX::DSL::DslKernel kToSub = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/halo_to_subgrid.dsl" ), "halo_to_subgrid", cfg );

    cfg.kernel_name = "halo_sync";
    cfg.geometry = { copy_num, 1, 0, 0, copy_num, subgrid_cols, subgrid_rows, subgrids_columns, subgrids_rows, halo };
    cfg.flag_defines = { { "PHOENIX_PERIODIC_X", "0" }, { "PHOENIX_PERIODIC_Y", "0" } };
    const PHOENIX::DSL::DslKernel kSyncNp = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/halo_sync.dsl" ), "halo_sync", cfg );
    cfg.flag_defines = { { "PHOENIX_PERIODIC_X", "1" }, { "PHOENIX_PERIODIC_Y", "1" } };
    const PHOENIX::DSL::DslKernel kSyncP = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/halo_sync.dsl" ), "halo_sync", cfg );

    cfg.kernel_name = "halo_to_full";
    cfg.geometry = { full_cols, full_rows, 0, 0, full_cols, subgrid_cols, subgrid_rows, subgrids_columns, subgrids_rows, halo };
    cfg.flag_defines.clear();
    const PHOENIX::DSL::DslKernel kToFull = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/halo_to_full.dsl" ), "halo_to_full", cfg );

    CompiledKernel ckToSub = compileKernel( dev, kToSub, "s16_halo_to_subgrid" );
    CompiledKernel ckSyncNp = compileKernel( dev, kSyncNp, "s16_halo_sync_np" );
    CompiledKernel ckSyncP = compileKernel( dev, kSyncP, "s16_halo_sync_p" );
    CompiledKernel ckToFull = compileKernel( dev, kToFull, "s16_halo_to_full" );

    // Device buffers: per-subgrid data, the pointer arrays, full grids, halo map.
    std::vector<void*> sub_dev( S ), subB_dev( S );
    for ( int g = 0; g < S; ++g ) {
        cudaCheck( cudaMalloc( &sub_dev[g], padded * sizeof( C2 ) ), "cudaMalloc subgrid A" );
        cudaCheck( cudaMalloc( &subB_dev[g], padded * sizeof( C2 ) ), "cudaMalloc subgrid B" );
    }
    void* ptrs_dev = nullptr, *ptrsB_dev = nullptr, *full_dev = nullptr, *full_out_dev = nullptr, *map_dev = nullptr;
    cudaCheck( cudaMalloc( &ptrs_dev, S * sizeof( void* ) ), "cudaMalloc ptrs A" );
    cudaCheck( cudaMalloc( &ptrsB_dev, S * sizeof( void* ) ), "cudaMalloc ptrs B" );
    cudaCheck( cudaMalloc( &full_dev, full_n * sizeof( C2 ) ), "cudaMalloc full" );
    cudaCheck( cudaMalloc( &full_out_dev, full_n * sizeof( C2 ) ), "cudaMalloc full out" );
    cudaCheck( cudaMalloc( &map_dev, copies.size() * sizeof( int ) ), "cudaMalloc halo map" );

    // Phase 1 (toSubgrids) on set B.
    auto devB = makeSubgrids();
    for ( int g = 0; g < S; ++g )
        cudaCheck( cudaMemcpy( subB_dev[g], devB[g].data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy subgrid B" );
    std::vector<void*> ptrsB_host( S );
    for ( int g = 0; g < S; ++g ) ptrsB_host[g] = subB_dev[g];
    cudaCheck( cudaMemcpy( ptrsB_dev, ptrsB_host.data(), S * sizeof( void* ), cudaMemcpyHostToDevice ), "copy ptrs B" );
    cudaCheck( cudaMemcpy( full_dev, full.data(), full_n * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy full" );

    OwnedArgVectors owned1;
    auto plan1 = makeLaunchPlan( kToSub, { { "full_grid", full_dev }, { "subgrids", ptrsB_dev } }, 0, {}, owned1 );
    launch( ckToSub.module, ckToSub.entry.c_str(), ( full_n + 255 ) / 256, plan1.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync halo_to_subgrid" );
    for ( int g = 0; g < S; ++g )
        cudaCheck( cudaMemcpy( devB[g].data(), subB_dev[g], padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull subgrid B" );

    int sub_mismatch = 0;
    for ( int g = 0; g < S; ++g )
        for ( int i = 0; i < padded; ++i )
            if ( !sameC2( devB[g][i], refA[g][i] ) ) ++sub_mismatch;
    CHECK( sub_mismatch == 0, "halo_to_subgrid matches full_grid_to_halo_grid bit-exact" );

    // ---- Phase 2: synchronize_halos (non-periodic + periodic) on set B ----
    for ( const bool periodic : { false, true } ) {
        // Copy set B (interiors filled) back to device, sync, read back.
        for ( int g = 0; g < S; ++g )
            cudaCheck( cudaMemcpy( subB_dev[g], devB[g].data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "re-upload subgrid B" );
        cudaCheck( cudaMemcpy( map_dev, copies.data(), copies.size() * sizeof( int ), cudaMemcpyHostToDevice ), "copy map" );

        std::vector<std::vector<C2>> ref = devB;
        refSyncHalos( ref, map, subgrids_columns, subgrids_rows, subgrid_cols, subgrid_rows, halo, periodic, periodic );

        OwnedArgVectors owned2;
        const CompiledKernel& ckSync = periodic ? ckSyncP : ckSyncNp;
        const PHOENIX::DSL::DslKernel& kSync = periodic ? kSyncP : kSyncNp;
        auto plan2 = makeLaunchPlan( kSync, { { "subgrids", ptrsB_dev }, { "halo_map", map_dev } }, 0, {}, owned2 );
        launch( ckSync.module, ckSync.entry.c_str(), ( copy_num + 255 ) / 256, plan2.pointers() );

        cudaCheck( cudaDeviceSynchronize(), "sync halo_sync" );
        std::vector<std::vector<C2>> dev_synced( S, std::vector<C2>( padded ) );
        for ( int g = 0; g < S; ++g )
            cudaCheck( cudaMemcpy( dev_synced[g].data(), subB_dev[g], padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull synced subgrid" );

        int sync_mismatch = 0;
        for ( int g = 0; g < S; ++g )
            for ( int i = 0; i < padded; ++i )
                if ( !sameC2( dev_synced[g][i], ref[g][i] ) ) ++sync_mismatch;
        const std::string sync_msg = "halo_sync matches synchronize_halos bit-exact (periodic="
                                     + std::string( periodic ? "1" : "0" ) + ")";
        CHECK( sync_mismatch == 0, sync_msg.c_str() );
    }

    // ---- Phase 3: halo_grid_to_full_grid on the re-uploaded set B ----
    {
        // devB is the post-toSubgrids (unsynced) host state; re-uploaded to the
        // device, so toFull gathers the same interiors the reference reads.
        std::vector<C2> ref_full( full_n );
        refHaloGridToFull( devB, ref_full, full_cols, full_rows, subgrids_columns, subgrids_rows, subgrid_cols, subgrid_rows, halo );

        for ( int g = 0; g < S; ++g )
            cudaCheck( cudaMemcpy( subB_dev[g], devB[g].data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "re-upload for toFull" );

        OwnedArgVectors owned3;
        auto plan3 = makeLaunchPlan( kToFull, { { "subgrids", ptrsB_dev }, { "full_grid", full_out_dev } }, 0, {}, owned3 );
        launch( ckToFull.module, ckToFull.entry.c_str(), ( full_n + 255 ) / 256, plan3.pointers() );
        cudaCheck( cudaDeviceSynchronize(), "sync halo_to_full" );
        std::vector<C2> dev_full( full_n );
        cudaCheck( cudaMemcpy( dev_full.data(), full_out_dev, full_n * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull full" );

        int full_mismatch = 0;
        for ( int i = 0; i < full_n; ++i )
            if ( !sameC2( dev_full[i], ref_full[i] ) ) ++full_mismatch;
        CHECK( full_mismatch == 0, "halo_to_full matches halo_grid_to_full_grid bit-exact" );
    }

    for ( int g = 0; g < S; ++g ) {
        cudaFree( sub_dev[g] );
        cudaFree( subB_dev[g] );
    }
    cudaFree( ptrs_dev );
    cudaFree( ptrsB_dev );
    cudaFree( full_dev );
    cudaFree( full_out_dev );
    cudaFree( map_dev );
}
#endif // PHOENIX_BACKEND_CUDA

// system-document -> DSL kernel binding

// Built-in stencil emitter: every variant's cell set, coefficient text and
// scalar requirements, plus the generic -> selected resolution, comments/
// strings, argument parsing and error paths.
static void unitStencilEmitter() {
    std::printf( "-- unit: built-in stencil emitter --\n" );
    using namespace PHOENIX::DSL;

    // --- 5-cell: the historical text, exactly (this is what a migrated
    // gpscalar/nlse2d body compiles to). ---
    {
        const StencilExpansion e =
            expandStencilCalls( "var lap = derivative_stencil_2d_5cell(in_psi, i);" );
        CHECK( e.body.find( "derivative_stencil_2d_5cell" ) == std::string::npos,
               "5cell call replaced" );
        CHECK( e.body.find( "in_psi[i]" ) != std::string::npos, "5cell centre cell" );
        CHECK( e.body.find( "in_psi[i + row_stride]" ) != std::string::npos, "5cell +y cell" );
        CHECK( e.body.find( "in_psi[i - row_stride]" ) != std::string::npos, "5cell -y cell" );
        CHECK( e.body.find( "in_psi[i + 1]" ) != std::string::npos, "5cell +x cell" );
        CHECK( e.body.find( "in_psi[i - 1]" ) != std::string::npos, "5cell -x cell" );
        CHECK( e.body.find( "m2_over_dx2_p_dy2" ) != std::string::npos, "5cell centre scalar" );
        CHECK( e.body.find( "one_over_dy2" ) != std::string::npos, "5cell y weight" );
        CHECK( e.body.find( "one_over_dx2" ) != std::string::npos, "5cell x weight" );
        auto has = [&]( const char* n ) {
            for ( const std::string& s : e.scalars )
                if ( s == n ) return true;
            return false;
        };
        CHECK( has( "m2_over_dx2_p_dy2" ) && has( "one_over_dy2" ) && has( "one_over_dx2" ),
               "5cell scalar list" );
        CHECK( stencilRadius( "derivative_stencil_2d_5cell" ) == 1, "5cell radius" );
    }

    // --- 3x3 isotropic 9-cell: all four corners and the anisotropic weights. ---
    {
        const StencilExpansion e =
            expandStencilCalls( "derivative_stencil_2d_9cell(in_psi, i)" );
        CHECK( e.body.find( "in_psi[i + row_stride + 1]" ) != std::string::npos, "9cell +y+x corner" );
        CHECK( e.body.find( "in_psi[i - row_stride - 1]" ) != std::string::npos, "9cell -y-x corner" );
        CHECK( e.body.find( "in_psi[i + row_stride - 1]" ) != std::string::npos, "9cell +y-x corner" );
        CHECK( e.body.find( "in_psi[i - row_stride + 1]" ) != std::string::npos, "9cell -y+x corner" );
        CHECK( e.body.find( "(5.0)" ) != std::string::npos, "9cell 5/6 weight" );
        CHECK( e.body.find( "12.0" ) != std::string::npos, "9cell 1/12 corner weight" );
        CHECK( stencilRadius( "derivative_stencil_2d_9cell" ) == 1, "9cell radius" );
    }

    // --- radius-2 4th-order plus: the +/-2 cells must be present. ---
    {
        const StencilExpansion e =
            expandStencilCalls( "derivative_stencil_2d_9cell_4th(in_psi, i)" );
        CHECK( e.body.find( "in_psi[i + 2]" ) != std::string::npos, "9cell_4th +2x cell" );
        CHECK( e.body.find( "in_psi[i - 2]" ) != std::string::npos, "9cell_4th -2x cell" );
        CHECK( e.body.find( "in_psi[i + 2 * row_stride]" ) != std::string::npos, "9cell_4th +2y cell" );
        CHECK( e.body.find( "in_psi[i - 2 * row_stride]" ) != std::string::npos, "9cell_4th -2y cell" );
        CHECK( e.body.find( "12.0" ) != std::string::npos, "9cell_4th 1/12 weight" );
        CHECK( stencilRadius( "derivative_stencil_2d_9cell_4th" ) == 2, "9cell_4th radius" );
    }

    // --- 1D second derivatives along each axis. ---
    {
        const StencilExpansion x3 = expandStencilCalls( "derivative_stencil_1d_x_3cell(in_psi, i)" );
        CHECK( x3.body.find( "in_psi[i + 1]" ) != std::string::npos, "1d x 3cell +x" );
        CHECK( x3.body.find( "row_stride" ) == std::string::npos, "1d x 3cell has no row access" );
        const StencilExpansion y3 = expandStencilCalls( "derivative_stencil_1d_y_3cell(in_psi, i)" );
        CHECK( y3.body.find( "in_psi[i + row_stride]" ) != std::string::npos, "1d y 3cell +y" );
        CHECK( y3.body.find( "in_psi[i + 1]" ) == std::string::npos, "1d y 3cell has no column access" );

        const StencilExpansion x5 = expandStencilCalls( "derivative_stencil_1d_x_5cell(in_psi, i)" );
        CHECK( x5.body.find( "in_psi[i + 2]" ) != std::string::npos, "1d x 5cell +2x" );
        const StencilExpansion y5 = expandStencilCalls( "derivative_stencil_1d_y_5cell(in_psi, i)" );
        CHECK( y5.body.find( "in_psi[i + 2 * row_stride]" ) != std::string::npos, "1d y 5cell +2y" );
    }

    // --- mixed derivative: all four corners, both groupings, dx and dy. ---
    {
        const StencilExpansion a = expandStencilCalls( "mixed_derivative_2d_dxdy(in_psi, i)" );
        CHECK( a.body.find( "in_psi[i + row_stride + 1]" ) != std::string::npos, "mix ++" );
        CHECK( a.body.find( "in_psi[i - row_stride - 1]" ) != std::string::npos, "mix --" );
        CHECK( a.body.find( "in_psi[i + row_stride - 1]" ) != std::string::npos, "mix +-" );
        CHECK( a.body.find( "in_psi[i - row_stride + 1]" ) != std::string::npos, "mix -+" );
        CHECK( a.body.find( "4.0 * dx * dy" ) != std::string::npos, "mix normalisation" );
        const StencilExpansion b = expandStencilCalls( "mixed_derivative_2d_dydx(in_psi, i)" );
        CHECK( a.body != b.body, "dxdy and dydx use different groupings" );
        CHECK( stencilRadius( "mixed_derivative_2d_dxdy" ) == 1, "mixed radius" );
    }

    // --- Hamiltonian wrapper: prefactor applied to the Laplacian. ---
    {
        const StencilExpansion e =
            expandStencilCalls( "hamilton_2d(in_psi, i, m_eff_scaled)", "5cell" );
        CHECK( e.body.find( "cmul_scalar(" ) != std::string::npos, "hamilton prefactor multiply" );
        CHECK( e.body.find( "m_eff_scaled" ) != std::string::npos, "hamilton keeps the prefactor" );
    }

    // --- Generic selection: 5cell / 9cell / 9cell4th. ---
    {
        const StencilExpansion a = expandStencilCalls( "derivative_stencil_2d(in_psi, i)", "5cell" );
        const StencilExpansion b = expandStencilCalls( "derivative_stencil_2d(in_psi, i)", "9cell" );
        const StencilExpansion c = expandStencilCalls( "derivative_stencil_2d(in_psi, i)", "9cell4th" );
        CHECK( a.body.find( "i + row_stride + 1" ) == std::string::npos, "generic 5cell has no corners" );
        CHECK( b.body.find( "i + row_stride + 1" ) != std::string::npos, "generic 9cell has corners" );
        CHECK( c.body.find( "i + 2 * row_stride" ) != std::string::npos, "generic 9cell4th reaches radius 2" );
        CHECK( maxStencilRadius( "derivative_stencil_2d(in_psi, i)", "5cell" ) == 1,
               "generic 5cell radius" );
        CHECK( maxStencilRadius( "derivative_stencil_2d(in_psi, i)", "9cell4th" ) == 2,
               "generic 9cell4th radius" );
        CHECK( maxStencilRadius( "derivative_stencil_2d_9cell_4th(in_psi, i)", "5cell" ) == 2,
               "concrete radius ignores the selector" );
        CHECK_THROWS( expandStencilCalls( "derivative_stencil_2d(in_psi, i)", "nope" ), "unknown selector throws" );
    }

    // --- Comments and string literals are untouched; the real call is not. ---
    {
        const std::string body =
            "// derivative_stencil_2d_5cell(in_psi, i)\n"
            "var s = \"derivative_stencil_2d_5cell(in_psi, i)\";\n"
            "var lap = derivative_stencil_2d_5cell(in_psi, i);\n";
        const StencilExpansion e = expandStencilCalls( body );
        CHECK( e.body.find( "// derivative_stencil_2d_5cell(in_psi, i)" ) != std::string::npos,
               "stencil comment untouched" );
        CHECK( e.body.find( "\"derivative_stencil_2d_5cell(in_psi, i)\"" ) != std::string::npos,
               "stencil string untouched" );
        CHECK( e.body.find( "var lap = (" ) != std::string::npos, "stencil call expanded" );
    }

    // --- Nested/multi-line argument lists and commas inside calls. ---
    {
        const StencilExpansion e = expandStencilCalls(
            "var lap = derivative_stencil_2d_5cell(\n"
            "    in_psi,\n"
            "    (i + stage_stride)\n"
            ");" );
        CHECK( e.body.find( "in_psi[(i + stage_stride) + row_stride]" ) != std::string::npos,
               "nested index argument kept" );
    }

    // --- Error paths. ---
    CHECK_THROWS( expandStencilCalls( "derivative_stencil_2d_5cell(in_psi)" ), "wrong arity throws" );
    CHECK_THROWS( expandStencilCalls( "derivative_stencil_2d_5cell(x + 1, i)" ), "non-identifier buffer throws" );
    CHECK_THROWS( expandStencilCalls( "hamilton_2d(in_psi, i)" ), "hamilton arity throws" );
    CHECK_THROWS( expandStencilCalls( "mixed_derivative_2d_dxdy(in_psi)" ), "mixed arity throws" );

    // --- Metadata. ---
    CHECK( isStencilFunction( "hamilton_2d" ) && isStencilFunction( "derivative_stencil_2d" ),
           "generic names are stencil functions" );
    CHECK( !isStencilFunction( "cadd" ), "ordinary helper is not a stencil" );
    CHECK( usesStencilFunction( "x = hamilton_2d(in_psi, i, p);" ), "usesStencilFunction true" );
    CHECK( !usesStencilFunction( "x = cadd(a, b);" ), "usesStencilFunction false" );
    CHECK( canonicalHamiltonianStencil( "9cell_4th" ) == "9cell4th", "selector alias canonicalised" );
    CHECK( canonicalHamiltonianStencil( "9cell4th" ) == "9cell4th", "selector canonical" );
}

// The halo is sized by the stencil radius: a radius-r derivative consumes r
// rings per stage. RK4 therefore needs 8,6,4,2 input rings for r=2 instead of
// the historical 4,3,2,1 (r=1). This is the contract Solver::initialize() and
// the dispatcher implement with p.halo_size = k_max*r and
// currentHaloFor(halo, stage*r).
static void unitStencilHalo() {
    std::printf( "-- unit: stencil halo sizing --\n" );
    const int k = 4;
    auto required_rings = [&]( int radius, int stage ) { return radius * ( k - stage + 1 ); };
    auto launch_rings = [&]( int radius, int stage ) { return k * radius - stage * radius; };

    CHECK( required_rings( 1, 1 ) == 4 && required_rings( 1, 2 ) == 3 &&
               required_rings( 1, 3 ) == 2 && required_rings( 1, 4 ) == 1,
           "radius 1 RK4 needs 4,3,2,1" );
    CHECK( required_rings( 2, 1 ) == 8 && required_rings( 2, 2 ) == 6 &&
               required_rings( 2, 3 ) == 4 && required_rings( 2, 4 ) == 2,
           "radius 2 RK4 needs 8,6,4,2" );
    for ( int r = 1; r <= 2; ++r )
        for ( int s = 1; s <= k; ++s )
            CHECK( launch_rings( r, s ) + r == required_rings( r, s ),
                   "launch halo + radius equals the required input halo" );
    CHECK( launch_rings( 1, 1 ) == 3 && launch_rings( 1, 4 ) == 0, "radius 1 launch chain 3,2,1,0" );
    CHECK( launch_rings( 2, 1 ) == 6 && launch_rings( 2, 4 ) == 0, "radius 2 launch chain 6,4,2,0" );
}


// The system-document side: the generic names resolve through the selector at
// codegen, the required halo radius follows the selection, and a stencil in the
// SSFM blocks / summation hook is rejected (they have no halo / are sliced).
static void unitStencilBinding() {
    std::printf( "-- unit: stencil system binding --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;

    const std::string good =
        "-- Matrices --\n"
        "psi : complex64 | complex32 & state & output\n"
        "-- Kernel --\n"
        "    out(psi)[i] = derivative_stencil_2d(in(psi), i);\n";
    const SystemParseResult r = parseSystemSource( good, "stencil_good" );
    CHECK( r.ok(), "generic-stencil system parses" );
    if ( !r.ok() ) return;

    const KernelBlock* k = r.document.kernel( KernelKind::Compute );
    CHECK( k != nullptr, "generic-stencil system has a compute block" );
    CHECK( requiredStencilRadius( r.document, "5cell" ) == 1, "5cell needs radius 1" );
    CHECK( requiredStencilRadius( r.document, "9cell4th" ) == 2, "9cell4th needs radius 2" );

    const ScalarCatalog& cat = solverScalarCatalog();
    if ( k ) {
        const DSL::DslSource s5 = dslSourceFromKernelBlock( r.document, *k, cat, "5cell" );
        CHECK( s5.body.find( "derivative_stencil_2d(in_psi" ) == std::string::npos,
               "generic call expanded in the bound body" );
        CHECK( s5.body.find( "i + row_stride + 1" ) == std::string::npos, "5cell binding has no corner" );
        const DSL::DslSource s9 = dslSourceFromKernelBlock( r.document, *k, cat, "9cell4th" );
        CHECK( s9.body.find( "i + 2 * row_stride" ) != std::string::npos,
               "9cell4th binding reaches radius 2" );
        auto hasScalar = [&]( const std::string& n ) {
            for ( const DSL::DeclaredScalar& s : s9.scalars )
                if ( s.name == n ) return true;
            return false;
        };
        CHECK( hasScalar( "one_over_dx2" ) && hasScalar( "one_over_dy2" ),
               "built-in scalars declared by the binding" );
    }

    const std::string bad_ssfm =
        "-- Matrices --\n"
        "psi : complex32 & state\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n"
        "-- Kernel SSFM Linear --\n"
        "    out(psi)[i] = derivative_stencil_2d(in(psi), i);\n";
    CHECK( !parseSystemSource( bad_ssfm, "stencil_bad_ssfm" ).ok(), "stencil in SSFM rejected" );

    const std::string bad_hook =
        "-- Matrices --\n"
        "psi : complex32 & state\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n"
        "-- Summation Hook --\n"
        "    out(psi)[i] = derivative_stencil_2d(in(psi), i);\n";
    CHECK( !parseSystemSource( bad_hook, "stencil_bad_hook" ).ok(), "stencil in summation hook rejected" );
}

// `-- Kernel SSFM Nonlinear -- auto`: the derived operator-split step.
static void unitSsfmAuto() {
    std::printf( "-- unit: SSFM 'auto' nonlinear block --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;
    const ScalarCatalog& cat = solverScalarCatalog();

    const auto diagnosticSays = []( const SystemParseResult& r, const std::string& needle ) {
        for ( const Diagnostic& d : r.diagnostics )
            if ( d.message.find( needle ) != std::string::npos ) return true;
        return false;
    };
    const auto declaresDt = []( const DSL::DslSource& src ) {
        for ( const DSL::DeclaredScalar& s : src.scalars )
            if ( s.name == "dt" ) return true;
        return false;
    };

    // nlse2d: one & fft component, so the auto step is an exponential.
    {
        const SystemParseResult r = parseSystemSource( kSystemSource_nlse2d, "nlse2d" );
        CHECK( r.ok(), "nlse2d parses" );
        if ( !r.ok() ) return;
        CHECK( r.document.hasSsfm(), "nlse2d declares the SSFM trio" );
        const MatrixDecl* psi = r.document.matrix( "psi" );
        CHECK( psi && psi->fft, "nlse2d psi carries & fft (SSFM spectrum scratch)" );
        const KernelBlock* block = r.document.kernel( KernelKind::SsfmNonlinear );
        CHECK( block && block->auto_body && block->body.empty(), "nlse2d SSFM nonlinear is 'auto'" );
        if ( block ) {
            const DSL::DslSource src = dslSourceFromKernelBlock( r.document, *block, cat );
            CHECK( src.body.find( "var phx_ssfm_in_psi = in_psi[i];" ) != std::string::npos,
                   "auto captures the component input" );
            CHECK( src.body.find( "cabs2(phx_ssfm_in_psi) > 0.0 ? cdiv(out_psi[i], phx_ssfm_in_psi)" )
                       != std::string::npos,
                   "auto divides the RHS by the field" );
            CHECK( src.body.find( "out_psi[i] = cmul(phx_ssfm_in_psi, cexp(cmul_scalar(phx_ssfm_rate_psi, dt)));" )
                       != std::string::npos,
                   "auto applies the diagonal propagator" );
            CHECK( src.body.find( "in_psi[i + 1]" ) == std::string::npos, "auto drops the x derivative term" );
            CHECK( src.body.find( "in_psi[i - row_stride]" ) == std::string::npos, "auto drops the y derivative term" );
            CHECK( declaresDt( src ), "auto declares dt for the propagation line" );
        }
    }

    // A source-free two-component system: the wavefunction takes the diagonal
    // (multiplicative) propagator, the reservoir the Euler branch, and every
    // hand-written neighbour read is dropped.
    {
        const std::string text =
            "-- Matrices --\n"
            "u : complex64 | complex32 & state & fft\n"
            "n : complex64 | complex32 & state\n"
            "-- Kernel --\n"
            "    var wf = in(u)[i];\n"
            "    var rv = in(n)[i];\n"
            "    out(u)[i] = cadd(cmi_conjugate(cmul_scalar(wf, cabs2(wf))), cadd(in(u)[i + 1], in(u)[i - 1]));\n"
            "    out(n)[i] = csub(in(n)[i], cadd(in(n)[i + row_stride], in(n)[i - row_stride]));\n"
            "-- Kernel SSFM Linear --\n"
            "    out(u)[i] = in(u)[i];\n"
            "-- Kernel SSFM Nonlinear --\n"
            "auto\n"
            "-- Kernel SSFM Independent --\n"
            "    out(u)[i] = in(u)[i];\n"
            "    out(n)[i] = in(n)[i];\n";
        const SystemParseResult r = parseSystemSource( text, "auto_twin" );
        CHECK( r.ok(), "synthetic twin system parses" );
        if ( r.ok() ) {
            const KernelBlock* block = r.document.kernel( KernelKind::SsfmNonlinear );
            CHECK( block && block->auto_body, "synthetic twin SSFM nonlinear is 'auto'" );
            if ( block ) {
                const DSL::DslSource src = dslSourceFromKernelBlock( r.document, *block, cat );
                CHECK( src.body.find( "var phx_ssfm_in_u = in_u[i];" ) != std::string::npos,
                       "auto captures the & fft component" );
                CHECK( src.body.find( "cdiv(out_u[i], phx_ssfm_in_u)" ) != std::string::npos,
                       "auto divides the RHS by the field (diagonal propagator)" );
                CHECK( src.body.find( "in_u[i + 1]" ) == std::string::npos
                           && src.body.find( "in_u[i - 1]" ) == std::string::npos,
                       "auto drops hand-written neighbour reads" );
                CHECK( src.body.find( "in_n[i + row_stride]" ) == std::string::npos,
                       "auto drops neighbour reads of a reservoir too" );
                CHECK( src.body.find( "out_n[i] = cadd(phx_ssfm_in_n, cmul_scalar(out_n[i], dt));" )
                           != std::string::npos,
                       "auto Euler-steps the reservoir" );
            }
        }
    }

    // gptetm's SSFM linear step is a HERMITIAN 2x2 rotation: both off-diagonals
    // must be present (c and conj(c)) and the angle must be real. Using the
    // same complex symbol twice made the propagator grow in k, which showed up
    // as a divergence within a handful of steps on a noisy initial condition.
    {
        const SystemParseResult r = parseSystemSource( kSystemSource_gptetm, "gptetm" );
        CHECK( r.ok(), "gptetm parses" );
        if ( r.ok() ) {
            const KernelBlock* lin = r.document.kernel( KernelKind::SsfmLinear );
            CHECK( lin != nullptr, "gptetm declares the SSFM linear block" );
            if ( lin ) {
                const DSL::DslSource src = dslSourceFromKernelBlock( r.document, *lin, cat );
                CHECK( src.body.find( "cconj(cross)" ) != std::string::npos,
                       "gptetm SSFM linear uses the conjugated cross symbol" );
                CHECK( src.body.find( "cos(angle)" ) != std::string::npos
                           && src.body.find( "sin(angle)" ) != std::string::npos,
                       "gptetm SSFM linear rotates by a real angle" );
                CHECK( src.body.find( "cexp" ) != std::string::npos,
                       "gptetm SSFM linear keeps the kinetic exponential" );
            }
        }
    }

    // `auto` is only legal on the SSFM nonlinear block.
    {
        const std::string compute_auto =
            "-- Matrices --\n"
            "a : complex32 & state\n"
            "-- Kernel --\n"
            "auto\n"
            "-- Kernel SSFM Linear --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Nonlinear --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Independent --\n"
            "out(a)[i] = in(a)[i];\n";
        const SystemParseResult r = parseSystemSource( compute_auto, "compute_auto" );
        CHECK( !r.ok() && diagnosticSays( r, "'auto' is only valid" ), "'auto' rejected in -- Kernel --" );

        const std::string independent_auto =
            "-- Matrices --\n"
            "a : complex32 & state\n"
            "-- Kernel --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Linear --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Nonlinear --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Independent --\n"
            "auto\n";
        const SystemParseResult r2 = parseSystemSource( independent_auto, "independent_auto" );
        CHECK( !r2.ok() && diagnosticSays( r2, "'auto' is only valid" ), "'auto' rejected in SSFM Independent" );
    }

    // `auto` needs the compute block to produce an RHS for every state.
    {
        const std::string unassigned =
            "-- Matrices --\n"
            "a : complex32 & state\n"
            "b : complex32 & state\n"
            "-- Kernel --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Linear --\n"
            "out(a)[i] = in(a)[i];\n"
            "out(b)[i] = in(b)[i];\n"
            "-- Kernel SSFM Nonlinear --\n"
            "auto\n"
            "-- Kernel SSFM Independent --\n"
            "out(a)[i] = in(a)[i];\n"
            "out(b)[i] = in(b)[i];\n";
        const SystemParseResult r = parseSystemSource( unassigned, "unassigned" );
        CHECK( !r.ok() && diagnosticSays( r, "never assigns out(b)" ),
               "'auto' rejected when the compute block skips a state" );
    }
}

static void unitDocumentKernel() {
    std::printf( "-- unit: system document kernel binding --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;

    // Accessor rewrite: comments and string literals are untouched, whitespace
    // around the accessor is tolerated, bare identifiers are not touched.
    {
        const std::string body =
            "// in(psi) stays\n"
            "var a = in(psi)[i]; /* out(n)[i] */\n"
            "var s = \"in(psi)\";\n"
            "var b = out(psi)[i];\n"
            "var index = in( n )[i];\n";
        const std::string rw = rewriteKernelAccessors( body );
        CHECK( rw.find( "// in(psi) stays" ) != std::string::npos, "accessor rewrite leaves line comments" );
        CHECK( rw.find( "/* out(n)[i] */" ) != std::string::npos, "accessor rewrite leaves block comments" );
        CHECK( rw.find( "\"in(psi)\"" ) != std::string::npos, "accessor rewrite leaves strings" );
        CHECK( rw.find( "var a = in_psi[i];" ) != std::string::npos, "in(psi) rewritten" );
        CHECK( rw.find( "var b = out_psi[i];" ) != std::string::npos, "out(psi) rewritten" );
        CHECK( rw.find( "var index = in_n[i];" ) != std::string::npos, "whitespace in accessor tolerated" );
    }

    // The embedded built-ins parse through the one system parser.
    const SystemParseResult gp = parseSystemSource( kSystemSource_gpscalar, "gpscalar" );
    const SystemParseResult te = parseSystemSource( kSystemSource_gptetm, "gptetm" );
    const SystemParseResult nlse = parseSystemSource( kSystemSource_nlse2d, "nlse2d" );
    CHECK( gp.ok(), "gpscalar embedded system parses" );
    CHECK( te.ok(), "gptetm embedded system parses" );
    CHECK( nlse.ok(), "nlse2d embedded system parses" );
    if ( !gp.ok() || !te.ok() || !nlse.ok() ) return;

    const ScalarCatalog& cat = solverScalarCatalog();
    const KernelBlock* compute = gp.document.kernel( KernelKind::Compute );
    CHECK( compute != nullptr, "gpscalar has a compute kernel block" );
    if ( compute ) {
        const DSL::DslSource src = dslSourceFromKernelBlock( gp.document, *compute, cat );
        const auto hasMatrix = []( const std::vector<DSL::DeclaredMatrix>& v, const std::string& n ) {
            for ( const DSL::DeclaredMatrix& m : v )
                if ( m.name == n ) return true;
            return false;
        };
        const auto hasScalar = [&]( const std::string& n ) {
            for ( const DSL::DeclaredScalar& s : src.scalars )
                if ( s.name == n ) return true;
            return false;
        };
        CHECK( hasMatrix( src.inputs, "in_psi" ), "compute input in_psi" );
        CHECK( hasMatrix( src.inputs, "in_n" ), "compute input in_n" );
        CHECK( hasMatrix( src.outputs, "out_psi" ), "compute output out_psi" );
        CHECK( hasMatrix( src.inputs, "pump" ), "bare pump matrix" );
        CHECK( hasScalar( "m_eff_scaled" ) && hasScalar( "g_c" ) && hasScalar( "w" ),
               "compute scalars declared from the catalog" );
        CHECK( !hasScalar( "L_x" ), "unreferenced catalog scalars omitted" );

        // Emit with every feature flag on so each #if block is exercised.
        DSL::EmitConfig cfg;
        cfg.kernel_name = "gpscalar_compute";
        cfg.ceiling = DSL::PrecisionCeiling::FP32;
        cfg.geometry = { 64, 64, 1, 1, 66 };
        cfg.bake_set["w"] = "0.5";
        cfg.flag_defines = { { "PHOENIX_USE_TETM", "0" }, { "PHOENIX_USE_RESERVOIR", "1" },
                             { "PHOENIX_USE_PUMP", "1" }, { "PHOENIX_USE_PULSE", "1" },
                             { "PHOENIX_USE_POTENTIAL", "1" }, { "PHOENIX_USE_STOCHASTIC", "1" } };
        const DSL::DslKernel k = DSL::emitKernel( src, cfg );
        CHECK( k.source.find( "StructuredBuffer<complex<float>> in_psi" ) != std::string::npos, "emitted in_psi param" );
        CHECK( k.source.find( "RWStructuredBuffer<complex<float>> out_psi" ) != std::string::npos, "emitted out_psi param" );
        CHECK( k.source.find( "StructuredBuffer<complex<float>> in_n" ) != std::string::npos, "emitted in_n param" );
        CHECK( k.source.find( "StructuredBuffer<float> pump" ) != std::string::npos, "emitted bare pump param" );
        CHECK( k.source.find( "arguments.float32" ) != std::string::npos, "scalars vector-loaded" );
        CHECK( k.source.find( "in_psi[i]" ) != std::string::npos, "accessor body rewritten" );
    }

    // gptetm compute carries the twin accessors and bare twin envelopes.
    if ( const KernelBlock* tc = te.document.kernel( KernelKind::Compute ) ) {
        const DSL::DslSource src = dslSourceFromKernelBlock( te.document, *tc, cat );
        const auto has = []( const std::vector<DSL::DeclaredMatrix>& v, const std::string& n ) {
            for ( const DSL::DeclaredMatrix& m : v )
                if ( m.name == n ) return true;
            return false;
        };
        CHECK( has( src.inputs, "in_psi_plus" ) && has( src.inputs, "in_psi_minus" ), "gptetm twin inputs" );
        CHECK( has( src.outputs, "out_psi_plus" ) && has( src.outputs, "out_psi_minus" ), "gptetm twin outputs" );
        CHECK( has( src.inputs, "pump_plus" ) && has( src.inputs, "pump_minus" ), "gptetm bare twin pump" );
    }

    // The built-ins declare the full SSFM set (capability gate).
    CHECK( gp.document.hasSsfm() && te.document.hasSsfm() && nlse.document.hasSsfm(),
           "all built-ins declare the three SSFM blocks" );

    // The step verbs iterate the declared state component list.
    // A 1-component and an N-component system must emit distinct binding sets
    // (and hence distinct compiled variants). The component count is part of
    // the KernelRuntime cache key; the emitted source differing is the host-side
    // proxy for that identity.
    CHECK( gp.document.stateMatrices().size() == 2, "gpscalar has two state components" );
    CHECK( te.document.stateMatrices().size() == 4, "gptetm has four state components" );
    {
        const std::string one =
            "-- Matrices --\n"
            "a : complex32 & state\n"
            "-- Kernel --\n"
            "    out(a)[i] = in(a)[i];\n";
        const std::string three =
            "-- Matrices --\n"
            "a : complex32 & state\n"
            "b : complex32 & state\n"
            "c : complex32 & state\n"
            "-- Kernel --\n"
            "    out(a)[i] = in(a)[i] + in(b)[i] + in(c)[i];\n"
            "    out(b)[i] = in(b)[i];\n"
            "    out(c)[i] = in(c)[i];\n";
        const SystemParseResult r1 = parseSystemSource( one, "one" );
        const SystemParseResult r3 = parseSystemSource( three, "three" );
        CHECK( r1.ok() && r3.ok(), "1- and 3-component systems parse" );
        if ( r1.ok() && r3.ok() ) {
            CHECK( !r1.document.hasSsfm(), "a system without SSFM blocks reports no SSFM capability" );
            const KernelBlock* k1 = r1.document.kernel( KernelKind::Compute );
            const KernelBlock* k3 = r3.document.kernel( KernelKind::Compute );
            CHECK( k1 && k3, "both synthetic systems have a compute kernel" );
            if ( k1 && k3 ) {
                const DSL::DslSource s1 = dslSourceFromKernelBlock( r1.document, *k1, cat );
                const DSL::DslSource s3 = dslSourceFromKernelBlock( r3.document, *k3, cat );
                const auto has = []( const std::vector<DSL::DeclaredMatrix>& v, const std::string& n ) {
                    for ( const DSL::DeclaredMatrix& m : v )
                        if ( m.name == n ) return true;
                    return false;
                };
                CHECK( r1.document.stateMatrices().size() == 1, "1-component state list" );
                CHECK( r3.document.stateMatrices().size() == 3, "3-component state list" );
                CHECK( has( s1.inputs, "in_a" ) && has( s1.outputs, "out_a" ), "1-component bindings" );
                CHECK( has( s3.inputs, "in_a" ) && has( s3.inputs, "in_b" ) && has( s3.inputs, "in_c" ),
                       "3-component inputs" );
                CHECK( has( s3.outputs, "out_a" ) && has( s3.outputs, "out_b" ) && has( s3.outputs, "out_c" ),
                       "3-component outputs" );
                DSL::EmitConfig c1;
                c1.kernel_name = "one";
                c1.ceiling = DSL::PrecisionCeiling::FP32;
                c1.geometry = { 32, 32, 1, 1, 34 };
                DSL::EmitConfig c3 = c1;
                c3.kernel_name = "three";
                CHECK( DSL::emitKernel( s1, c1 ).source != DSL::emitKernel( s3, c3 ).source,
                       "1- and 3-component emitted sources differ" );
            }
        }
    }

    // A non-state accessor is a clear parse error.
    {
        const std::string bad =
            "-- Matrices --\n"
            "psi : complex32 & state\n"
            "aux : complex32 & auxiliary\n"
            "-- Kernel --\n"
            "    out(aux)[i] = in(psi)[i];\n";
        const SystemParseResult r = parseSystemSource( bad, "bad" );
        CHECK( !r.ok(), "non-state accessor rejected" );
        bool found = false;
        for ( const Diagnostic& d : r.diagnostics )
            if ( d.message.find( "only valid for a state matrix" ) != std::string::npos ) found = true;
        CHECK( found, "non-state accessor diagnostic" );
    }
}

// A synthetic explicit RK tableau with `s` stages: stage st is built from
// K1..K(st-1) with equal coefficients, solution weights 1/s. Enough to drive
// the fused emitter's codegen for any stage count (the physics is irrelevant
// here; the emitted structure is what is checked).
static PHOENIX::SchemeSpec syntheticFixedScheme( int s ) {
    using namespace PHOENIX;
    SchemeSpec spec;
    spec.tableau.order = 1;
    spec.tableau.c.assign( std::size_t( s ), 0.0 );
    spec.tableau.a.assign( std::size_t( s ) + 1, {} );
    for ( int i = 0; i < s; ++i ) spec.tableau.c[std::size_t( i )] = double( i ) / double( s );
    for ( int st = 2; st <= s; ++st )
        spec.tableau.a[std::size_t( st )].assign( std::size_t( st - 1 ), 1.0 / double( st - 1 ) );
    spec.tableau.b.assign( std::size_t( s ), 1.0 / double( s ) );
    return spec;
}

// Host-only: the fused emitter produces a body with the expected shared tiles,
// tile-local index model and fused geometry for every built-in system and a
// range of stage counts, and rejects adaptive plans.
static void unitFusedEmitter() {
    std::printf( "-- unit: fused RK emitter --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;
    const ScalarCatalog& cat = solverScalarCatalog();

    struct Sys { const char* name; const char* text; };
    const Sys systems[] = {
        { "gpscalar", kSystemSource_gpscalar },
        { "gptetm", kSystemSource_gptetm },
        { "nlse2d", kSystemSource_nlse2d },
    };
    const std::map<std::string, std::string> flags = {
        { "PHOENIX_USE_TETM", "1" }, { "PHOENIX_USE_RESERVOIR", "1" }, { "PHOENIX_USE_PUMP", "1" },
        { "PHOENIX_USE_PULSE", "1" }, { "PHOENIX_USE_POTENTIAL", "1" }, { "PHOENIX_USE_STOCHASTIC", "1" } };
    const std::map<std::string, int> guards = {
        { "PHOENIX_USE_TETM", 1 }, { "PHOENIX_USE_RESERVOIR", 1 }, { "PHOENIX_USE_PUMP", 1 },
        { "PHOENIX_USE_PULSE", 1 }, { "PHOENIX_USE_POTENTIAL", 1 }, { "PHOENIX_USE_STOCHASTIC", 1 } };
    const int stage_counts[] = { 2, 3, 4, 6, 13 };

    for ( const Sys& sys : systems ) {
        const SystemParseResult r = parseSystemSource( sys.text, sys.name );
        CHECK( r.ok(), ( std::string( sys.name ) + " parses for the fused emitter" ).c_str() );
        if ( !r.ok() ) continue;
        const KernelBlock* block = r.document.kernel( KernelKind::Compute );
        CHECK( block != nullptr, ( std::string( sys.name ) + " has a compute block" ).c_str() );
        if ( !block ) continue;
        const DSL::DslSource physics = dslSourceFromKernelBlock( r.document, *block, cat );

        for ( int s : stage_counts ) {
            const SchemeSpec spec = syntheticFixedScheme( s );
            const int halo = spec.maxStage();

            DSL::FusedOptions o;
            o.physics = physics;
            o.plan = buildPlan( spec, false );
            o.flags = flags;
            o.subgrid_N_c = 32;
            o.subgrid_N_r = 32;
            o.halo = halo;
            o.row_offset = 32 + 2 * halo;
            o.tile_c = 2;
            o.tile_r = 2;
            o.ceiling = DSL::PrecisionCeiling::FP32;
            for ( int mi : r.document.stateMatrices() ) {
                const MatrixDecl& m = r.document.matrices[std::size_t( mi )];
                DSL::FusedComponent c;
                c.name = m.name;
                c.types = m.types;
                applySummationHook( r.document, cat, guards, m.name, c.hook );
                o.components.push_back( std::move( c ) );
            }

            const std::string label = std::string( sys.name ) + " S" + std::to_string( s );
            try {
                const DSL::FusedSpec f = DSL::emitFusedSource( o );
                CHECK( !f.source.body.empty(), ( label + " emits a body" ).c_str() );
                CHECK( f.geometry.stages == s, ( label + " stage count" ).c_str() );
                CHECK( f.geometry.tw == 2 + 2 * halo && f.geometry.th == 2 + 2 * halo,
                       ( label + " tile extent" ).c_str() );
                CHECK( f.source.body.find( "cur_" ) != std::string::npos, ( label + " has cur tiles" ).c_str() );
                CHECK( f.source.body.find( "phx_li" ) != std::string::npos, ( label + " uses the tile-local index" ).c_str() );
                CHECK( f.source.body.find( "k1_" ) != std::string::npos, ( label + " has K tiles" ).c_str() );

                // Through the real emitter: the fused skeleton defines and the
                // groupshared tiles must appear, and the arguments struct must
                // carry `dt` (the fused update step).
                DSL::EmitConfig cfg;
                cfg.kernel_name = "fused_" + std::string( sys.name ) + "_" + std::to_string( s );
                cfg.ceiling = DSL::PrecisionCeiling::FP32;
                cfg.geometry = { 32, 32, halo, 0, 32 + 2 * halo };
                cfg.kind = DSL::SkeletonKind::Fused;
                cfg.fused_tile_c = f.geometry.tile_c;
                cfg.fused_tile_r = f.geometry.tile_r;
                cfg.fused_blocks_c = f.geometry.blocks_c;
                cfg.fused_blocks_r = f.geometry.blocks_r;
                cfg.fused_stages = f.geometry.stages;
                cfg.flag_defines = flags;
                const DSL::DslKernel k = DSL::emitKernel( f.source, cfg );
                CHECK( k.source.find( "PHOENIX_FUSED_TW " ) != std::string::npos,
                       ( label + " emits PHOENIX_FUSED_TW" ).c_str() );
                CHECK( k.source.find( "groupshared complex<float> cur_" ) != std::string::npos,
                       ( label + " emits groupshared cur tiles" ).c_str() );
                CHECK( k.source.find( "arguments.float32" ) != std::string::npos,
                       ( label + " vector-loads dt" ).c_str() );
            } catch ( const std::exception& e ) {
                CHECK( false, ( label + ": " + e.what() ).c_str() );
            }
        }

        // Adaptive plans are rejected by the fused emitter (fixed-step only).
        {
            SchemeSpec a = syntheticFixedScheme( 4 );
            a.adaptive = true;
            a.shape = EmbeddedShape::NoExtraStage;
            a.tableau.b_hat = a.tableau.b;
            DSL::FusedOptions o;
            o.physics = physics;
            o.plan = buildPlan( a, true );
            o.flags = flags;
            o.subgrid_N_c = 32;
            o.subgrid_N_r = 32;
            o.halo = a.maxStage();
            o.row_offset = 32 + 2 * o.halo;
            o.tile_c = 2;
            o.tile_r = 2;
            CHECK_THROWS( DSL::emitFusedSource( o ),
                          ( std::string( sys.name ) + " adaptive fused plan rejected" ).c_str() );
        }
    }
    // Radius-2 stencil: the tile halo must be stages*radius and each stage's
    // valid region shrinks by `radius` rings, not one. This is the emitter side
    // of the RK4 8,6,4,2 input-ring contract.
    {
        const std::string src_text =
            "-- Matrices --\n"
            "psi : complex64 | complex32 & state & output\n"
            "-- Kernel --\n"
            "    out(psi)[i] = derivative_stencil_2d_9cell_4th(in(psi), i);\n";
        const SystemParseResult r = parseSystemSource( src_text, "stencil_r2_fused" );
        CHECK( r.ok(), "radius-2 fused system parses" );
        if ( r.ok() ) {
            const KernelBlock* block = r.document.kernel( KernelKind::Compute );
            CHECK( block != nullptr, "radius-2 fused system has a compute block" );
            if ( block ) {
                const DSL::DslSource physics = dslSourceFromKernelBlock( r.document, *block, cat, "5cell" );
                const SchemeSpec spec = syntheticFixedScheme( 4 );
                DSL::FusedOptions o;
                o.physics = physics;
                o.plan = buildPlan( spec, false );
                o.flags = flags;
                o.subgrid_N_c = 32;
                o.subgrid_N_r = 32;
                o.halo = 8; // 4 stages * radius 2
                o.row_offset = 32 + 2 * 8;
                o.tile_c = 2;
                o.tile_r = 2;
                o.stencil_radius = 2;
                o.ceiling = DSL::PrecisionCeiling::FP32;
                for ( int mi : r.document.stateMatrices() ) {
                    const MatrixDecl& m = r.document.matrices[std::size_t( mi )];
                    DSL::FusedComponent c;
                    c.name = m.name;
                    c.types = m.types;
                    o.components.push_back( std::move( c ) );
                }
                const DSL::FusedSpec f = DSL::emitFusedSource( o );
                CHECK( f.geometry.stencil_radius == 2, "radius-2 fused geometry records the radius" );
                CHECK( f.geometry.tw == 2 + 2 * 8, "radius-2 fused tile halo" );
                CHECK( f.source.body.find( "phx_sy >= 2" ) != std::string::npos, "K1 shrink = r" );
                CHECK( f.source.body.find( "phx_sy >= 4" ) != std::string::npos, "K2 shrink = 2r" );
                CHECK( f.source.body.find( "phx_sy >= 6" ) != std::string::npos, "K3 shrink = 3r" );
                CHECK( f.source.body.find( "phx_sy >= 8" ) != std::string::npos, "K4/final shrink = Sr" );
                // H < S*r must be refused: the first stage would read outside the
                // loaded tile (and, in a real run, outside the padded buffer).
                o.halo = 7;
                o.row_offset = 32 + 2 * 7;
                CHECK_THROWS( DSL::emitFusedSource( o ), "radius-2 fused requires halo >= S*r" );
            }
        }
    }
}

#ifdef PHOENIX_BACKEND_CUDA
// Emit + compile (slangc -> NVRTC) every document kernel family for both
// built-in systems. This is the per-family compile gate: a body
// or accessor-resolution change that breaks a family fails here, not at run
// time. All feature flags are on so every #if block is compiled.
static void compileDocumentKernels( const Device& dev ) {
    std::printf( "-- device: system-document kernel emit + compile --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;
    const ScalarCatalog& cat = solverScalarCatalog();

    struct SystemFixture {
        const char* name;
        const char* text;
    };
    const SystemFixture systems[] = {
        { "gpscalar", kSystemSource_gpscalar },
        { "gptetm", kSystemSource_gptetm },
        { "nlse2d", kSystemSource_nlse2d },
    };
    const KernelKind kinds[] = { KernelKind::Compute, KernelKind::SsfmLinear,
                                 KernelKind::SsfmNonlinear, KernelKind::SsfmIndependent };
    const char* kind_names[] = { "compute", "ssfm_linear", "ssfm_nonlinear", "ssfm_independent" };

    for ( const SystemFixture& sys : systems ) {
        const SystemParseResult r = parseSystemSource( sys.text, sys.name );
        CHECK( r.ok(), ( std::string( sys.name ) + " parses" ).c_str() );
        if ( !r.ok() ) continue;
        for ( int ki = 0; ki < 4; ++ki ) {
            const KernelBlock* block = r.document.kernel( kinds[ki] );
            if ( !block ) continue;
            const DSL::DslSource src = dslSourceFromKernelBlock( r.document, *block, cat );
            const bool ssfm = ( kinds[ki] != KernelKind::Compute );
            // Both precision ceilings: fp64 is the one that catches untyped
            // literals smuggled into a generic (cmul_scalar / cexp) call.
            const DSL::PrecisionCeiling ceilings[] = { DSL::PrecisionCeiling::FP32,
                                                       DSL::PrecisionCeiling::FP64 };
            for ( const DSL::PrecisionCeiling ceiling : ceilings ) {
                DSL::EmitConfig cfg;
                cfg.kernel_name = std::string( sys.name ) + "_" + kind_names[ki];
                cfg.ceiling = ceiling;
                cfg.geometry = ssfm ? PHOENIX::DSL::GridGeometry{ 96, 96, 0, 0, 96 }
                                    : PHOENIX::DSL::GridGeometry{ 96, 96, 1, 1, 98 };
                cfg.bake_set["w"] = "0.5";
                cfg.flag_defines = { { "PHOENIX_USE_TETM", "1" }, { "PHOENIX_USE_RESERVOIR", "1" },
                                     { "PHOENIX_USE_PUMP", "1" }, { "PHOENIX_USE_PULSE", "1" },
                                     { "PHOENIX_USE_POTENTIAL", "1" }, { "PHOENIX_USE_STOCHASTIC", "1" } };
                const std::string precision =
                    ceiling == DSL::PrecisionCeiling::FP64 ? " fp64" : " fp32";
                const std::string label = std::string( "doc " ) + sys.name + " " + kind_names[ki] + precision;
                try {
                    const DSL::DslKernel k = DSL::emitKernel( src, cfg );
                    (void)compileKernel( dev, k, "doc_" + std::string( sys.name ) + "_" + kind_names[ki] + precision );
                    CHECK( true, ( label + " emits + compiles" ).c_str() );
                } catch ( const std::exception& e ) {
                    CHECK( false, ( label + ": " + e.what() ).c_str() );
                }
            }
        }

        // The system summation hook must emit + compile for every
        // wavefunction component and every reservoir/stochastic combination.
        const std::map<std::string, int> combos[] = {
            { { "PHOENIX_USE_RESERVOIR", 1 }, { "PHOENIX_USE_STOCHASTIC", 1 } },
            { { "PHOENIX_USE_RESERVOIR", 0 }, { "PHOENIX_USE_STOCHASTIC", 1 } },
            { { "PHOENIX_USE_RESERVOIR", 1 }, { "PHOENIX_USE_STOCHASTIC", 0 } },
        };
        for ( int ci : r.document.stateMatrices() ) {
            const MatrixDecl& m = r.document.matrices[(std::size_t)ci];
            if ( m.name == "n" || m.name.rfind( "n_", 0 ) == 0 ) continue; // wavefunctions only
            int combo = 0;
            for ( const auto& guards : combos ) {
                DSL::SummationOptions opts;
                opts.weights = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
                opts.mode = DSL::SummationMode::SumToInput;
                opts.elements_per_thread = DSL::kSummationElementsPerThread;
                applySummationHook( r.document, cat, guards, m.name, opts );
                DSL::EmitConfig cfg;
                cfg.kernel_name = "doc_" + std::string( sys.name ) + "_sum_hook_" + std::to_string( combo );
                cfg.ceiling = DSL::PrecisionCeiling::FP32;
                cfg.geometry = { 96, 96, 1, 1, 98 };
                cfg.elements_per_thread = opts.elements_per_thread;
                cfg.bake_set = DSL::emitSummationSource( opts ).baked_weights;
                for ( const auto& [g, v] : guards ) cfg.flag_defines[g] = v ? "1" : "0";
                const std::string label = std::string( "doc " ) + sys.name + " sum hook " + m.name
                                        + " combo" + std::to_string( combo );
                try {
                    const DSL::DslKernel k = DSL::emitKernel( DSL::emitSummationSource( opts ).source, cfg );
                    (void)compileKernel( dev, k, "doc_" + std::string( sys.name ) + "_sumhook_"
                                                     + m.name + "_" + std::to_string( combo ) );
                    CHECK( true, ( label + " emits + compiles" ).c_str() );
                } catch ( const std::exception& e ) {
                    CHECK( false, ( label + ": " + e.what() ).c_str() );
                }
                ++combo;
            }
        }
    }
}
// Emit + compile (slangc -> NVRTC) the fused-RK kernel for every state count a
// fixed-step scheme can produce (2..6 stages) on every built-in system, and
// verify that an oversized scheme (NSRK78, 13 stages) reports the shared-memory
// fallback instead of emitting an unbuildable kernel.
static void compileFusedKernels( const Device& dev ) {
    std::printf( "-- device: fused-RK kernel emit + compile --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;
    const ScalarCatalog& cat = solverScalarCatalog();

    struct Sys { const char* name; const char* text; };
    const Sys systems[] = {
        { "gpscalar", kSystemSource_gpscalar },
        { "gptetm", kSystemSource_gptetm },
        { "nlse2d", kSystemSource_nlse2d },
    };
    const std::map<std::string, std::string> flags = {
        { "PHOENIX_USE_TETM", "1" }, { "PHOENIX_USE_RESERVOIR", "1" }, { "PHOENIX_USE_PUMP", "1" },
        { "PHOENIX_USE_PULSE", "1" }, { "PHOENIX_USE_POTENTIAL", "1" }, { "PHOENIX_USE_STOCHASTIC", "1" } };
    const std::map<std::string, int> guards = {
        { "PHOENIX_USE_TETM", 1 }, { "PHOENIX_USE_RESERVOIR", 1 }, { "PHOENIX_USE_PUMP", 1 },
        { "PHOENIX_USE_PULSE", 1 }, { "PHOENIX_USE_POTENTIAL", 1 }, { "PHOENIX_USE_STOCHASTIC", 1 } };

    for ( const Sys& sys : systems ) {
        const SystemParseResult r = parseSystemSource( sys.text, sys.name );
        if ( !r.ok() ) { CHECK( false, ( std::string( sys.name ) + " parses" ).c_str() ); continue; }
        const KernelBlock* block = r.document.kernel( KernelKind::Compute );
        if ( !block ) { CHECK( false, ( std::string( sys.name ) + " compute block" ).c_str() ); continue; }
        const DSL::DslSource physics = dslSourceFromKernelBlock( r.document, *block, cat );

        const auto buildOpts = [&]( int s, int tile, DSL::FusedOptions& o ) {
            const SchemeSpec spec = syntheticFixedScheme( s );
            o.physics = physics;
            o.plan = buildPlan( spec, false );
            o.flags = flags;
            o.subgrid_N_c = 32;
            o.subgrid_N_r = 32;
            o.halo = spec.maxStage();
            o.row_offset = 32 + 2 * o.halo;
            o.tile_c = tile;
            o.tile_r = tile;
            o.ceiling = DSL::PrecisionCeiling::FP32;
            for ( int mi : r.document.stateMatrices() ) {
                const MatrixDecl& m = r.document.matrices[std::size_t( mi )];
                DSL::FusedComponent c;
                c.name = m.name;
                c.types = m.types;
                applySummationHook( r.document, cat, guards, m.name, c.hook );
                o.components.push_back( std::move( c ) );
            }
        };

        for ( int s : { 2, 3, 4, 6 } ) {
            DSL::FusedOptions o;
            buildOpts( s, 1, o );
            const std::string label = std::string( "fused " ) + sys.name + " S" + std::to_string( s );
            try {
                const DSL::FusedSpec f = DSL::emitFusedSource( o );
                CHECK( f.geometry.fits, ( label + " fits the shared budget" ).c_str() );
                DSL::EmitConfig cfg;
                cfg.kernel_name = "fused_" + std::string( sys.name ) + "_" + std::to_string( s );
                cfg.ceiling = DSL::PrecisionCeiling::FP32;
                cfg.geometry = { 32, 32, o.halo, 0, 32 + 2 * o.halo };
                cfg.kind = DSL::SkeletonKind::Fused;
                cfg.fused_tile_c = f.geometry.tile_c;
                cfg.fused_tile_r = f.geometry.tile_r;
                cfg.fused_blocks_c = f.geometry.blocks_c;
                cfg.fused_blocks_r = f.geometry.blocks_r;
                cfg.fused_stages = f.geometry.stages;
                cfg.flag_defines = flags;
                const DSL::DslKernel k = DSL::emitKernel( f.source, cfg );
                (void)compileKernel( dev, k, cfg.kernel_name );
                CHECK( true, ( label + " emits + compiles" ).c_str() );
            } catch ( const std::exception& e ) {
                CHECK( false, ( label + ": " + e.what() ).c_str() );
            }
        }

        // NSRK78 (13 stages) cannot fit the static groupshared budget; the
        // emitter must report that (the host then falls back to sequential)
        // rather than hand the compiler an unbuildable kernel.
        {
            DSL::FusedOptions o;
            buildOpts( 13, 2, o );
            try {
                const DSL::FusedSpec f = DSL::emitFusedSource( o );
                CHECK( !f.geometry.fits, ( std::string( "fused " ) + sys.name
                                          + " S13 reports the fallback" ).c_str() );
            } catch ( const std::exception& e ) {
                CHECK( false, ( std::string( "fused " ) + sys.name + " S13: " + e.what() ).c_str() );
            }
        }
    }

    // Radius-2 fused-RK: the tile halo must be stages*radius (8 for RK4) and
    // each stage's region must shrink by 2 rings. Emit AND compile it, so a
    // guard/geometry regression fails here rather than at run time.
    {
        const std::string text =
            "-- Matrices --\n"
            "psi : complex64 | complex32 & state & output\n"
            "-- Kernel --\n"
            "    out(psi)[i] = derivative_stencil_2d_9cell_4th(in(psi), i);\n";
        const SystemParseResult r = parseSystemSource( text, "stencil_r2_fused_dev" );
        CHECK( r.ok(), "radius-2 fused device system parses" );
        if ( r.ok() ) {
            const KernelBlock* block = r.document.kernel( KernelKind::Compute );
            CHECK( block != nullptr, "radius-2 fused device compute block" );
            if ( block ) {
                const DSL::DslSource physics = dslSourceFromKernelBlock( r.document, *block, cat );
                const SchemeSpec spec = syntheticFixedScheme( 4 );
                DSL::FusedOptions o;
                o.physics = physics;
                o.plan = buildPlan( spec, false );
                o.flags = flags;
                o.subgrid_N_c = 32;
                o.subgrid_N_r = 32;
                o.halo = 8;
                o.row_offset = 32 + 2 * 8;
                o.tile_c = 2;
                o.tile_r = 2;
                o.stencil_radius = 2;
                o.ceiling = DSL::PrecisionCeiling::FP32;
                for ( int mi : r.document.stateMatrices() ) {
                    const MatrixDecl& m = r.document.matrices[std::size_t( mi )];
                    DSL::FusedComponent c;
                    c.name = m.name;
                    c.types = m.types;
                    o.components.push_back( std::move( c ) );
                }
                try {
                    const DSL::FusedSpec f = DSL::emitFusedSource( o );
                    DSL::EmitConfig cfg;
                    cfg.kernel_name = "fused_stencil_r2_dev";
                    cfg.ceiling = DSL::PrecisionCeiling::FP32;
                    cfg.geometry = { 32, 32, 8, 0, 32 + 2 * 8 };
                    cfg.kind = DSL::SkeletonKind::Fused;
                    cfg.fused_tile_c = f.geometry.tile_c;
                    cfg.fused_tile_r = f.geometry.tile_r;
                    cfg.fused_blocks_c = f.geometry.blocks_c;
                    cfg.fused_blocks_r = f.geometry.blocks_r;
                    cfg.fused_stages = f.geometry.stages;
                    cfg.flag_defines = flags;
                    const DSL::DslKernel k = DSL::emitKernel( f.source, cfg );
                    (void)compileKernel( dev, k, "fused_stencil_r2_dev" );
                    CHECK( true, "radius-2 fused stencil emits + compiles" );
                } catch ( const std::exception& e ) {
                    CHECK( false, ( std::string( "radius-2 fused stencil: " ) + e.what() ).c_str() );
                }
            }
        }
    }
}

// Built-in stencil device round-trip: go through the REAL path (system parser ->
// kernel binding -> emitter -> slangc -> NVRTC), run on a padded grid and compare
// every computed cell against the analytic derivative of a polynomial. The
// polynomial is continued into the halo, so the interior-border cells can only
// match if the kernel reads the correct halo cells (the whole point of a
// radius-2 stencil's two-ring halo). ch walks the actual stage chain
// (H - s*radius), so the launch/border geometry of every stage is covered.
static void roundTripStencils( const Device& dev ) {
    std::printf( "-- device: built-in stencil cell/halo round-trip --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;

    auto dbl = []( double v ) {
        std::ostringstream os;
        os.precision( 17 );
        os << v;
        std::string s = os.str();
        if ( s.find( '.' ) == std::string::npos && s.find( 'e' ) == std::string::npos
             && s.find( 'E' ) == std::string::npos )
            s += ".0";
        // Slang's default float literal is fp32; `lf` keeps the baked fp64
        // constants exact (the same suffix the summation emitter uses).
        s += "lf";
        return s;
    };

    enum class Field { Quadratic, Quartic, MixedProduct };
    struct Case {
        const char* name;
        const char* call;
        const char* selector;
        int radius;
        int order;      // 2 -> quadratic is exact; 4 -> quartic is exact
        Field field;
    };
    const Case cases[] = {
        { "2d_5cell", "derivative_stencil_2d_5cell(in(psi), i)", "5cell", 1, 2, Field::Quadratic },
        { "2d_9cell", "derivative_stencil_2d_9cell(in(psi), i)", "5cell", 1, 2, Field::Quadratic },
        { "2d_9cell_4th", "derivative_stencil_2d_9cell_4th(in(psi), i)", "5cell", 2, 4, Field::Quartic },
        { "1d_x_3cell", "derivative_stencil_1d_x_3cell(in(psi), i)", "5cell", 1, 2, Field::Quadratic },
        { "1d_x_5cell", "derivative_stencil_1d_x_5cell(in(psi), i)", "5cell", 2, 4, Field::Quartic },
        { "1d_y_3cell", "derivative_stencil_1d_y_3cell(in(psi), i)", "5cell", 1, 2, Field::Quadratic },
        { "1d_y_5cell", "derivative_stencil_1d_y_5cell(in(psi), i)", "5cell", 2, 4, Field::Quartic },
        { "mixed_dxdy", "mixed_derivative_2d_dxdy(in(psi), i)", "5cell", 1, 2, Field::MixedProduct },
        { "mixed_dydx", "mixed_derivative_2d_dydx(in(psi), i)", "5cell", 1, 2, Field::MixedProduct },
        { "hamilton_2d_5cell", "hamilton_2d(in(psi), i, pref)", "5cell", 1, 2, Field::Quadratic },
        { "hamilton_2d_9cell_4th", "hamilton_2d(in(psi), i, pref)", "9cell4th", 2, 4, Field::Quartic },
    };

    const int n = 8;
    const double dx = 0.7;
    const double dy = 0.4;
    const double A = 1.0 / ( dx * dx );
    const double B = 1.0 / ( dy * dy );
    const double pref = 2.5;
    const double tol = 1e-9;

    for ( const Case& c : cases ) {
        const std::string source =
            "-- Parameters --\n"
            "pref : float64 | float32 = 2.5\n"
            "-- Matrices --\n"
            "psi : complex64 | complex32 & state & output\n"
            "-- Kernel --\n"
            "    out(psi)[i] = " + std::string( c.call ) + ";\n";
        const SystemParseResult r = parseSystemSource( source, std::string( "stencil_" ) + c.name );
        CHECK( r.ok(), ( std::string( "stencil " ) + c.name + " system parses" ).c_str() );
        if ( !r.ok() ) continue;
        const KernelBlock* block = r.document.kernel( KernelKind::Compute );
        CHECK( block != nullptr, ( std::string( "stencil " ) + c.name + " has a compute block" ).c_str() );
        if ( !block ) continue;

        const DSL::DslSource src = dslSourceFromKernelBlock(
            r.document, *block, solverScalarCatalog(), c.selector );
        CHECK( src.body.find( "derivative_stencil" ) == std::string::npos
                   && src.body.find( "hamilton_2d" ) == std::string::npos,
               ( std::string( "stencil " ) + c.name + " call expanded" ).c_str() );

        const int H = 3 * c.radius;
        const int row_offset = n + 2 * H;
        const size_t padded = size_t( row_offset ) * row_offset;
        for ( int stage = 1; stage <= 3; ++stage ) {
            const int ch = H - stage * c.radius; // r=1 -> 2,1,0 ; r=2 -> 4,2,0

            DSL::EmitConfig cfg;
            cfg.kernel_name = std::string( "stencil_" ) + c.name + "_s" + std::to_string( stage );
            cfg.ceiling = DSL::PrecisionCeiling::FP64;
            cfg.geometry = { n, n, H, ch, row_offset };
            cfg.bake_set = { { "one_over_dx2", dbl( A ) },
                             { "one_over_dy2", dbl( B ) },
                             { "m2_over_dx2_p_dy2", dbl( -2.0 * ( A + B ) ) },
                             { "dx", dbl( dx ) },
                             { "dy", dbl( dy ) },
                             { "pref", dbl( pref ) } };
            const DSL::DslKernel k = DSL::emitKernel( src, cfg );
            const CompiledKernel ck = compileKernel( dev, k, cfg.kernel_name );

            std::vector<D2> host_in( padded );
            for ( int row = 0; row < row_offset; ++row ) {
                for ( int col = 0; col < row_offset; ++col ) {
                    const double x = double( col - H ) * dx;
                    const double y = double( row - H ) * dy;
                    double f = 0.0;
                    if ( c.field == Field::Quadratic ) f = x * x + y * y;
                    else if ( c.field == Field::Quartic ) f = x * x * x * x + y * y * y * y;
                    else f = x * x * y * y;
                    host_in[size_t( row ) * row_offset + col] = D2{ f, 0.5 * f };
                }
            }

            void* in_dev = nullptr;
            void* out_dev = nullptr;
            cudaCheck( cudaMalloc( &in_dev, padded * sizeof( D2 ) ), "malloc stencil in" );
            cudaCheck( cudaMalloc( &out_dev, padded * sizeof( D2 ) ), "malloc stencil out" );
            cudaCheck( cudaMemset( out_dev, 0x5A, padded * sizeof( D2 ) ), "poison stencil out" );
            cudaCheck( cudaMemcpy( in_dev, host_in.data(), padded * sizeof( D2 ), cudaMemcpyHostToDevice ),
                       "copy stencil in" );

            OwnedArgVectors owned;
            auto plan = makeLaunchPlan( k, { { "in_psi", in_dev }, { "out_psi", out_dev } }, padded, {}, owned );
            const int domain = n + 2 * ch;
            const int grid = ( domain * domain + 255 ) / 256;
            launch( ck.module, ck.entry.c_str(), grid, plan.pointers() );
            cudaCheck( cudaDeviceSynchronize(), "sync stencil" );

            std::vector<D2> host_out( padded );
            cudaCheck( cudaMemcpy( host_out.data(), out_dev, padded * sizeof( D2 ), cudaMemcpyDeviceToHost ),
                       "pull stencil out" );

            int mismatches = 0;
            double worst = 0.0;
            const int lo = H - ch;
            const int hi = H + n + ch; // exclusive
            for ( int row = lo; row < hi; ++row ) {
                for ( int col = lo; col < hi; ++col ) {
                    const double x = double( col - H ) * dx;
                    const double y = double( row - H ) * dy;
                    double lap = 0.0;
                    const std::string name = c.name;
                    if ( name == "2d_5cell" || name == "2d_9cell" ) lap = 4.0;
                    else if ( name == "2d_9cell_4th" ) lap = 12.0 * ( x * x + y * y );
                    else if ( name == "1d_x_3cell" ) lap = 2.0;
                    else if ( name == "1d_x_5cell" ) lap = 12.0 * x * x;
                    else if ( name == "1d_y_3cell" ) lap = 2.0;
                    else if ( name == "1d_y_5cell" ) lap = 12.0 * y * y;
                    else if ( name == "mixed_dxdy" || name == "mixed_dydx" ) lap = 4.0 * x * y;
                    else if ( name == "hamilton_2d_5cell" ) lap = pref * 4.0;
                    else if ( name == "hamilton_2d_9cell_4th" ) lap = pref * 12.0 * ( x * x + y * y );

                    const D2 got = host_out[size_t( row ) * row_offset + col];
                    const double er = std::abs( got.re - lap );
                    const double ei = std::abs( got.im - 0.5 * lap );
                    const double scale = std::max( 1.0, std::abs( lap ) );
                    worst = std::max( { worst, er / scale, ei / scale } );
                    if ( er > tol * scale || ei > tol * scale ) {
                        if ( mismatches == 0 )
                            std::printf( "    first mismatch row %d col %d: got (%.17g, %.17g) expected (%.17g, %.17g)\n",
                                         row, col, got.re, got.im, lap, 0.5 * lap );
                        ++mismatches;
                    }
                }
            }
            std::printf( "  %-20s stage %d (ch=%d): worst %.3e\n", c.name, stage, ch, worst );
            CHECK( mismatches == 0,
                   ( std::string( "stencil " ) + c.name + " stage " + std::to_string( stage ) +
                     " matches the analytic derivative (interior borders + halo)" ).c_str() );

            cudaFree( in_dev );
            cudaFree( out_dev );
        }
    }
}

#endif // PHOENIX_BACKEND_CUDA

int main( int argc, char** argv ) {
    setvbuf( stdout, nullptr, _IONBF, 0 );
    (void)argc;
    (void)argv;

    std::printf( "PHOENIX DSL parser + skeleton round-trip test\n\n" );

    unitParser();
    unitPrecision();
    unitBakeLiterals();
    unitSubstitution();
    unitFlagDefines();
    unitBackendSections();
    unitSummation();
    unitSummationHook();
    unitDeviceArguments();
    unitJitCache();
    unitStencilEmitter();
    unitStencilHalo();
    unitStencilBinding();
    unitSsfmAuto();
    unitDocumentKernel();
    unitFusedEmitter();

#ifdef PHOENIX_BACKEND_CUDA
    try {
        Device dev;
        dev.init();

        // gp_scalar: read the fixture, emit unbaked + baked (fp32).
        const std::string dsl = readFile( std::string( PHOENIX_FIXTURES_DIR ) + "/gp_scalar.dsl" );
        CHECK( !dsl.empty(), "gp_scalar.dsl readable" );

        PHOENIX::DSL::EmitConfig cfg;
        cfg.kernel_name = "gp_scalar";
        cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
        cfg.geometry = { 256, 256, 1, 0, 258 };
        const PHOENIX::DSL::DslKernel k_unbaked = PHOENIX::DSL::emitKernel( dsl, "gp_scalar", cfg );
        std::printf( "\n--- debug report (unbaked) ---\n%s\n", PHOENIX::DSL::debugReport( k_unbaked ).c_str() );

        PHOENIX::DSL::EmitConfig cfg_baked = cfg;
        cfg_baked.bake_set = { { "m_eff_scaled", "1.0" }, { "m2_over_dx2_p_dy2", "-0.5" },
                               { "one_over_dy2", "1.0" }, { "one_over_dx2", "1.0" },
                               { "one_over_h_bar_s", "1.0" }, { "g_c", "3e-06" }, { "gamma_c", "0.15" } };
        const PHOENIX::DSL::DslKernel k_baked = PHOENIX::DSL::emitKernel( dsl, "gp_scalar", cfg_baked );

        roundTripGpScalar( dev, k_unbaked, k_baked, 256 );
        roundTripGpScalarCh( dev, 96, 4 );
        roundTripSummationAot( dev, 96, 4 );
        roundTripSummationStageOffset( dev, 96 );

        roundTripSummation( dev, 256 );
        roundTripSummationVectorized( dev, 96 );
        roundTripDatatypeSmoke( dev );
        roundTripDeviceArguments( dev );
        emitCompileUtilityKernels( dev );
        compileDocumentKernels( dev );
        compileFusedKernels( dev );
        roundTripStencils( dev );
        roundTripStridedReduce( dev );
        roundTripFusedStats( dev );
        unitHaloMapSpans();
        roundTripHalo( dev );
    } catch ( const std::exception& e ) {
        ++g_failures;
        std::printf( "FAIL: exception: %s\n", e.what() );
    }
#endif // PHOENIX_BACKEND_CUDA

    std::printf( "\n%d/%d checks passed.\n", g_checks - g_failures, g_checks );
    if ( g_failures == 0 )
        std::printf( "ALL PARSER CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}

