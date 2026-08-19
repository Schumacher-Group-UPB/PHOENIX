// parser_test_main.cpp — B234 subplan 13: DSL parser + skeleton round-trip test.
//
// Exercises the hand-written DSL parser end to end:
//   1. Unit checks (hard PASS/FAIL, exit code): metadata parse, precision
//      resolution (incl. demotion-floor refusal), textually safe substitution,
//      bake-literal validation, binding indices, emitted-source structure.
//   2. Device round-trips (agreement printed per D-51, no physics gate):
//        gp_scalar   DSL -> parser -> emitted Slang -> slangc -> CUDA C++ ->
//                    NVRTC -> cuLaunchKernel, compared bit-exact vs the
//                    subplan-12 spike body reference (baked + unbaked scalars)
//        summation   RK4 tableau -> summation emitter -> same pipeline,
//                    compared vs a host reference (fp32 + fp64 + complex_dt)
//        datatype    int64 + float16 scalar params through the Arguments ABI
//                    (compile + launch check)
//
// Compile definitions: PHOENIX_SLANGC, PHOENIX_PRELUDE_DIR, PHOENIX_FIXTURES_DIR,
// PHOENIX_TEST_DIR, PHOENIX_SPIKE_REF_CU (see cmake/target_dsl_parser_test.cmake).

#include <cuda.h>
#include <cuda_runtime_api.h>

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
#include "dsl/parser.hpp"
#include "dsl/substitution.hpp"
#include "dsl/summation_emitter.hpp"
#include "dsl/nvrtc/nvrtc.hpp"

namespace NVRTC = PHOENIX::DSL::NVRTC;
namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Minimal check harness (hard unit checks -> exit code)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// File / process helpers
// ---------------------------------------------------------------------------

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

static void writeFile( const std::string& path, const std::string& text ) {
    std::ofstream f( path, std::ios::binary );
    f << text;
}

static bool fileExists( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    return f.good();
}

// Run slangc on a .slang file, writing CUDA C++ to `cu_out`. Returns the CUDA
// source (empty on failure). PHOENIX_SLANGC / PHOENIX_PRELUDE_DIR carry their
// own quotes (CMake `="..."` definitions), so they are used verbatim; only the
// local output paths are quoted here.
static std::string runSlangc( const std::string& slang_path, const std::string& cu_out ) {
    const std::string cmd = std::string( PHOENIX_SLANGC )
                            + " -target cuda -line-directive-mode none -I " + PHOENIX_PRELUDE_DIR
                            + " -o \"" + cu_out + "\" \"" + slang_path + "\"";
    std::printf( "  slangc: %s\n", cmd.c_str() );
    const int rc = std::system( cmd.c_str() );
    if ( rc != 0 || !fileExists( cu_out ) ) {
        std::printf( "  ERROR: slangc failed (rc=%d)\n", rc );
        return {};
    }
    return readFile( cu_out );
}

// ---------------------------------------------------------------------------
// CUDA plumbing (runtime API for memory, driver API for the NVRTC pipeline)
// ---------------------------------------------------------------------------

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

// NVRTC-compile a CUDA C++ source string and resolve an entry point. When the
// kernel uses the half datatype (Float16 in the Arguments vectors), Slang's
// CUDA prelude needs SLANG_CUDA_ENABLE_HALF and the CUDA include path to see
// cuda_fp16.h/__half. (Subplan 17 folds this into the central compile
// pipeline.)
static NVRTC::CudaModule compileCu( const Device& dev, const std::string& source,
                                    const std::string& name, bool needs_half ) {
    std::vector<std::string> opts = { dev.archFlag(), "-std=c++17" };
    if ( needs_half ) {
        opts.push_back( "-DSLANG_CUDA_ENABLE_HALF" );
        opts.push_back( "--include-path" );
        opts.push_back( unquote( PHOENIX_CUDA_INCLUDE ) );
    }
    NVRTC::NvrtcProgram prog( source, name, opts );
    return NVRTC::CudaModule( prog.ptx() );
}

// Slang-emitted StructuredBuffer<T> ABI mirror (16 bytes: data ptr + count).
struct SlangBuffer {
    const void* data = nullptr;
    size_t count = 0;
};

// complex<float> / complex<double> PODs (layout-identical to the emitted
// complex<T> structs).
struct C2 { float re = 0.0f, im = 0.0f; };
struct D2 { double re = 0.0, im = 0.0; };

static size_t elemSize( PHOENIX::DSL::VectorType t ) {
    using namespace PHOENIX::DSL;
    switch ( t ) {
        case VectorType::Int32: return 4;
        case VectorType::Int64: return 8;
        case VectorType::Float16: return 2;
        case VectorType::Float32: return 4;
        case VectorType::Float64: return 8;
        case VectorType::Complex32: return 8;
        case VectorType::Complex64: return 16;
    }
    return 0;
}

// Build the void** launch array for an emitted kernel (the subplan-14
// "generateKernelArguments" contract): matrix params map to SlangBuffers, the
// Arguments struct maps to one SlangBuffer per used vector (canonical order).
// Move-only: owns the device buffers for the arguments vectors and its ptrs
// array points into its own (stable) storage.
struct LaunchPlan {
    std::vector<SlangBuffer> matrix_slots;
    std::vector<SlangBuffer> args_members;
    std::vector<void*> ptrs;
    std::vector<void*> args_dev; // device buffers for the arguments vectors

    LaunchPlan() = default;
    LaunchPlan( const LaunchPlan& ) = delete;
    LaunchPlan& operator=( const LaunchPlan& ) = delete;
    LaunchPlan( LaunchPlan&& other ) noexcept { *this = std::move( other ); }
    LaunchPlan& operator=( LaunchPlan&& other ) noexcept {
        if ( this != &other ) {
            for ( void* p : args_dev ) cudaFree( p );
            args_dev      = std::move( other.args_dev );
            matrix_slots  = std::move( other.matrix_slots );
            args_members  = std::move( other.args_members );
            ptrs          = std::move( other.ptrs );
            other.args_dev.clear(); // moved-from must not free the buffers again
        }
        return *this;
    }
    ~LaunchPlan() {
        for ( void* p : args_dev ) cudaFree( p );
    }

    static LaunchPlan make( const PHOENIX::DSL::DslKernel& k,
                            const std::map<std::string, void*>& matrix_ptrs, size_t matrix_count,
                            const std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>>& args_data ) {
        LaunchPlan p;
        for ( PHOENIX::DSL::VectorType t : k.used_vectors ) {
            const auto it = args_data.find( t );
            const std::vector<std::uint8_t>& bytes = it != args_data.end() ? it->second : std::vector<std::uint8_t>{};
            void* dev = nullptr;
            const size_t size = std::max<size_t>( bytes.size(), 1 );
            cudaCheck( cudaMalloc( &dev, size ), "cudaMalloc (args vector)" );
            if ( !bytes.empty() ) cudaCheck( cudaMemcpy( dev, bytes.data(), bytes.size(), cudaMemcpyHostToDevice ), "cudaMemcpy (args vector)" );
            p.args_dev.push_back( dev );
            p.args_members.push_back( { dev, bytes.size() / elemSize( t ) } );
        }
        // Collect all matrix slots first so their addresses stay stable, then
        // fill the ptrs array (it points into matrix_slots / args_members).
        for ( const PHOENIX::DSL::ParamSpec& param : k.params ) {
            if ( param.is_arguments ) continue;
            auto it = matrix_ptrs.find( param.name );
            if ( it == matrix_ptrs.end() ) {
                std::fprintf( stderr, "ERROR: no device buffer supplied for matrix '%s'\n", param.name.c_str() );
                std::exit( 1 );
            }
            p.matrix_slots.push_back( { it->second, matrix_count } );
        }
        size_t mi = 0;
        for ( const PHOENIX::DSL::ParamSpec& param : k.params ) {
            if ( param.is_arguments ) p.ptrs.push_back( p.args_members.data() );
            else { p.ptrs.push_back( &p.matrix_slots[mi] ); ++mi; }
        }
        return p;
    }
};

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

// ---------------------------------------------------------------------------
// Unit checks (pure host, no CUDA)
// ---------------------------------------------------------------------------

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
    // Demotion-floor refusal: the variable cannot be demoted below its spec.
    CHECK_THROWS( resolveType( { VectorType::Float64 }, PrecisionCeiling::FP32 ), "fp64-only refused on fp32" );
    CHECK_THROWS( resolveType( { VectorType::Float32 }, PrecisionCeiling::FP16 ), "fp32-only refused on fp16" );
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
    CHECK( k.source.find( "#include \"complex.slang\"" ) != std::string::npos, "prelude included" );
    CHECK( k.source.find( "PHOENIX_GEOM_ROW_OFFSET 10" ) != std::string::npos, "geometry baked" );
    CHECK( k.params.size() == 2 && k.params[0].name == "out" && k.params[1].is_arguments, "params order" );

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
    CHECK( ke.source.find( "rk_error[i] = abs2(arguments.float32[0] * res);" ) != std::string::npos, "error reset" );
    CHECK( ke.source.find( "RWStructuredBuffer<float> rk_error" ) != std::string::npos, "error buffer is real RW" );
    CHECK( ke.source.find( "RWStructuredBuffer<complex<float>> rk_error" ) == std::string::npos, "error buffer not complex" );

    CHECK_THROWS( emitSummationSource( SummationOptions{} ), "no weights refused" );
}

// ---------------------------------------------------------------------------
// Device round-trips
// ---------------------------------------------------------------------------

// Emit -> slangc -> NVRTC a DSL source into a module + entry.
struct CompiledKernel {
    std::string cu_source;
    NVRTC::CudaModule module;
    std::string entry;
    PHOENIX::DSL::DslKernel meta;
};

static CompiledKernel compileKernel( const Device& dev, const PHOENIX::DSL::DslKernel& k,
                                     const std::string& tag, bool already_cuda = false ) {
    std::string cu_source;
    if ( already_cuda ) {
        // `source` is already Slang->CUDA C++ output (build-time emission);
        // NVRTC-compile it directly (no slangc round-trip).
        cu_source = k.source;
    } else {
        const std::string dir = PHOENIX_TEST_DIR;
        fs::create_directories( dir );
        const std::string slang_path = dir + "/" + tag + ".slang";
        const std::string cu_path = dir + "/" + tag + ".cu";
        writeFile( slang_path, k.source );
        cu_source = runSlangc( slang_path, cu_path );
        if ( cu_source.empty() )
            throw std::runtime_error( "slangc failed for " + tag );
    }
    const bool needs_half = std::find( k.used_vectors.begin(), k.used_vectors.end(),
                                       PHOENIX::DSL::VectorType::Float16 ) != k.used_vectors.end();
    NVRTC::CudaModule module = compileCu( dev, cu_source, tag, needs_half );
    return CompiledKernel{ std::move( cu_source ), std::move( module ), k.entry_name, k };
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

    auto plan_unbaked = LaunchPlan::make( k_unbaked, { { "in_wf", in_dev }, { "out_wf", out_unbaked } }, padded, args );
    launch( ck_unbaked.module, ck_unbaked.entry.c_str(), grid, plan_unbaked.ptrs.data() );

    auto plan_baked = LaunchPlan::make( k_baked, { { "in_wf", in_dev }, { "out_wf", out_baked } }, padded, {} );
    launch( ck_baked.module, ck_baked.entry.c_str(), grid, plan_baked.ptrs.data() );

    // Reference (subplan-12 spike, vector_loads): 3 buffers + 5 geom ints + 7 phys floats.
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
    };
    const Case cases[] = {
        { "sum_fp32", PHOENIX::DSL::PrecisionCeiling::FP32, false, 1e-5 },
        { "sum_fp64", PHOENIX::DSL::PrecisionCeiling::FP64, false, 1e-13 },
        { "sum_cdt", PHOENIX::DSL::PrecisionCeiling::FP32, true, 1e-5 },
    };

    for ( const auto& tc : cases ) {
        PHOENIX::DSL::SummationOptions opts;
        opts.weights.assign( weights, weights + 4 );
        opts.mode = PHOENIX::DSL::SummationMode::SumToInput;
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
        cudaCheck( cudaMalloc( &in_dev, padded * elem ), "malloc in" );
        cudaCheck( cudaMalloc( &out_dev, padded * elem ), "malloc out" );
        cudaCheck( cudaMemcpy( k_dev, hk_bytes.data(), hk_bytes.size(), cudaMemcpyHostToDevice ), "copy k" );
        cudaCheck( cudaMemcpy( in_dev, hin_bytes.data(), hin_bytes.size(), cudaMemcpyHostToDevice ), "copy in" );

        // Arguments: dt in the float32/float64 vector.
        std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
        {
            std::vector<std::uint8_t> bytes( is64 ? 8 : 4 );
            if ( is64 ) std::memcpy( bytes.data(), &dt, 8 );
            else { const float dtf = float( dt ); std::memcpy( bytes.data(), &dtf, 4 ); }
            args[is64 ? PHOENIX::DSL::VectorType::Float64 : PHOENIX::DSL::VectorType::Float32] = std::move( bytes );
        }
        auto plan = LaunchPlan::make( k, { { "k", k_dev }, { "in", in_dev }, { "out", out_dev } }, padded, args );
        launch( ck.module, ck.entry.c_str(), grid, plan.ptrs.data() );
        cudaCheck( cudaDeviceSynchronize(), "sync summation" );

        std::vector<std::uint8_t> hout( padded * elem );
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
            }

        std::printf( "  %-10s vs host reference: maxRel %.3e (tol %.1e)\n", tc.tag, max_rel, tc.tol );
        CHECK( max_rel < tc.tol, tc.tag );

        cudaFree( k_dev );
        cudaFree( in_dev );
        cudaFree( out_dev );
    }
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
    auto plan = LaunchPlan::make( k, { { "out", out_dev } }, padded, args );
    launch( ck.module, ck.entry.c_str(), grid, plan.ptrs.data() );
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

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main( int argc, char** argv ) {
    setvbuf( stdout, nullptr, _IONBF, 0 );
    (void)argc;
    (void)argv;

    std::printf( "PHOENIX DSL parser + skeleton round-trip test (B234 subplan 13)\n\n" );

    unitParser();
    unitPrecision();
    unitBakeLiterals();
    unitSubstitution();
    unitSummation();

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

        roundTripSummation( dev, 256 );
        roundTripDatatypeSmoke( dev );
    } catch ( const std::exception& e ) {
        ++g_failures;
        std::printf( "FAIL: exception: %s\n", e.what() );
    }

    std::printf( "\n%d/%d checks passed.\n", g_checks - g_failures, g_checks );
    if ( g_failures == 0 )
        std::printf( "ALL PARSER CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}

