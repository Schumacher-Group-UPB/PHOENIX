#pragma once

/**
 * @file test_device.hpp
 * @brief Shared harness for the DSL parser tests: check counter and macros, CUDA device
 * wrapper, JIT toolchain, launch-plan builder and the compiled-kernel helper.
 *
 * The counters are defined once in parser_test_main.cpp; every test translation unit
 * records into them through CHECK and CHECK_THROWS.
 */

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

extern int g_failures; ///< Number of failed checks.
extern int g_checks;   ///< Number of checks executed.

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

/**
 * @brief Strips the CMake quoting that compile definitions carry.
 * @param[in] s [std::string] String possibly wrapped in quotes.
  * @return [std::string] @p s without its surrounding quotes.
 */
inline std::string unquote( std::string s ) {
    if ( s.size() >= 2 && s.front() == '"' && s.back() == '"' ) s = s.substr( 1, s.size() - 2 );
    return s;
}

/**
 * @brief Reads a whole file as text, or returns empty when it is missing.
 * @param[in] path [const std::string&] File to read.
  * @return [std::string] File contents, or an empty string when the file cannot be opened.
 */
inline std::string readFile( const std::string& path ) {
    std::ifstream f( unquote( path ), std::ios::binary );
    if ( !f ) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/**
 * @brief Exits with the CUDA error text when a runtime call fails.
 * @param[in] r [cudaError_t] Result of the CUDA runtime call.
 * @param[in] what [const char*] Description of the expectation or call, reported on failure.
 */
inline void cudaCheck( cudaError_t r, const char* what ) {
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

/**
 * @brief Builds the JIT toolchain from the compile definitions and the live device.
 * The prelude is baked into the emitted source, so @c prelude_dir stays unset.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
  * @return [PHOENIX::DSL::JitToolchain] The populated toolchain.
 */
inline PHOENIX::DSL::JitToolchain makeToolchain( const Device& dev ) {
    PHOENIX::DSL::JitToolchain t;
    t.slangc = unquote( PHOENIX_SLANGC );
    t.work_dir = unquote( PHOENIX_TEST_DIR );
    t.arch_flag = dev.archFlag();
    t.cuda_include = unquote( PHOENIX_CUDA_INCLUDE );
    t.quiet = false;
    fs::create_directories( t.work_dir );
    return t;
}

/**
 * @brief Slang-emitted @c StructuredBuffer<T> ABI mirror: a data pointer plus a count.
 */
using SlangBuffer = PHOENIX::DSL::SlangBuffer;

/**
 * @brief Complex PODs laid out like the emitted @c complex<T> structs.
 */
struct C2 { float re = 0.0f, im = 0.0f; };
struct D2 { double re = 0.0, im = 0.0; };

/**
 * @brief Owns the device-side argument buffers of one launch plan.
 * @note KernelArgList is a view over these buffers, so a plan must not outlive its
 * OwnedArgVectors.
 */
struct OwnedArgVectors {
    std::vector<void*> dev;
    ~OwnedArgVectors() {
        for ( void* p : dev )
            if ( p ) cudaFree( p );
    }
};

/**
 * @brief Builds the launch plan for one emitted kernel and allocates its argument buffers.
 * @param[in] k [const PHOENIX::DSL::DslKernel&] Emitted kernel whose bindings are resolved.
 * @param[in] matrix_ptrs [const std::map<std::string, void*>&] Device pointer per matrix binding name.
 * @param[in] matrix_count [size_t] Element count reported for every matrix binding.
 * @param[in] args_data [const std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>>&] Host bytes of the argument vector per element type; uploaded to device buffers.
 * @param[out] owned [OwnedArgVectors&] Receives the device buffers allocated for the argument vectors.
  * @return [PHOENIX::DSL::KernelArgList] Launch plan with every binding resolved.
 */
inline PHOENIX::DSL::KernelArgList makeLaunchPlan(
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

/**
 * @brief Launches one entry point of a compiled module with a 256-thread block.
 * @param[in] mod [const NVRTC::CudaModule&] Compiled module.
 * @param[in] entry [const char*] Entry-point name in the module.
 * @param[in] grid [int] Number of 256-thread blocks.
 * @param[in] args [void**] Kernel argument pointer array.
 * @param[in] stream [CUstream] Stream to launch on; the default stream when null.
 */
inline void launch( const NVRTC::CudaModule& mod, const char* entry, int grid, void** args, CUstream stream = nullptr ) {
    mod.launch( mod.kernel( entry ), dim3( grid ), dim3( 256 ), args, stream );
}

#ifdef PHOENIX_BACKEND_CUDA
/**
 * @brief An emitted kernel compiled into a launchable module.
 */
struct CompiledKernel {
    std::string cu_source;
    NVRTC::CudaModule module;
    std::string entry;
    PHOENIX::DSL::DslKernel meta;
};

/**
 * @brief Compiles an emitted kernel to PTX and a CUDA module.
 * The pipeline is the shared PHOENIX::DSL::JitCompiler; this wrapper only supplies
 * the toolchain.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 * @param[in] k [const PHOENIX::DSL::DslKernel&] Emitted kernel to compile.
 * @param[in] tag [const std::string&] Name used for the compiled module and its cache entry.
 * @param[in] already_cuda [bool] The source is already CUDA C++, so slangc is skipped.
  * @return [CompiledKernel] The compiled module with its source or PTX and the kernel metadata.
 */
inline CompiledKernel compileKernel( const Device& dev, const PHOENIX::DSL::DslKernel& k,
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
#endif
