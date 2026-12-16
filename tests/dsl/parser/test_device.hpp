#pragma once

/**
 * @file test_device.hpp
 * @brief Shared harness for the DSL parser tests: check counter and macros, the
 * backend-neutral TestDevice (CUDA and Vulkan), device buffers, the launch-plan builder and
 * the CUDA-only compiled-kernel helpers used by the checks that compare against hand-written CUDA.
 *
 * The counters are defined once in parser_test_main.cpp; every test translation unit
 * records into them through CHECK and CHECK_THROWS. TestDevice implementations live in
 * test_device.cpp.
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
#include <memory>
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
#include "backend/buffer.hpp"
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
extern const char* g_device_label; ///< Backend the running group targets, reported with every failure; "host" for the host-only groups.

#define CHECK( cond, msg )                                              \
    do {                                                                \
        ++g_checks;                                                     \
        if ( !( cond ) ) {                                              \
            ++g_failures;                                               \
            std::printf( "FAIL [%s] [%s:%d] %s\n", g_device_label, __FILE__, __LINE__, msg ); \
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
            std::printf( "FAIL [%s] [%s:%d] %s (expected exception)\n", g_device_label, __FILE__, __LINE__, msg ); \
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

#ifdef PHOENIX_BACKEND_CUDA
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

/**
 * @brief The CUDA device and primary context the NVRTC kernels are compiled and launched on.
 */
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
#endif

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
 * @brief One compiled kernel on a TestDevice.
 */
class TestKernel {
   public:
    virtual ~TestKernel() = default;

    /**
     * @brief Launches the kernel and returns once its writes are visible to a buffer read.
     * @param[in] grid [int] Number of 256-thread blocks.
     * @param[in,out] args [PHOENIX::DSL::KernelArgList&] Resolved argument list; must outlive the launch.
     */
    virtual void launch( int grid, PHOENIX::DSL::KernelArgList& args ) = 0;
};

/**
 * @brief A compute backend the device round-trips run on: kernel compilation, device buffers and launch.
 * Implemented for CUDA (slangc to NVRTC) and Vulkan (slangc to SPIR-V) in test_device.cpp, so every
 * round-trip is written once and runs on each backend present.
 */
class TestDevice {
   public:
    virtual ~TestDevice() = default;

    /**
     * @brief Human-readable backend and device name, for the banner.
     * @return [std::string] Label such as "CUDA: NVIDIA GeForce RTX 4090".
     */
    virtual std::string label() const = 0;

    /**
     * @brief The codegen target kernels must be emitted for; set it on every EmitConfig.
     * @return [PHOENIX::DSL::DslTarget] CUDA or Vulkan.
     */
    virtual PHOENIX::DSL::DslTarget target() const = 0;

    /**
     * @brief The JIT toolchain (slangc, scratch directory, architecture) for this device.
     * @return [PHOENIX::DSL::JitToolchain] The populated toolchain.
     */
    virtual PHOENIX::DSL::JitToolchain toolchain() const = 0;

    /**
     * @brief Allocates a device buffer with a host mirror.
     * @param[in] bytes [size_t] Size in bytes; must be non-zero.
     * @param[in] name [const std::string&] Label used in diagnostics.
     * @param[in] flags [PHOENIX::BufferPersistence] Which sides keep their contents across syncs.
     * @return [std::unique_ptr<PHOENIX::Buffer>] The buffer, uninitialised.
     */
    virtual std::unique_ptr<PHOENIX::Buffer> allocate( size_t bytes, const std::string& name,
                                                       PHOENIX::BufferPersistence flags = PHOENIX::BufferPersistence::PersistentBoth ) = 0;

    /**
     * @brief Compiles an emitted kernel for this device.
     * @param[in] k [const PHOENIX::DSL::DslKernel&] Kernel emitted with target() as its target.
     * @param[in] tag [const std::string&] Name used for the compiled module and its cache entry.
     * @return [std::unique_ptr<TestKernel>] The launchable kernel.
     * @throws std::exception When slangc, NVRTC or pipeline creation fails.
     */
    virtual std::unique_ptr<TestKernel> compile( const PHOENIX::DSL::DslKernel& k, const std::string& tag ) = 0;

    /**
     * @brief True on the CUDA device.
     * @return [bool] Whether target() is CUDA.
     */
    bool isCuda() const { return target() == PHOENIX::DSL::DslTarget::CUDA; }
};

/**
 * @brief Typed view of one device buffer: upload, download, poison and the address a kernel binds.
 */
class DeviceBuffer {
   public:
    /**
     * @brief Allocates @p bytes of device memory, uninitialised.
     * @param[in] dev [TestDevice&] Device to allocate on.
     * @param[in] bytes [size_t] Size in bytes.
     * @param[in] name [const std::string&] Label used in diagnostics.
     */
    DeviceBuffer( TestDevice& dev, size_t bytes, const std::string& name = "test" )
        : buffer_( dev.allocate( bytes, name ) ), bytes_( bytes ) {}

    /**
     * @brief Allocates a buffer holding a copy of @p host.
     * @param[in] dev [TestDevice&] Device to allocate on.
     * @param[in] host [const std::vector<T>&] Initial contents.
     * @param[in] name [const std::string&] Label used in diagnostics.
     */
    template <typename T>
    DeviceBuffer( TestDevice& dev, const std::vector<T>& host, const std::string& name = "test" )
        : DeviceBuffer( dev, host.size() * sizeof( T ), name ) {
        upload( host );
    }

    /**
     * @brief The address kernels bind: the device pointer on CUDA, the buffer device address on Vulkan.
     * @return [void*] Device address as a pointer value.
     */
    void* ptr() { return reinterpret_cast<void*>( buffer_->deviceAddress() ); }

    /**
     * @brief Size of the buffer.
     * @return [size_t] Bytes.
     */
    size_t bytes() const { return bytes_; }

    /**
     * @brief Copies @p host into the start of the buffer.
     * @param[in] host [const std::vector<T>&] Contents to upload; at most bytes() long.
     */
    template <typename T>
    void upload( const std::vector<T>& host ) { buffer_->copyIn( 0, host.size() * sizeof( T ), host.data() ); }

    /**
     * @brief Reads @p count elements from the start of the buffer.
     * @param[in] count [size_t] Number of elements.
     * @return [std::vector<T>] The elements.
     */
    template <typename T>
    std::vector<T> download( size_t count ) {
        std::vector<T> out( count );
        buffer_->copyOut( 0, count * sizeof( T ), out.data() );
        return out;
    }

    /**
     * @brief Sets every byte, so a kernel that skips a cell is caught as a mismatch.
     * @param[in] value [std::uint8_t] Byte value to write.
     */
    void fill( std::uint8_t value ) {
        const std::vector<std::uint8_t> bytes( bytes_, value );
        buffer_->copyIn( 0, bytes.size(), bytes.data() );
    }

   private:
    std::unique_ptr<PHOENIX::Buffer> buffer_; ///< the allocation.
    size_t bytes_ = 0;                        ///< allocation size.
};

/**
 * @brief Owns the device-side argument buffers of one launch plan.
 * @note KernelArgList is a view over these buffers, so a plan must not outlive its
 * OwnedArgVectors.
 */
struct OwnedArgVectors {
    std::vector<std::unique_ptr<DeviceBuffer>> vectors;
};

/**
 * @brief Builds the launch plan for one emitted kernel and allocates its argument buffers.
 * @param[in] dev [TestDevice&] Device the argument buffers are allocated on.
 * @param[in] k [const PHOENIX::DSL::DslKernel&] Emitted kernel whose bindings are resolved.
 * @param[in] matrix_ptrs [const std::map<std::string, void*>&] Device address per matrix binding name.
 * @param[in] matrix_count [size_t] Element count reported for every matrix binding.
 * @param[in] args_data [const std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>>&] Host bytes of the argument vector per element type; uploaded to device buffers.
 * @param[out] owned [OwnedArgVectors&] Receives the device buffers allocated for the argument vectors.
 * @return [PHOENIX::DSL::KernelArgList] Launch plan with every binding resolved.
 */
inline PHOENIX::DSL::KernelArgList makeLaunchPlan(
    TestDevice& dev, const PHOENIX::DSL::DslKernel& k, const std::map<std::string, void*>& matrix_ptrs,
    size_t matrix_count, const std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>>& args_data,
    OwnedArgVectors& owned ) {
    const auto matrix_resolver = [&]( const std::string& name, SlangBuffer& out ) -> bool {
        auto it = matrix_ptrs.find( name );
        if ( it == matrix_ptrs.end() ) return false;
        out = { it->second, matrix_count };
        return true;
    };
    const auto vector_resolver = [&]( PHOENIX::DSL::VectorType t, SlangBuffer& out ) -> bool {
        auto it = args_data.find( t );
        if ( it == args_data.end() ) return false;
        std::vector<std::uint8_t> bytes = it->second;
        const size_t elements = bytes.size() / PHOENIX::DSL::vectorTypeSize( t );
        if ( bytes.empty() ) bytes.resize( 1 );
        owned.vectors.push_back( std::make_unique<DeviceBuffer>( dev, bytes, "args vector" ) );
        out = { owned.vectors.back()->ptr(), elements };
        return true;
    };
    return PHOENIX::DSL::KernelArgList::make( k, matrix_resolver, vector_resolver );
}

/**
 * @brief Copies raw bytes into the host-side argument vector form makeLaunchPlan uploads.
 * @param[in] data [const void*] Source bytes.
 * @param[in] bytes [size_t] Number of bytes.
 * @return [std::vector<std::uint8_t>] The copy.
 */
inline std::vector<std::uint8_t> toBytes( const void* data, size_t bytes ) {
    const auto* p = static_cast<const std::uint8_t*>( data );
    return std::vector<std::uint8_t>( p, p + bytes );
}

/**
 * @brief Compiles @p k, builds its launch plan and launches it once.
 * @param[in] dev [TestDevice&] Device to compile and launch on.
 * @param[in] k [const PHOENIX::DSL::DslKernel&] Kernel emitted for dev.target().
 * @param[in] tag [const std::string&] Name used for the compiled module and its cache entry.
 * @param[in] matrix_ptrs [const std::map<std::string, void*>&] Device address per matrix binding name.
 * @param[in] matrix_count [size_t] Element count reported for every matrix binding.
 * @param[in] args_data [const std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>>&] Host bytes of the argument vector per element type.
 * @param[in] grid [int] Number of 256-thread blocks.
 */
inline void runKernel( TestDevice& dev, const PHOENIX::DSL::DslKernel& k, const std::string& tag,
                       const std::map<std::string, void*>& matrix_ptrs, size_t matrix_count,
                       const std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>>& args_data, int grid ) {
    std::unique_ptr<TestKernel> kernel = dev.compile( k, tag );
    OwnedArgVectors owned;
    PHOENIX::DSL::KernelArgList plan = makeLaunchPlan( dev, k, matrix_ptrs, matrix_count, args_data, owned );
    kernel->launch( grid, plan );
}

/**
 * @brief Creates the CUDA test device.
 * @return [std::unique_ptr<TestDevice>] The device, or nullptr when the build has no CUDA backend or no CUDA device is present.
 */
std::unique_ptr<TestDevice> makeCudaTestDevice();

/**
 * @brief Creates the Vulkan test device.
 * @return [std::unique_ptr<TestDevice>] The device, or nullptr when the build has no Vulkan backend or no Vulkan device is present.
 */
std::unique_ptr<TestDevice> makeVulkanTestDevice();

#ifdef PHOENIX_BACKEND_CUDA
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
 * @brief The CUDA test device, exposing the raw Device for the checks that run hand-written CUDA references.
 */
class CudaTestDevice : public TestDevice {
   public:
    /**
     * @brief The initialised CUDA device and context.
     * @return [const Device&] The device.
     */
    virtual const Device& cuda() const = 0;
};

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
