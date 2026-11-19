/**
 * @file vulkan_kernel_test.cpp
 * @brief Executes DSL kernels on Vulkan, from source through SPIR-V to dispatch.
 *
 * Covers both binding forms slangc emits: storage buffers with a flattened Arguments
 * struct, and a pointer array passed as a buffer device address in a push constant.
 * Exits 2 when the machine has no Vulkan device.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <iostream>
#include <string>
#include <vector>

#include "backend/kernel_runtime.hpp"
#include "backend/launch_types.hpp"
#include "backend/vulkan/buffer_vulkan.hpp"
#include "backend/vulkan/vk_capabilities.hpp"
#include "backend/vulkan/vk_kernel_program.hpp"
#include "backend/vulkan/vk_context.hpp"
#include "dsl/emitter.hpp"
#include "dsl/jit_toolchain.hpp"
#include "dsl/kernel_args.hpp"

namespace {

int failures = 0;

/**
 * @brief Records one check and counts a failure.
 * @param[in] condition [bool] Expectation result; false is counted as a failure.
 * @param[in] what [const std::string&] Description of the expectation or call, reported on failure.
 */
void check( bool condition, const std::string& what ) {
    std::cout << ( condition ? "  PASS  " : "  FAIL  " ) << what << std::endl;
    if ( !condition ) failures++;
}

/**
 * @brief Strips the quotes a compile definition carries.
 * @param[in] s [std::string] String possibly wrapped in quotes.
  * @return [std::string] @p s without its surrounding quotes.
 */
std::string unquote( std::string s ) {
    if ( s.size() >= 2 && s.front() == '"' && s.back() == '"' ) s = s.substr( 1, s.size() - 2 );
    return s;
}

/**
 * @brief Builds a quiet toolchain rooted at the test scratch directory.
 * The prelude is baked into the emitted source, so @c prelude_dir stays unset.
  * @return [PHOENIX::DSL::JitToolchain] The populated toolchain.
 */
PHOENIX::DSL::JitToolchain makeToolchain() {
    PHOENIX::DSL::JitToolchain t;
    t.slangc = unquote( PHOENIX_SLANGC );
    t.work_dir = unquote( PHOENIX_TEST_DIR );
    t.quiet = true;
    std::filesystem::create_directories( t.work_dir );
    return t;
}

/** @brief A Vulkan buffer with its host mirror, to keep the test bodies short. */
struct DeviceVector {
    DeviceVector( PHOENIX::VK::Context& ctx, const std::vector<float>& initial, const char* name )
        : buffer( ctx, initial.size() * sizeof( float ), PHOENIX::BufferPersistence::PersistentBoth, name ),
          count( initial.size() ) {
        std::memcpy( buffer.hostPtr(), initial.data(), initial.size() * sizeof( float ) );
        buffer.set();
    }
    std::vector<float> read() {
        buffer.get();
        std::vector<float> out( count );
        std::memcpy( out.data(), buffer.hostPtr(), count * sizeof( float ) );
        return out;
    }
    PHOENIX::DeviceAddress address() {
        return buffer.deviceAddress();
    }
    PHOENIX::BufferVulkan buffer;
    std::size_t count = 0;
};

/**
 * @brief Builds the KernelArgList the launch path consumes, resolving bindings by name.
 * @param[in] meta [const PHOENIX::DSL::DslKernel&] Emitted kernel whose bindings are resolved.
 * @param[in] matrices [const std::map<std::string, PHOENIX::DSL::SlangBuffer>&] Matrix buffers by binding name.
 * @param[in] vectors [const std::map<PHOENIX::DSL::VectorType, PHOENIX::DSL::SlangBuffer>&] Argument-vector buffers by element type.
  * @return [PHOENIX::DSL::KernelArgList] The launch argument list.
 */
PHOENIX::DSL::KernelArgList makeArgs( const PHOENIX::DSL::DslKernel& meta,
                                      const std::map<std::string, PHOENIX::DSL::SlangBuffer>& matrices,
                                      const std::map<PHOENIX::DSL::VectorType, PHOENIX::DSL::SlangBuffer>& vectors ) {
    return PHOENIX::DSL::KernelArgList::make(
        meta,
        [&]( const std::string& name, PHOENIX::DSL::SlangBuffer& out ) {
            const auto it = matrices.find( name );
            if ( it == matrices.end() ) return false;
            out = it->second;
            return true;
        },
        [&]( PHOENIX::DSL::VectorType t, PHOENIX::DSL::SlangBuffer& out ) {
            const auto it = vectors.find( t );
            if ( it == vectors.end() ) return false;
            out = it->second;
            return true;
        } );
}

}

/**
 * @brief Runs a scalar and a pointer-array kernel from DSL source to dispatch.
 * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    if ( PHOENIX::VK::selectDevice() < 0 ) {
        std::cout << "no Vulkan device available — nothing to test" << std::endl;
        return 2;
    }

    PHOENIX::VK::Context context;
    const PHOENIX::DSL::JitToolchain tool = makeToolchain();
    std::cout << "--- DSL kernel execution on Vulkan (" << context.capabilities().name << ") ---" << std::endl;

    const int n = 1024;

    {
        const char* source = R"DSL(
-- Input --
src : float32 & matrix
scale : float32
-- Output --
dst : float32 & matrix
-- Kernel --
    dst[i] = src[i] * scale + float(1.5);
)DSL";

        PHOENIX::DSL::EmitConfig cfg;
        cfg.kernel_name = "vk_scale";
        cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
        cfg.geometry = { n, 1, 0, 0, n };
        cfg.block_size = 256;

        const PHOENIX::DSL::DslKernel meta = PHOENIX::DSL::emitKernel( source, "vk_scale", cfg );
        std::unique_ptr<PHOENIX::KernelProgram> program =
            PHOENIX::compileVulkanKernel( context, meta, tool );
        check( program != nullptr, "scalar kernel: emits, compiles to SPIR-V and builds a pipeline" );

        std::vector<float> host_src( n );
        for ( int i = 0; i < n; i++ ) host_src[i] = float( i ) * 0.25f - 3.0f;
        DeviceVector src( context, host_src, "vk_test_src" );
        DeviceVector dst( context, std::vector<float>( n, 0.0f ), "vk_test_dst" );
        DeviceVector scalars( context, std::vector<float>{ 2.5f }, "vk_test_scalars" );

        std::map<std::string, PHOENIX::DSL::SlangBuffer> matrices;
        matrices["src"] = PHOENIX::DSL::SlangBuffer{ reinterpret_cast<const void*>( src.address() ), std::size_t( n ), sizeof( float ) };
        matrices["dst"] = PHOENIX::DSL::SlangBuffer{ reinterpret_cast<const void*>( dst.address() ), std::size_t( n ), sizeof( float ) };
        std::map<PHOENIX::DSL::VectorType, PHOENIX::DSL::SlangBuffer> vectors;
        vectors[PHOENIX::DSL::VectorType::Float32] =
            PHOENIX::DSL::SlangBuffer{ reinterpret_cast<const void*>( scalars.address() ), 1, sizeof( float ) };

        PHOENIX::DSL::KernelArgList args = makeArgs( meta, matrices, vectors );
        program->launch( PHOENIX::defaultLaunchShape( 256, n ), args, nullptr );

        const std::vector<float> got = dst.read();
        double max_err = 0.0;
        for ( int i = 0; i < n; i++ ) {
            const double want = double( host_src[i] ) * 2.5 + 1.5;
            max_err = std::max( max_err, std::abs( double( got[i] ) - want ) );
        }
        std::cout << "  scale kernel max |error| vs host: " << max_err << std::endl;
        check( max_err < 1e-4, "scalar kernel: every element matches the host computation" );

        program->launch( PHOENIX::defaultLaunchShape( 256, n ), args, nullptr );
        const std::vector<float> again = dst.read();
        check( again == got, "scalar kernel: relaunch on the same bindings is stable" );
    }

    {
        const char* source = R"DSL(
-- Input --
slabs : float32 & matrix*
-- Output --
out : float32 & matrix
-- Kernel --
    out[i] = slabs[0][i] + slabs[1][i];
)DSL";

        PHOENIX::DSL::EmitConfig cfg;
        cfg.kernel_name = "vk_ptr_array";
        cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
        cfg.geometry = { n, 1, 0, 0, n };
        cfg.block_size = 256;

        const PHOENIX::DSL::DslKernel meta = PHOENIX::DSL::emitKernel( source, "vk_ptr_array", cfg );
        std::unique_ptr<PHOENIX::KernelProgram> program = PHOENIX::compileVulkanKernel( context, meta, tool );
        check( program != nullptr, "pointer-array kernel: compiles and builds a pipeline" );

        std::vector<float> a( n ), b( n );
        for ( int i = 0; i < n; i++ ) {
            a[i] = float( i );
            b[i] = float( 2 * i ) + 0.5f;
        }
        DeviceVector slab_a( context, a, "vk_test_slab_a" );
        DeviceVector slab_b( context, b, "vk_test_slab_b" );
        DeviceVector out( context, std::vector<float>( n, 0.0f ), "vk_test_ptr_out" );

        std::vector<float> raw( 4, 0.0f ); ///< 2 addresses = 4 floats of storage
        DeviceVector table( context, raw, "vk_test_ptr_table" );
        const std::uint64_t addresses[2] = { slab_a.address(), slab_b.address() };
        table.buffer.copyIn( 0, sizeof( addresses ), addresses );

        std::map<std::string, PHOENIX::DSL::SlangBuffer> matrices;
        matrices["slabs"] = PHOENIX::DSL::SlangBuffer{ reinterpret_cast<const void*>( table.address() ), 2, sizeof( std::uint64_t ) };
        matrices["out"] = PHOENIX::DSL::SlangBuffer{ reinterpret_cast<const void*>( out.address() ), std::size_t( n ), sizeof( float ) };
        std::map<PHOENIX::DSL::VectorType, PHOENIX::DSL::SlangBuffer> vectors;

        PHOENIX::DSL::KernelArgList args = makeArgs( meta, matrices, vectors );
        program->launch( PHOENIX::defaultLaunchShape( 256, n ), args, nullptr );

        const std::vector<float> got = out.read();
        double max_err = 0.0;
        for ( int i = 0; i < n; i++ )
            max_err = std::max( max_err, std::abs( double( got[i] ) - ( double( a[i] ) + double( b[i] ) ) ) );
        std::cout << "  pointer-array kernel max |error| vs host: " << max_err << std::endl;
        check( max_err < 1e-4, "pointer-array kernel: device addresses reach the shader through push constants" );
    }

    std::cout << ( failures == 0 ? "ALL CHECKS PASSED" : "FAILURES: " + std::to_string( failures ) ) << std::endl;
    return failures == 0 ? 0 : 1;
}
