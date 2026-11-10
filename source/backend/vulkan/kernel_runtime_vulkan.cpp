/**
 * @file kernel_runtime_vulkan.cpp
 * @brief Solver-bound Vulkan compile path: toolchain probe, SPIR-V disk cache, pipeline build.
 *
 * The launch path lives in vk_kernel_program.cpp so it can be tested without a Solver.
 */

#include "backend/vulkan/kernel_runtime_vulkan.hpp"

#include "backend/vulkan/spirv_opcount.hpp"
#include "backend/vulkan/vk_kernel_program.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/vulkan/vk_capabilities.hpp"
#include "backend/vulkan/vk_context.hpp"
#include "dsl/jit_cache.hpp"
#include "dsl/slang_frontend.hpp"
#include "misc/print.hpp"
#include "solver/solver_access.hpp"

namespace PHOENIX {

namespace {

#if defined( _WIN32 )
constexpr const char* kExeSuffix = ".exe"; ///< TODO
#else
constexpr const char* kExeSuffix = ""; ///< TODO
#endif

/**
 * @brief True when @p p names an existing regular file.
 * @param[in] p [const std::string&] TODO
 * @return [bool] TODO
 */
bool regularFile( const std::string& p ) {
    if ( p.empty() ) return false;
    std::error_code ec;
    return std::filesystem::is_regular_file( p, ec );
}

/**
 * @brief Splits PATH into its directory entries, in search order.
 * @return [std::vector<std::string>] TODO
 */
std::vector<std::string> pathDirectories() {
    std::vector<std::string> out;
    const char* path = std::getenv( "PATH" );
    if ( !path || !*path ) return out;
    const std::string p( path );
#if defined( _WIN32 )
    const char sep = ';';
#else
    const char sep = ':';
#endif
    std::size_t start = 0;
    for ( ;; ) {
        const std::size_t end = p.find( sep, start );
        out.push_back( p.substr( start, end == std::string::npos ? std::string::npos : end - start ) );
        if ( end == std::string::npos ) break;
        start = end + 1;
    }
    return out;
}

/**
 * @brief Reads @p path as text; empty when the file cannot be opened.
 * @param[in] path [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string readTextFile( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    if ( !f ) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/**
 * @brief Locates spirv-dis, the disassembler behind `--jit debug asm`.
 * VULKAN_SDK and VK_SDK_PATH are searched before PATH. The tool ships with the Vulkan
 * SDK, which PHOENIX does not require, so an empty result is legitimate and the
 * caller warns once instead of failing the compile.
 * @return [std::string] Absolute path, or empty when the tool is not installed.
 */
std::string resolveSpirvDis() {
    std::vector<std::string> dirs;
    const auto addBin = [&]( const char* env ) {
        const char* v = std::getenv( env );
        if ( !v || !*v ) return;
        std::filesystem::path d( v );
        dirs.push_back( ( d / "Bin" ).string() );
        dirs.push_back( ( d / "bin" ).string() );
    };
    addBin( "VULKAN_SDK" );
    addBin( "VK_SDK_PATH" );
    for ( std::string& d : pathDirectories() ) dirs.push_back( std::move( d ) );

    const std::string exe = std::string( "spirv-dis" ) + kExeSuffix;
    for ( const std::string& d : dirs )
        if ( regularFile( ( std::filesystem::path( d ) / exe ).string() ) )
            return ( std::filesystem::path( d ) / exe ).string();
    return {};
}

}

KernelRuntimeVulkan::KernelRuntimeVulkan( Solver& solver, Dispatcher& dispatcher, VK::Context& context )
    : KernelRuntime( solver, dispatcher ), context_( context ) {
    startWorkers();
}

KernelRuntimeVulkan::~KernelRuntimeVulkan() {
    stopWorkers();
}

void KernelRuntimeVulkan::probeToolchain( DSL::JitToolchain& tool ) {
    const VK::DeviceInfo& caps = context_.capabilities();
    tool.arch_flag = "spirv";
    tool.device_name = caps.name;
    tool.driver_version = caps.driver_version;
    tool.cuda_include.clear();

    tool.disassembler = resolveSpirvDis();
    if ( solverSystem( solver_ ).jit.debug.dump_asm && tool.disassembler.empty() )
        PHOENIX::print::warn( "--jit debug asm: spirv-dis not found; SPIR-V assembly will be skipped "
                              "(install the Vulkan SDK or put spirv-dis on PATH)" );
}

KernelRuntime::CompileOutcome KernelRuntimeVulkan::compileProgram( const DSL::DslKernel& meta,
                                                                   const DSL::JitToolchain& tool, bool want_asm ) {
    CompileOutcome out;

    const std::string tag = DSL::jitToolchainTag( "spirv", tool.arch_flag, tool.device_name, tool.driver_version );
    const std::string key = DSL::JitCache::keyFor( meta.source, tag );

    std::string spirv_bytes;
    std::string reflection;
    DSL::JitCache* cache = this->cache();
    const bool hit = cache && cache->loadText( key + ".refl", reflection ) && cache->load( key, spirv_bytes );

    if ( !hit ) {
        const DSL::SlangOutput slang = DSL::runSlang( meta, tool, DSL::SlangTarget::SpirV, true );
        spirv_bytes.assign( reinterpret_cast<const char*>( slang.spirv.data() ), slang.spirv.size() );
        reflection = slang.reflection_json;
        if ( cache ) {
            cache->store( key, spirv_bytes );
            cache->storeText( key + ".refl", reflection );
        }
    }
    out.from_cache = hit;

    const std::vector<std::uint32_t> words = spirvWords( spirv_bytes.data(), spirv_bytes.size(), meta.entry_name );
    out.cost = VK::countSpirvOps( words.data(), words.size() );
    out.program = makeVulkanProgram( context_, words, meta.entry_name, reflection );

    if ( want_asm && !out.from_cache && !tool.disassembler.empty() ) {
        const std::string spv_path = tool.work_dir + "/" + meta.entry_name + ".spv";
        const std::string asm_path = tool.work_dir + "/" + meta.entry_name + ".spvasm";
        {
            std::ofstream sf( spv_path, std::ios::binary );
            if ( sf ) sf.write( spirv_bytes.data(), std::streamsize( spirv_bytes.size() ) );
        }
        std::string cmd;
#if defined( _WIN32 )
        cmd = "call ";
#endif
        cmd += "\"" + tool.disassembler + "\" -o \"" + asm_path + "\" \"" + spv_path + "\"";
        if ( std::system( cmd.c_str() ) == 0 ) {
            std::string asm_text = readTextFile( asm_path );
            if ( !asm_text.empty() ) out.asm_artifacts.push_back( { ".spvasm", std::move( asm_text ) } );
        }
        std::error_code ec;
        std::filesystem::remove( spv_path, ec );
        std::filesystem::remove( asm_path, ec );
    }
    return out;
}

}
