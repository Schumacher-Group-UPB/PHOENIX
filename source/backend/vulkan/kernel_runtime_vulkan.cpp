// KernelRuntimeVulkan (include/backend/vulkan/kernel_runtime_vulkan.hpp).
//
// The Solver-bound half: toolchain probe, the SPIR-V disk cache, and handing the
// compiled module to makeVulkanProgram. The launch path itself lives in
// vk_kernel_program.cpp so it can be tested without a Solver.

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
constexpr const char* kExeSuffix = ".exe";
#else
constexpr const char* kExeSuffix = "";
#endif

bool regularFile( const std::string& p ) {
    if ( p.empty() ) return false;
    std::error_code ec;
    return std::filesystem::is_regular_file( p, ec );
}

// PATH entries, in order.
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

std::string readTextFile( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    if ( !f ) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Locate spirv-dis (the SPIR-V disassembler for `--jit debug asm`). It ships
// with the Vulkan SDK, which PHOENIX does NOT require, so this may legitimately
// come up empty; the probe warns and the asm dump is skipped. VULKAN_SDK /
// VK_SDK_PATH first, then PATH.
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

} // namespace

KernelRuntimeVulkan::KernelRuntimeVulkan( Solver& solver, Dispatcher& dispatcher, VK::Context& context )
    : KernelRuntime( solver, dispatcher ), context_( context ) {
    // Same second-phase construction contract as KernelRuntimeCUDA: the base
    // cannot call probeToolchain() from its own constructor.
    startWorkers();
}

KernelRuntimeVulkan::~KernelRuntimeVulkan() {
    // A worker may be inside compileProgram(), which belongs to this class.
    stopWorkers();
}

void KernelRuntimeVulkan::probeToolchain( DSL::JitToolchain& tool ) {
    const VK::DeviceInfo& caps = context_.capabilities();
    // There is no -arch for SPIR-V. The field still has to identify the target
    // uniquely, because it is part of the disk-cache key: a module compiled for
    // one device's feature set must not be served to another.
    tool.arch_flag = "spirv";
    tool.device_name = caps.name;
    tool.driver_version = caps.driver_version;
    tool.cuda_include.clear();

    // `--jit debug asm` disassembles the SPIR-V with spirv-dis, which is part of
    // the Vulkan SDK (not a PHOENIX prerequisite). Resolved on the solver thread
    // so a missing tool is reported once, not per compile worker.
    tool.disassembler = resolveSpirvDis();
    if ( solverSystem( solver_ ).jit.debug.dump_asm && tool.disassembler.empty() )
        PHOENIX::print::warn( "--jit debug asm: spirv-dis not found; SPIR-V assembly will be skipped "
                              "(install the Vulkan SDK or put spirv-dis on PATH)" );
}

KernelRuntime::CompileOutcome KernelRuntimeVulkan::compileProgram( const DSL::DslKernel& meta,
                                                                   const DSL::JitToolchain& tool, bool want_asm ) {
    CompileOutcome out;

    // The disk cache stores the SPIR-V module and its reflection. The backend is
    // the first field of the toolchain tag, so a CUDA PTX entry for the same
    // emitted source can never be loaded here.
    const std::string tag = DSL::jitToolchainTag( "spirv", tool.arch_flag, tool.device_name, tool.driver_version );
    const std::string key = DSL::JitCache::keyFor( meta.source, tag );

    std::string spirv_bytes;
    std::string reflection;
    DSL::JitCache* cache = this->cache();
    // Both halves must hit: a module without its reflection cannot be bound.
    const bool hit = cache && cache->loadText( key + ".refl", reflection ) && cache->load( key, spirv_bytes );

    if ( !hit ) {
        const DSL::SlangOutput slang = DSL::runSlang( meta, tool, DSL::SlangTarget::SpirV, /*want_reflection=*/true );
        spirv_bytes.assign( reinterpret_cast<const char*>( slang.spirv.data() ), slang.spirv.size() );
        reflection = slang.reflection_json;
        if ( cache ) {
            cache->store( key, spirv_bytes );
            cache->storeText( key + ".refl", reflection );
        }
    }
    out.from_cache = hit;

    const std::vector<std::uint32_t> words = spirvWords( spirv_bytes.data(), spirv_bytes.size(), meta.entry_name );
    // Static op mix from the SPIR-V. Counted from the same words the pipeline is
    // built from, cache hit or not.
    out.cost = VK::countSpirvOps( words.data(), words.size() );
    out.program = makeVulkanProgram( context_, words, meta.entry_name, reflection );

    // --jit debug asm: the disassembled SPIR-V module. Skipped on a disk-cache
    // hit (consistent with the CUDA dumps) and when spirv-dis is unavailable.
    if ( want_asm && !out.from_cache && !tool.disassembler.empty() ) {
        const std::string spv_path = tool.work_dir + "/" + meta.entry_name + ".spv";
        const std::string asm_path = tool.work_dir + "/" + meta.entry_name + ".spvasm";
        {
            std::ofstream sf( spv_path, std::ios::binary );
            if ( sf ) sf.write( spirv_bytes.data(), std::streamsize( spirv_bytes.size() ) );
        }
        // The `call` prefix dodges cmd.exe's /c leading-quote rule, which would
        // otherwise split a quoted "C:\Program Files\..." path at its first space.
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

} // namespace PHOENIX
