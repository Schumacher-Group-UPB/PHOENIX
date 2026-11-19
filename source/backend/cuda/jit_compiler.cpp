/**
 * @file jit_compiler.cpp
 * @brief The CUDA half of the JIT pipeline: CUDA C++ through NVRTC into a CUmodule.
 *
 * The Slang-to-CUDA-C++ step it drives lives in the shared DSL frontend, which the Vulkan backend
 * uses too.
 */

#include "backend/cuda/jit_compiler.hpp"

#include "dsl/slang_frontend.hpp"

#include <vector>

namespace PHOENIX::DSL {

namespace {

/**
 * @brief Whether the kernel needs the half-precision support flag.
 * @param[in] kernel [const DslKernel&] Emitted kernel whose bindings and vectors are inspected.
 * @return [bool] true when any binding or vector resolves to float16.
 * @note Matrix and shared bindings can resolve to float16 as well (a demoted pump or potential
 * buffer), not just the declared vector types.
 */
bool usesHalf( const DslKernel& kernel ) {
    for ( VectorType t : kernel.used_vectors )
        if ( t == VectorType::Float16 ) return true;
    for ( const Binding& b : kernel.bindings )
        if ( b.selected == VectorType::Float16 ) return true;
    return false;
}

}

JitCompiler::Result JitCompiler::compile( const DslKernel& kernel, const JitToolchain& tool ) {
    if ( cache_ ) {
        const std::string key = JitCache::keyFor( kernel.source,
            jitToolchainTag( "cuda", tool.arch_flag, tool.device_name, tool.driver_version ) );
        std::string cached_ptx;
        if ( cache_->load( key, cached_ptx ) ) {
            Result res{ NVRTC::CudaModule( cached_ptx ), cached_ptx, "", "JIT disk cache hit" };
            res.from_cache = true;
            return res;
        }
        Result res = compileSlow( kernel, tool );
        if ( !res.ptx.empty() ) cache_->store( key, res.ptx );
        return res;
    }
    return compileSlow( kernel, tool );
}

JitCompiler::Result JitCompiler::compileSlow( const DslKernel& kernel, const JitToolchain& tool ) {
    const std::string cu = runSlang( kernel, tool, SlangTarget::Cuda ).text;
    Result res = compileCu( cu, kernel.entry_name, usesHalf( kernel ), tool );
    res.cuda = cu;
    return res;
}

JitCompiler::Result JitCompiler::compileCu( const std::string& cuda_source, const std::string& name,
                                            bool needs_half, const JitToolchain& tool ) {
    std::vector<std::string> opts = { tool.arch_flag, "-std=c++17" };
    if ( needs_half ) {
        opts.push_back( "-DSLANG_CUDA_ENABLE_HALF" );
        opts.push_back( "--include-path" );
        opts.push_back( tool.cuda_include );
    }
    NVRTC::NvrtcProgram prog( cuda_source, name, opts );
    return Result{ NVRTC::CudaModule( prog.ptx() ), prog.ptx(), prog.cubin(), prog.log() };
}

}
