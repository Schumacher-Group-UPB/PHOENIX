// JitCompiler implementation (include/backend/cuda/jit_compiler.hpp).
// The CUDA half of the JIT pipeline: CUDA C++ -> NVRTC -> PTX -> CUmodule. The
// Slang -> CUDA C++ step it drives lives in dsl/slang_frontend.hpp, which the
// Vulkan backend shares.

#include "backend/cuda/jit_compiler.hpp"

#include "dsl/slang_frontend.hpp"

#include <vector>

namespace PHOENIX::DSL {

namespace {

bool usesHalf( const DslKernel& kernel ) {
    for ( VectorType t : kernel.used_vectors )
        if ( t == VectorType::Float16 ) return true;
    // Matrix / shared bindings can also resolve to float16 (a demoted pump or
    // potential buffer); NVRTC then needs the half support flag too.
    for ( const Binding& b : kernel.bindings )
        if ( b.selected == VectorType::Float16 ) return true;
    return false;
}

} // namespace

JitCompiler::Result JitCompiler::compile( const DslKernel& kernel, const JitToolchain& tool ) {
    if ( cache_ ) {
        const std::string key = JitCache::keyFor( kernel.source,
            jitToolchainTag( "cuda", tool.arch_flag, tool.device_name, tool.driver_version, tool.prelude_hash ) );
        std::string cached_ptx;
        if ( cache_->load( key, cached_ptx ) ) {
            Result res{ NVRTC::CudaModule( cached_ptx ), cached_ptx, "JIT disk cache hit" };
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
    // NVRTC has no -O0..-O3 option (it rejects -O3 with "unrecognized option");
    // optimization is ON by default unless -G (debug) is passed.
    std::vector<std::string> opts = { tool.arch_flag, "-std=c++17" };
    if ( needs_half ) {
        opts.push_back( "-DSLANG_CUDA_ENABLE_HALF" );
        opts.push_back( "--include-path" );
        opts.push_back( tool.cuda_include );
    }
    NVRTC::NvrtcProgram prog( cuda_source, name, opts );
    return Result{ NVRTC::CudaModule( prog.ptx() ), prog.ptx(), prog.log() };
}

} // namespace PHOENIX::DSL
