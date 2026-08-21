// JitCompiler implementation (include/dsl/jit_compiler.hpp).
// Promotes the parser-test's runSlangc + compileCu into the library so the
// main solver and the DSL tests share one compile path.

#include "dsl/jit_compiler.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace PHOENIX::DSL {

namespace {

bool fileExists( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    return f.good();
}

void writeFile( const std::string& path, const std::string& text ) {
    std::ofstream f( path, std::ios::binary );
    if ( !f )
        throw std::runtime_error( "JitCompiler: cannot write " + path );
    f << text;
}

std::string readFile( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    if ( !f ) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Slang -> CUDA C++ via slangc. Returns the emitted CUDA source.
std::string runSlangc( const std::string& slang_path, const std::string& cu_out,
                       const JitToolchain& tool ) {
    std::string cmd = tool.slangc;
    if ( cmd.empty() )
        throw std::runtime_error( "JitCompiler: slangc path is empty (PHOENIX_SLANGC not defined?)" );
    cmd += " -target cuda -line-directive-mode none -I " + tool.prelude_dir;
    cmd += " -o \"" + cu_out + "\" \"" + slang_path + "\"";
    if ( !tool.quiet ) std::printf( "  slangc: %s\n", cmd.c_str() );
    const int rc = std::system( cmd.c_str() );
    if ( rc != 0 || !fileExists( cu_out ) )
        throw std::runtime_error( "JitCompiler: slangc failed (rc=" + std::to_string( rc ) + ") for " + slang_path );
    return readFile( cu_out );
}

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
            jitToolchainTag( tool.arch_flag, tool.device_name, tool.driver_version ) );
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
    const std::string slang_path = tool.work_dir + "/" + kernel.entry_name + ".slang";
    const std::string cu_path = tool.work_dir + "/" + kernel.entry_name + "_generated.cu";
    writeFile( slang_path, kernel.source );
    const std::string cu = runSlangc( slang_path, cu_path, tool );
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
