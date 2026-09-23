#include "dsl/slang_frontend.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "misc/print.hpp"

namespace PHOENIX::DSL {

namespace {

bool fileExists( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    return f.good();
}

void writeFile( const std::string& path, const std::string& text ) {
    std::ofstream f( path, std::ios::binary );
    if ( !f )
        throw std::runtime_error( "SlangFrontend: cannot write " + path );
    f << text;
}

std::string readTextFile( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    if ( !f ) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::vector<std::uint8_t> readBinaryFile( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    if ( !f ) return {};
    return std::vector<std::uint8_t>( std::istreambuf_iterator<char>( f ), std::istreambuf_iterator<char>() );
}

// CUDA-target codegen hints that Slang does not emit itself.
//
// Slang lowers `[numthreads(N)]` into the launch configuration but writes no
// `__launch_bounds__`, and it wraps every buffer in a by-value `StructuredBuffer`
// whose `T* data` member carries no `__restrict__`. Both are recoverable with a
// small, deterministic textual pass over the CUDA C++ translation:
//
//   - `__launch_bounds__(N)` tells ptxas the real block size, so it can size
//     registers for the occupancy the launch actually allows. Without it ptxas
//     must assume the device maximum block, which biases it toward more
//     registers per thread (and fewer resident blocks) than this launch needs.
//   - `__restrict__` on the StructuredBuffer data member lets NVRTC prove the
//     distinct buffer params do not alias, which is what lets it CSE the
//     repeated uniform scalar loads across a store to an output buffer.
//
// Applied only for the CUDA target: neither spelling is valid Slang/SPIR-V, and
// the Vulkan path consumes the SPIR-V module, not this text. The pass is a pure
// function of the emitted source, so the disk-cache key (which hashes the
// emitted Slang source) stays correct.
std::string injectCudaCodegenHints( std::string cu, const DslKernel& kernel ) {
    if ( const auto it = kernel.defines.find( "PHOENIX_BLOCK_SIZE" ); it != kernel.defines.end() ) {
        const std::string needle = "extern \"C\" __global__ void " + kernel.entry_name + "(";
        const std::size_t at = cu.find( needle );
        if ( at != std::string::npos ) {
            const std::string repl =
                "extern \"C\" __global__ void __launch_bounds__(" + it->second + ") " + kernel.entry_name + "(";
            cu.replace( at, needle.size(), repl );
        }
    }

    // __restrict__ on the StructuredBuffer data member. Anchor on the template
    // definition so the (unrelated) other `T* data;` members are untouched.
    const std::string struct_anchor = "struct StructuredBuffer\n{";
    const std::size_t s = cu.find( struct_anchor );
    if ( s != std::string::npos ) {
        const std::string member = "\n    T* data;";
        const std::size_t m = cu.find( member, s );
        if ( m != std::string::npos )
            cu.replace( m, member.size(), "\n    T* __restrict__ data;" );
    }
    return cu;
}

} // namespace

const char* slangTargetName( SlangTarget target ) {
    return target == SlangTarget::SpirV ? "spirv" : "cuda";
}

SlangOutput runSlang( const DslKernel& kernel, const JitToolchain& tool, SlangTarget target,
                      bool want_reflection ) {
    if ( tool.slangc.empty() )
        throw std::runtime_error(
            "Slang compiler (slangc) was not found. PHOENIX compiles its physics kernels at runtime and "
            "needs Slang: extract a Slang release (slangc + slang-compiler.dll beside it) next to the "
            "PHOENIX executable, or put slangc on PATH, or set PHOENIX_SLANGC. "
            "Downloads: https://github.com/shader-slang/slang/releases" );

    const std::string stem = tool.work_dir + "/" + kernel.entry_name;
    const std::string slang_path = stem + ".slang";
    const std::string out_path = target == SlangTarget::SpirV ? stem + ".spv" : stem + "_generated.cu";
    const std::string refl_path = stem + "_reflection.json";
    writeFile( slang_path, kernel.source );

    std::string cmd = tool.slangc;
    cmd += " -target ";
    cmd += slangTargetName( target );
    // -line-directive-mode none keeps the emitted CUDA free of #line directives
    // pointing at the scratch file; harmless (and equally wanted) for SPIR-V.
    // No -I: the prelude is baked into kernel.source (see skeleton.cpp), so the
    // emitted source is self-contained and no prelude directory ships.
    cmd += " -line-directive-mode none";
    if ( want_reflection ) cmd += " -reflection-json \"" + refl_path + "\"";
    cmd += " -o \"" + out_path + "\" \"" + slang_path + "\"";
    if ( !tool.quiet ) PHOENIX::print::debug( "slangc: " + cmd );

    const int rc = std::system( cmd.c_str() );
    if ( rc != 0 || !fileExists( out_path ) )
        throw std::runtime_error( std::string( "SlangFrontend: slangc -target " ) + slangTargetName( target )
                                  + " failed (rc=" + std::to_string( rc ) + ") for " + slang_path );

    SlangOutput out;
    if ( target == SlangTarget::SpirV )
        out.spirv = readBinaryFile( out_path );
    else
        out.text = injectCudaCodegenHints( readTextFile( out_path ), kernel );
    if ( want_reflection ) out.reflection_json = readTextFile( refl_path );
    return out;
}

} // namespace PHOENIX::DSL
