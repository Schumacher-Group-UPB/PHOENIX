/**
 * @file slang_frontend.cpp
 * @brief Invokes slangc and post-processes its output for the requested target.
 */

#include "dsl/slang_frontend.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "misc/print.hpp"

namespace PHOENIX::DSL {

namespace {

/**
 * @brief True when @p path can be opened for reading.
 * @param[in] path [const std::string&] File path.
 * @return [bool] True when the file opens.
 */
bool fileExists( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    return f.good();
}

/**
 * @brief Writes @p text to @p path.
 * @param[in] path [const std::string&] Destination path, truncated if present.
 * @param[in] text [const std::string&] Contents to write.
 * @throws std::runtime_error When the file cannot be opened for writing.
 */
void writeFile( const std::string& path, const std::string& text ) {
    std::ofstream f( path, std::ios::binary );
    if ( !f )
        throw std::runtime_error( "SlangFrontend: cannot write " + path );
    f << text;
}

/**
 * @brief Reads @p path as text; empty when it cannot be opened.
 * @param[in] path [const std::string&] File path.
 * @return [std::string] File contents, or an empty string when unreadable.
 */
std::string readTextFile( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    if ( !f ) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/**
 * @brief Reads @p path as bytes; empty when it cannot be opened.
 * @param[in] path [const std::string&] File path.
 * @return [std::vector<std::uint8_t>] File bytes, or an empty vector when unreadable.
 */
std::vector<std::uint8_t> readBinaryFile( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    if ( !f ) return {};
    return std::vector<std::uint8_t>( std::istreambuf_iterator<char>( f ), std::istreambuf_iterator<char>() );
}

/**
 * @brief Adds the CUDA codegen hints Slang does not emit.
 * Slang writes no `__launch_bounds__` and no `__restrict__` on the
 * `StructuredBuffer::data` member, so a deterministic textual pass adds both: the
 * former lets ptxas size registers for the real block size instead of the device
 * maximum, the latter lets NVRTC prove distinct buffers do not alias and CSE uniform
 * scalar loads. Applied only for the CUDA target, since neither spelling is valid for
 * SPIR-V, and it is a pure function of the emitted source so the cache key stays right.
 * @param[in] cu [std::string] Generated CUDA translation unit.
 * @param[in] kernel [const DslKernel&] Kernel supplying the entry name and the PHOENIX_BLOCK_SIZE define.
 * @return [std::string] CUDA source with the launch bounds and restrict qualifier added where the anchors are found.
 */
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

}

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

}
