// Slang frontend implementation (include/dsl/slang_frontend.hpp).
// Extracted from JitCompiler so the CUDA and Vulkan backends share one slangc
// invocation path; JitCompiler now only owns the CUDA C++ -> PTX half.

#include "dsl/slang_frontend.hpp"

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

} // namespace

const char* slangTargetName( SlangTarget target ) {
    return target == SlangTarget::SpirV ? "spirv" : "cuda";
}

SlangOutput runSlang( const DslKernel& kernel, const JitToolchain& tool, SlangTarget target,
                      bool want_reflection ) {
    if ( tool.slangc.empty() )
        throw std::runtime_error( "SlangFrontend: slangc path is empty (PHOENIX_SLANGC not defined?)" );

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
    cmd += " -line-directive-mode none -I " + tool.prelude_dir;
    if ( want_reflection ) cmd += " -reflection-json \"" + refl_path + "\"";
    cmd += " -o \"" + out_path + "\" \"" + slang_path + "\"";
    if ( !tool.quiet ) std::printf( "  slangc: %s\n", cmd.c_str() );

    const int rc = std::system( cmd.c_str() );
    if ( rc != 0 || !fileExists( out_path ) )
        throw std::runtime_error( std::string( "SlangFrontend: slangc -target " ) + slangTargetName( target )
                                  + " failed (rc=" + std::to_string( rc ) + ") for " + slang_path );

    SlangOutput out;
    if ( target == SlangTarget::SpirV )
        out.spirv = readBinaryFile( out_path );
    else
        out.text = readTextFile( out_path );
    if ( want_reflection ) out.reflection_json = readTextFile( refl_path );
    return out;
}

} // namespace PHOENIX::DSL
