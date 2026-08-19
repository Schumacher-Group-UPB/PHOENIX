#pragma once

// RAII wrapper around the I1 NVRTC pipeline (B234 subplan 12 spike; the seed
// of the JIT-phase compile pipeline, reused by subplans 13/17). Two small,
// single-responsibility classes:
//
//   NvrtcProgram — owns an nvrtcProgram. Compiles a self-contained CUDA C++
//                  source string (as produced by Slang -> CUDA C++ emission)
//                  with the given options and exposes the PTX; a failed compile
//                  throws std::runtime_error carrying the NVRTC compile log.
//   CudaModule   — owns a CUmodule loaded from PTX, resolves kernels by name
//                  (cuModuleGetFunction) and launches them with cuLaunchKernel
//                  through a void** argument array (I1/H2: kernels operate only
//                  on raw pointers).
//
// Both are move-only and throw on error; there is no CUDA return code to check
// at call sites. Driver-API calls require a current context (the harness
// retains the primary context at startup).

#include <nvrtc.h>
#include <cuda.h>
#include <cuda_runtime_api.h> // dim3 for CudaModule::launch (host-safe header)

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace PHOENIX::DSL::NVRTC {

namespace detail {

[[noreturn]] inline void fail( const std::string& what ) {
    throw std::runtime_error( what );
}

inline void check( nvrtcResult r, const std::string& what ) {
    if ( r != NVRTC_SUCCESS )
        fail( what + ": " + nvrtcGetErrorString( r ) );
}

inline void check( CUresult r, const std::string& what ) {
    if ( r == CUDA_SUCCESS ) return;
    const char* str = nullptr;
    cuGetErrorString( r, &str );
    fail( what + ": " + ( str ? str : "unknown CUDA error" ) );
}

} // namespace detail

// Compiles a CUDA C++ source string to PTX via NVRTC.
class NvrtcProgram {
   public:
    // `options` are passed verbatim to nvrtcCompileProgram (e.g. -arch=sm_86,
    // -O3, -std=c++17). `name` is the informational NVRTC program name.
    NvrtcProgram( std::string source, std::string name, std::vector<std::string> options )
        : source_( std::move( source ) ), name_( std::move( name ) ), options_( std::move( options ) ) {
        detail::check( nvrtcCreateProgram( &program_, source_.c_str(), name_.c_str(), 0, nullptr, nullptr ),
                       "nvrtcCreateProgram" );
        compile();
    }

    ~NvrtcProgram() {
        if ( program_ ) nvrtcDestroyProgram( &program_ );
    }

    NvrtcProgram( const NvrtcProgram& ) = delete;
    NvrtcProgram& operator=( const NvrtcProgram& ) = delete;
    NvrtcProgram( NvrtcProgram&& other ) noexcept : program_( other.program_ ), source_( std::move( other.source_ ) ),
        name_( std::move( other.name_ ) ), options_( std::move( other.options_ ) ), ptx_( std::move( other.ptx_ ) ),
        log_( std::move( other.log_ ) ) {
        other.program_ = nullptr;
    }
    NvrtcProgram& operator=( NvrtcProgram&& other ) noexcept {
        if ( this != &other ) {
            if ( program_ ) nvrtcDestroyProgram( &program_ );
            program_  = other.program_;
            source_   = std::move( other.source_ );
            name_     = std::move( other.name_ );
            options_  = std::move( other.options_ );
            ptx_      = std::move( other.ptx_ );
            log_      = std::move( other.log_ );
            other.program_ = nullptr;
        }
        return *this;
    }

    const std::string& ptx() const { return ptx_; }
    const std::string& log() const { return log_; }

   private:
    void compile() {
        // The const char* pointers only need to stay valid for the duration of
        // nvrtcCompileProgram; they point into options_ (owned by this object).
        std::vector<const char*> opt_ptrs;
        opt_ptrs.reserve( options_.size() );
        for ( const auto& opt : options_ )
            opt_ptrs.push_back( opt.c_str() );

        nvrtcResult r = nvrtcCompileProgram( program_, int( opt_ptrs.size() ), opt_ptrs.data() );
        if ( r != NVRTC_SUCCESS ) {
            size_t log_size = 0;
            nvrtcGetProgramLogSize( program_, &log_size );
            if ( log_size > 0 ) {
                log_.resize( log_size );
                nvrtcGetProgramLog( program_, log_.data() );
            }
            detail::fail( "NVRTC compile failed (" + name_ + "): " + nvrtcGetErrorString( r )
                          + ( log_.empty() ? "" : "\n" + log_ ) );
        }
        size_t ptx_size = 0;
        detail::check( nvrtcGetPTXSize( program_, &ptx_size ), "nvrtcGetPTXSize" );
        ptx_.resize( ptx_size );
        detail::check( nvrtcGetPTX( program_, ptx_.data() ), "nvrtcGetPTX" );
    }

    nvrtcProgram program_ = nullptr;
    std::string source_;
    std::string name_;
    std::vector<std::string> options_;
    std::string ptx_;
    std::string log_;
};

// Owns a loaded CUmodule and resolves/launches its kernels.
class CudaModule {
   public:
    explicit CudaModule( const std::string& ptx ) {
        detail::check( cuModuleLoadData( &module_, ptx.c_str() ), "cuModuleLoadData" );
    }
    ~CudaModule() {
        if ( module_ ) cuModuleUnload( module_ );
    }

    CudaModule( const CudaModule& ) = delete;
    CudaModule& operator=( const CudaModule& ) = delete;
    CudaModule( CudaModule&& other ) noexcept : module_( other.module_ ) { other.module_ = nullptr; }
    CudaModule& operator=( CudaModule&& other ) noexcept {
        if ( this != &other ) {
            if ( module_ ) cuModuleUnload( module_ );
            module_ = other.module_;
            other.module_ = nullptr;
        }
        return *this;
    }

    CUfunction kernel( const char* name ) const {
        CUfunction fn = nullptr;
        detail::check( cuModuleGetFunction( &fn, module_, name ), std::string( "cuModuleGetFunction(" ) + name + ")" );
        return fn;
    }

    // `args` is the I1 void** array: one entry per kernel parameter, each
    // pointing at the by-value argument (scalars) or at the pointer value
    // (buffer params, incl. Slang's 16-byte StructuredBuffer layout).
    void launch( CUfunction fn, dim3 grid, dim3 block, void** args, CUstream stream = nullptr, size_t shared = 0 ) const {
        detail::check( cuLaunchKernel( fn, grid.x, grid.y, grid.z, block.x, block.y, block.z, shared, stream, args, nullptr ),
                       "cuLaunchKernel" );
    }

   private:
    CUmodule module_ = nullptr;
};

} // namespace PHOENIX::DSL::NVRTC
