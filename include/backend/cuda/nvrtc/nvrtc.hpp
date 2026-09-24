#pragma once

/**
 * @file nvrtc.hpp
 * @brief RAII wrapper around the NVRTC pipeline. Two small, single-responsibility
 *        classes:
 *
 *   NvrtcProgram — owns an nvrtcProgram. Compiles a self-contained CUDA C++
 *                  source string (as produced by Slang -> CUDA C++ emission)
 *                  with the given options and exposes the PTX; a failed compile
 *                  throws std::runtime_error carrying the NVRTC compile log.
 *   CudaModule   — owns a CUmodule loaded from PTX, resolves kernels by name
 *                  (cuModuleGetFunction) and launches them with cuLaunchKernel
 *                  through a void** argument array (kernels operate only on raw
 *                  pointers).
 *
 * Both are move-only and throw on error; there is no CUDA return code to check
 * at call sites. Driver-API calls require a current context (the harness
 * retains the primary context at startup).
 */

#include <nvrtc.h>
#include <cuda.h>
#include <cuda_runtime_api.h> // dim3 for CudaModule::launch (host-safe header)

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace PHOENIX::DSL::NVRTC {

namespace detail {

/**
 * @brief Throw a std::runtime_error with the given message.
 */
[[noreturn]] inline void fail( const std::string& what ) {
    throw std::runtime_error( what );
}

/**
 * @brief Throw when an NVRTC call did not succeed.
 */
inline void check( nvrtcResult r, const std::string& what ) {
    if ( r != NVRTC_SUCCESS )
        fail( what + ": " + nvrtcGetErrorString( r ) );
}

/**
 * @brief Throw when a CUDA driver call did not succeed.
 */
inline void check( CUresult r, const std::string& what ) {
    if ( r == CUDA_SUCCESS ) return;
    const char* str = nullptr;
    cuGetErrorString( r, &str );
    fail( what + ": " + ( str ? str : "unknown CUDA error" ) );
}

} // namespace detail

/**
 * @brief Compiles a CUDA C++ source string to PTX via NVRTC.
 */
class NvrtcProgram {
   public:
    /**
     * @brief `options` are passed verbatim to nvrtcCompileProgram (e.g. -arch=sm_86,
     * -O3, -std=c++17). `name` is the informational NVRTC program name.
     */
    NvrtcProgram( std::string source, std::string name, std::vector<std::string> options )
        : source_( std::move( source ) ), name_( std::move( name ) ), options_( std::move( options ) ) {
        detail::check( nvrtcCreateProgram( &program_, source_.c_str(), name_.c_str(), 0, nullptr, nullptr ),
                       "nvrtcCreateProgram" );
        compile();
    }

    /**
     * @brief Destroy the underlying nvrtcProgram.
     */
    ~NvrtcProgram() {
        if ( program_ ) nvrtcDestroyProgram( &program_ );
    }

    /**
     * @brief Non-copyable: owns the nvrtcProgram handle.
     */
    NvrtcProgram( const NvrtcProgram& ) = delete;
    /**
     * @brief Non-copyable: owns the nvrtcProgram handle.
     */
    NvrtcProgram& operator=( const NvrtcProgram& ) = delete;
    /**
     * @brief Move-construct, transferring ownership of the program handle.
     */
    NvrtcProgram( NvrtcProgram&& other ) noexcept : program_( other.program_ ), source_( std::move( other.source_ ) ),
        name_( std::move( other.name_ ) ), options_( std::move( other.options_ ) ), ptx_( std::move( other.ptx_ ) ),
        cubin_( std::move( other.cubin_ ) ), log_( std::move( other.log_ ) ) {
        other.program_ = nullptr;
    }
    /**
     * @brief Move-assign, transferring ownership of the program handle.
     */
    NvrtcProgram& operator=( NvrtcProgram&& other ) noexcept {
        if ( this != &other ) {
            if ( program_ ) nvrtcDestroyProgram( &program_ );
            program_  = other.program_;
            source_   = std::move( other.source_ );
            name_     = std::move( other.name_ );
            options_  = std::move( other.options_ );
            ptx_      = std::move( other.ptx_ );
            cubin_    = std::move( other.cubin_ );
            log_      = std::move( other.log_ );
            other.program_ = nullptr;
        }
        return *this;
    }

    /**
     * @brief The PTX produced by the compile.
     */
    const std::string& ptx() const { return ptx_; }
    /**
     * @brief The cubin produced alongside the PTX when `-arch` names a real
     *        architecture (sm_XX), as it does for every runtime kernel. Empty for
     *        a virtual architecture; used to disassemble SASS.
     */
    const std::string& cubin() const { return cubin_; }
    /**
     * @brief The NVRTC compile log (empty on success).
     */
    const std::string& log() const { return log_; }

   private:
    /**
     * @brief Compile the source and capture the PTX/log.
     */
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

        // Cubin is produced only when -arch names a real architecture (sm_XX);
        // for a virtual architecture its size comes back 0 and we leave this
        // empty. Fetched unconditionally because the memcpy is negligible beside
        // the compile, and it is what makes `--jit debug asm` SASS possible.
        size_t cubin_size = 0;
        if ( nvrtcGetCUBINSize( program_, &cubin_size ) == NVRTC_SUCCESS && cubin_size > 0 ) {
            cubin_.resize( cubin_size );
            if ( nvrtcGetCUBIN( program_, cubin_.data() ) != NVRTC_SUCCESS ) cubin_.clear();
        }
    }

    nvrtcProgram program_ = nullptr; ///< the owned NVRTC program handle
    std::string source_; ///< the CUDA C++ source
    std::string name_; ///< the informational program name
    std::vector<std::string> options_; ///< options passed to nvrtcCompileProgram
    std::string ptx_; ///< the produced PTX
    std::string cubin_; ///< the produced cubin (empty for a virtual architecture)
    std::string log_; ///< the compile log
};

/**
 * @brief Owns a loaded CUmodule and resolves/launches its kernels.
 */
class CudaModule {
   public:
    /**
     * @brief Load a module from PTX.
     */
    explicit CudaModule( const std::string& ptx ) {
        detail::check( cuModuleLoadData( &module_, ptx.c_str() ), "cuModuleLoadData" );
    }
    /**
     * @brief Unload the module.
     */
    ~CudaModule() {
        if ( module_ ) cuModuleUnload( module_ );
    }

    /**
     * @brief Non-copyable: owns the CUmodule handle.
     */
    CudaModule( const CudaModule& ) = delete;
    /**
     * @brief Non-copyable: owns the CUmodule handle.
     */
    CudaModule& operator=( const CudaModule& ) = delete;
    /**
     * @brief Move-construct, transferring ownership of the module handle.
     */
    CudaModule( CudaModule&& other ) noexcept : module_( other.module_ ) { other.module_ = nullptr; }
    /**
     * @brief Move-assign, transferring ownership of the module handle.
     */
    CudaModule& operator=( CudaModule&& other ) noexcept {
        if ( this != &other ) {
            if ( module_ ) cuModuleUnload( module_ );
            module_ = other.module_;
            other.module_ = nullptr;
        }
        return *this;
    }

    /**
     * @brief Resolve a kernel entry point by name.
     */
    CUfunction kernel( const char* name ) const {
        CUfunction fn = nullptr;
        detail::check( cuModuleGetFunction( &fn, module_, name ), std::string( "cuModuleGetFunction(" ) + name + ")" );
        return fn;
    }

    /**
     * @brief Launch a resolved kernel.
     *
     * `args` is the void** array: one entry per kernel parameter, each
     * pointing at the by-value argument (scalars) or at the pointer value
     * (buffer params, incl. Slang's 16-byte StructuredBuffer layout).
     */
    void launch( CUfunction fn, dim3 grid, dim3 block, void** args, CUstream stream = nullptr, size_t shared = 0 ) const {
        detail::check( cuLaunchKernel( fn, grid.x, grid.y, grid.z, block.x, block.y, block.z, shared, stream, args, nullptr ),
                       "cuLaunchKernel" );
    }

   private:
    CUmodule module_ = nullptr; ///< the loaded module
};

} // namespace PHOENIX::DSL::NVRTC
