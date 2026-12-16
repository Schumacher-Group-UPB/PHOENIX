#pragma once

/**
 * @file nvrtc.hpp
 * @brief RAII wrappers around the NVRTC compile and CUmodule load pipeline.
 *
 * NvrtcProgram compiles a self-contained CUDA C++ source string to PTX and exposes the cubin and
 * log; CudaModule loads PTX and launches kernels. Both are move-only and throw on error, and
 * driver calls require a current context.
 */

#include <nvrtc.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace PHOENIX::DSL::NVRTC {

namespace detail {

/**
 * @brief Throws a std::runtime_error with the given message.
 * @param[in] what [const std::string&] Error message.
 * @throws std::runtime_error always.
 */
[[noreturn]] inline void fail( const std::string& what ) {
    throw std::runtime_error( what );
}

/**
 * @brief Throws when an NVRTC call did not succeed.
 * @param[in] r [nvrtcResult] NVRTC result code; NVRTC_SUCCESS is a no-op.
 * @param[in] what [const std::string&] Description of the failed operation, included in the message.
 */
inline void check( nvrtcResult r, const std::string& what ) {
    if ( r != NVRTC_SUCCESS )
        fail( what + ": " + nvrtcGetErrorString( r ) );
}

/**
 * @brief Throws when a CUDA driver call did not succeed.
 * @param[in] r [CUresult] CUDA driver result code; CUDA_SUCCESS is a no-op.
 * @param[in] what [const std::string&] Description of the failed operation, included in the message.
 */
inline void check( CUresult r, const std::string& what ) {
    if ( r == CUDA_SUCCESS ) return;
    const char* str = nullptr;
    cuGetErrorString( r, &str );
    fail( what + ": " + ( str ? str : "unknown CUDA error" ) );
}

}

/**
 * @brief Compiles a CUDA C++ source string to PTX via NVRTC.
 */
class NvrtcProgram {
   public:
    /**
     * @brief Compiles @p source with @p options, which go verbatim to nvrtcCompileProgram.
     * @param[in] source [std::string] Source text to compile.
     * @param[in] name [std::string] Program name used in NVRTC diagnostics.
     * @param[in] options [std::vector<std::string>] Options passed verbatim to nvrtcCompileProgram.
     * @throws std::runtime_error carrying the NVRTC compile log on failure.
     */
    NvrtcProgram( std::string source, std::string name, std::vector<std::string> options )
        : source_( std::move( source ) ), name_( std::move( name ) ), options_( std::move( options ) ) {
        detail::check( nvrtcCreateProgram( &program_, source_.c_str(), name_.c_str(), 0, nullptr, nullptr ),
                       "nvrtcCreateProgram" );
        compile();
    }

    /**
     * @brief Destroys the underlying nvrtcProgram.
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
     * @return [NvrtcProgram&] Never returns; the operator is deleted.
     */
    NvrtcProgram& operator=( const NvrtcProgram& ) = delete;
    /**
     * @brief Move-constructs, transferring ownership of the program handle.
     * @param[in] other [NvrtcProgram&&] Program whose handle is taken; left empty.
     */
    NvrtcProgram( NvrtcProgram&& other ) noexcept : program_( other.program_ ), source_( std::move( other.source_ ) ),
        name_( std::move( other.name_ ) ), options_( std::move( other.options_ ) ), ptx_( std::move( other.ptx_ ) ),
        cubin_( std::move( other.cubin_ ) ), log_( std::move( other.log_ ) ) {
        other.program_ = nullptr;
    }
    /**
     * @brief Move-assigns, transferring ownership of the program handle.
     * @param[in] other [NvrtcProgram&&] Program whose handle is taken; left empty.
     * @return [NvrtcProgram&] This object.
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
     * @return [const std::string&] PTX text.
     */
    const std::string& ptx() const { return ptx_; }
    /**
     * @brief The cubin produced alongside the PTX; empty for a virtual architecture.
     * @return [const std::string&] Cubin bytes.
     */
    const std::string& cubin() const { return cubin_; }
    /**
     * @brief The NVRTC compile log (empty on success).
     * @return [const std::string&] Log text.
     */
    const std::string& log() const { return log_; }

   private:
    /**
     * @brief Compiles the source and captures the PTX, cubin and log.
     * The cubin exists only when -arch names a real sm_XX architecture, so it is fetched
     * unconditionally and left empty when NVRTC reports no cubin.
     */
    void compile() {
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
 * @brief Owns a loaded CUmodule and resolves and launches its kernels.
 */
class CudaModule {
   public:
    /**
     * @brief Loads a module from @p ptx.
     * @param[in] ptx [const std::string&] PTX text to load with cuModuleLoadData.
     */
    explicit CudaModule( const std::string& ptx ) {
        detail::check( cuModuleLoadData( &module_, ptx.c_str() ), "cuModuleLoadData" );
    }
    /**
     * @brief Unloads the module.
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
     * @return [CudaModule&] Never returns; the operator is deleted.
     */
    CudaModule& operator=( const CudaModule& ) = delete;
    /**
     * @brief Move-constructs, transferring ownership of the module handle.
     * @param[in] other [CudaModule&&] Module whose handle is taken; left empty.
     */
    CudaModule( CudaModule&& other ) noexcept : module_( other.module_ ) { other.module_ = nullptr; }
    /**
     * @brief Move-assigns, transferring ownership of the module handle.
     * @param[in] other [CudaModule&&] Module whose handle is taken; left empty.
     * @return [CudaModule&] This object.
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
     * @brief Resolves a kernel entry point by name.
     * @param[in] name [const char*] Entry-point name as emitted in the PTX.
     * @return [CUfunction] Function handle, valid while the module lives.
     */
    CUfunction kernel( const char* name ) const {
        CUfunction fn = nullptr;
        detail::check( cuModuleGetFunction( &fn, module_, name ), std::string( "cuModuleGetFunction(" ) + name + ")" );
        return fn;
    }

    /**
     * @brief Launches a resolved kernel.
     * @param[in] fn [CUfunction] Resolved entry function.
     * @param[in] grid [dim3] Grid dimensions in blocks.
     * @param[in] block [dim3] Block dimensions in threads.
     * @param[in] args [void**] One void* per kernel parameter, pointing at the by-value scalar or at the buffer
     * pointer, including Slang's 16-byte StructuredBuffer layout.
     * @param[in] stream [CUstream] CUDA stream; nullptr is the default stream.
     * @param[in] shared [size_t] Dynamic shared memory in bytes.
     */
    void launch( CUfunction fn, dim3 grid, dim3 block, void** args, CUstream stream = nullptr, size_t shared = 0 ) const {
        detail::check( cuLaunchKernel( fn, grid.x, grid.y, grid.z, block.x, block.y, block.z, shared, stream, args, nullptr ),
                       "cuLaunchKernel" );
    }

   private:
    CUmodule module_ = nullptr; ///< the loaded module
};

}
