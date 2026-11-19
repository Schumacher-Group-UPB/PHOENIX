#pragma once

/**
 * @file jit_compiler.hpp
 * @brief The CUDA half of the runtime JIT pipeline: Slang source to CUDA C++ to PTX to a loaded
 *        module, ready for cuLaunchKernel.
 *
 * The Slang -> CUDA C++ step is shared with the Vulkan backend; everything from NVRTC on is
 * CUDA-only, which is why this lives here. Toolchain paths arrive through JitToolchain.
 */

#include <string>
#include <vector>

#include "backend/cuda/nvrtc/nvrtc.hpp"
#include "dsl/jit_cache.hpp"
#include "dsl/jit_toolchain.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Moves the Slang -> CUDA C++ -> PTX pipeline into one unit.
 * @note compile() is the runtime kernel path (slangc then NVRTC); compileCu() is NVRTC-only, for
 * sources emitted at build time.
 */
class JitCompiler {
   public:
    /**
     * @brief One compile's artefacts and diagnostics.
     */
    struct Result {
        /**
         * @brief Assembles a result from its parts.
         * @param[in] m [NVRTC::CudaModule] Loaded module.
         * @param[in] p [std::string] PTX text.
         * @param[in] cb [std::string] Cubin bytes.
         * @param[in] l [std::string] NVRTC compile log.
         */
        Result( NVRTC::CudaModule m, std::string p, std::string cb, std::string l )
            : module( std::move( m ) ), ptx( std::move( p ) ), cubin( std::move( cb ) ), log( std::move( l ) ) {}
        NVRTC::CudaModule module; ///< move-only (owns the loaded CUmodule)
        std::string ptx; ///< the PTX produced by NVRTC
        std::string cubin; ///< SASS-bearing cubin from NVRTC; empty on a disk-cache hit
        std::string log; ///< NVRTC's compile log (empty on success)
        std::string cuda; ///< slangc's CUDA C++ translation; empty for compileCu() and on a cache hit
        bool from_cache = false; ///< true when compile() hit the disk cache, so no slangc or NVRTC ran
    };

    /**
     * @brief The disk cache is opt-in: without one, every compile runs the full pipeline.
     */
    JitCompiler() = default;
    /**
     * @brief Attaches the shared disk cache; nullptr disables caching.
     * @param[in,out] cache [JitCache*] Disk cache shared across compiles; not owned and must outlive the compiler.
     */
    void setCache( JitCache* cache ) { cache_ = cache; }

    /**
     * @brief Slang -> CUDA C++ -> NVRTC -> module for an emitted kernel.
     * The cache key folds the source and the toolchain tag, so a hit skips both the Slang frontend and
     * NVRTC; the PTX is stored only after a compile that produced any.
     * @param[in] kernel [const DslKernel&] Emitted kernel whose Slang source is compiled.
     * @param[in] tool [const JitToolchain&] Toolchain identity and options.
     * @return [Result] Module and artefacts; from_cache is set on a disk-cache hit.
     */
    Result compile( const DslKernel& kernel, const JitToolchain& tool );

    /**
     * @brief NVRTC-only entry for CUDA sources already translated by slangc.
     * NVRTC has no -O0..-O3 option and rejects -O3, so optimisation stays on by default unless -G is
     * passed. The half support flag brings its own include path.
     * @param[in] cuda_source [const std::string&] CUDA C++ source already translated by slangc.
     * @param[in] name [const std::string&] Kernel name used in diagnostics.
     * @param[in] needs_half [bool] true when the source needs the CUDA half-precision headers on the include path.
     * @param[in] tool [const JitToolchain&] Toolchain identity and options.
     * @return [Result] Module and artefacts of the NVRTC compile.
     */
    Result compileCu( const std::string& cuda_source, const std::string& name,
                      bool needs_half, const JitToolchain& tool );

   private:
    /**
     * @brief Runs the Slang frontend and then NVRTC, keeping the CUDA C++ for the debug dump.
     * @param[in] kernel [const DslKernel&] Emitted kernel whose Slang source is compiled.
     * @param[in] tool [const JitToolchain&] Toolchain identity and options.
     * @return [Result] Module and artefacts, with the CUDA C++ kept in Result::cuda.
     */
    Result compileSlow( const DslKernel& kernel, const JitToolchain& tool );

    JitCache* cache_ = nullptr; ///< the shared disk cache, or null
};
}
