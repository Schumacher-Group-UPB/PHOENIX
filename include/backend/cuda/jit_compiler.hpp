#pragma once

/**
 * @file jit_compiler.hpp
 * @brief The runtime JIT compile pipeline, CUDA half: one DslKernel (complete
 *        Slang source, geometry + feature flags baked) -> slangc (Slang ->
 *        CUDA C++) -> NVRTC (CUDA C++ -> PTX) -> CudaModule, ready for
 *        cuLaunchKernel through a KernelArgList.
 *
 * The Slang -> CUDA C++ step is shared with the Vulkan backend
 * (dsl/slang_frontend.hpp); everything from NVRTC on is CUDA-only, which is why
 * this lives in backend/cuda rather than the shared phoenix_dsl_parser library.
 *
 * Toolchain paths are injected via JitToolchain so the compiler stays decoupled
 * from the build's compile definitions; the solver and the tests fill them
 * from PHOENIX_SLANGC / PHOENIX_PRELUDE_DIR / CUDA device properties.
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
 *
 * `compile` (slangc + NVRTC) is the runtime kernel path; `compileCu` (NVRTC
 * only) serves build-time-emitted CUDA sources (e.g. the spike/parser-test
 * references).
 */
class JitCompiler {
   public:
    struct Result {
        /**
         * @brief Assemble a compile result from its parts.
         */
        Result( NVRTC::CudaModule m, std::string p, std::string cb, std::string l )
            : module( std::move( m ) ), ptx( std::move( p ) ), cubin( std::move( cb ) ), log( std::move( l ) ) {}
        NVRTC::CudaModule module; ///< move-only (owns the loaded CUmodule)
        std::string ptx; ///< the PTX produced by NVRTC
        /**
         * @brief The cubin produced alongside the PTX (NVRTC emits it for a real
         * sm_XX arch). Kept so `--jit debug asm` can disassemble SASS; empty on a
         * disk-cache hit, where only the PTX is stored.
         */
        std::string cubin;
        std::string log; ///< NVRTC's compile log (empty on success)
        /**
         * @brief slangc's CUDA C++ translation of the Slang source. Populated by
         * compile(); empty for the compileCu() path, whose caller already has
         * it. Kept so `--jit debug cuda` can show what NVRTC actually sees.
         */
        std::string cuda;
        /**
         * @brief True when compile() returned a disk-cache hit (no slangc/NVRTC ran;
         * `cuda` is empty then). False for a fresh compile and for compileCu().
         */
        bool from_cache = false;
    };

    /**
     * @brief The disk cache is opt-in (default: no caching) so the parser/spike tests
     * keep their exact pipeline; the solver hands its JitCache via setCache.
     */
    JitCompiler() = default;
    /**
     * @brief Attach the shared disk cache (nullptr = no caching).
     */
    void setCache( JitCache* cache ) { cache_ = cache; }

    /**
     * @brief Slang -> CUDA C++ -> NVRTC -> module for an emitted kernel. `needs_half`
     * is derived from the kernel's used_vectors (Float16 in the Arguments ABI).
     */
    Result compile( const DslKernel& kernel, const JitToolchain& tool );

    /**
     * @brief NVRTC-only entry for CUDA sources already emitted by slangc (or produced
     * at build time by phoenix_emit_slang_cuda).
     */
    Result compileCu( const std::string& cuda_source, const std::string& name,
                      bool needs_half, const JitToolchain& tool );

   private:
    /**
     * @brief slangc + NVRTC (the actual compile); compile() consults the disk cache
     * first and stores the produced PTX on a miss.
     */
    Result compileSlow( const DslKernel& kernel, const JitToolchain& tool );

    JitCache* cache_ = nullptr; ///< the shared disk cache, or null
};
} // namespace PHOENIX::DSL
