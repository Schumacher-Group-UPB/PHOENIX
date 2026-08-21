#pragma once

// B234 subplan 15: the runtime JIT compile pipeline, promoted from the
// subplan-12/13 parser-test scaffolding (runSlangc + compileCu) into a
// reusable, single-responsibility component. One DslKernel (complete Slang
// source, geometry + feature flags baked) -> slangc (Slang -> CUDA C++) ->
// NVRTC (CUDA C++ -> PTX) -> CudaModule, ready for cuLaunchKernel through a
// KernelArgList.
//
// Toolchain paths are injected via JitToolchain so the library stays decoupled
// from the build's compile definitions; the solver and the tests fill them
// from PHOENIX_SLANGC / PHOENIX_PRELUDE_DIR / CUDA device properties.

#include <string>
#include <vector>

#include "dsl/jit_cache.hpp"
#include "dsl/kernel_format.hpp"
#include "dsl/nvrtc/nvrtc.hpp"

namespace PHOENIX::DSL {

struct JitToolchain {
    std::string slangc;        // path to slangc (PHOENIX_SLANGC)
    std::string prelude_dir;   // -I include path to the complex prelude
    std::string work_dir;      // scratch directory for slangc outputs
    std::string arch_flag;     // e.g. "-arch=sm_86" (matches the runtime device)
    std::string cuda_include;  // CUDA toolkit include dir (needed for the half path)
    // Disk-cache identity (subplan 17): the running device + driver, filled by
    // the JitRuntime constructor. Empty in test toolchains (no caching there).
    std::string device_name;
    std::string driver_version;
    bool quiet = true;         // suppress the slangc command echo
};

// Moves the Slang -> CUDA C++ -> PTX pipeline into one unit. `compile`
// (slangc + NVRTC) is the runtime kernel path; `compileCu` (NVRTC only) serves
// build-time-emitted CUDA sources (e.g. the spike/parser-test references).
class JitCompiler {
   public:
    struct Result {
        Result( NVRTC::CudaModule m, std::string p, std::string l )
            : module( std::move( m ) ), ptx( std::move( p ) ), log( std::move( l ) ) {}
        NVRTC::CudaModule module; // move-only (owns the loaded CUmodule)
        std::string ptx;
        std::string log;
        // slangc's CUDA C++ translation of the Slang source. Populated by
        // compile(); empty for the compileCu() path, whose caller already has it.
        // Kept so `--debug kernels cuda` can show what NVRTC actually sees.
        std::string cuda;
        // True when compile() returned a disk-cache hit (no slangc/NVRTC ran;
        // `cuda` is empty then). False for a fresh compile and for compileCu().
        bool from_cache = false;
    };

    // The disk cache is opt-in (default: no caching) so the parser/spike tests
    // keep their exact pipeline; the solver hands its JitCache via setCache.
    JitCompiler() = default;
    void setCache( JitCache* cache ) { cache_ = cache; }

    // Slang -> CUDA C++ -> NVRTC -> module for an emitted kernel. `needs_half`
    // is derived from the kernel's used_vectors (Float16 in the Arguments ABI).
    Result compile( const DslKernel& kernel, const JitToolchain& tool );

    // NVRTC-only entry for CUDA sources already emitted by slangc (or produced
    // at build time by phoenix_emit_slang_cuda).
    Result compileCu( const std::string& cuda_source, const std::string& name,
                      bool needs_half, const JitToolchain& tool );

   private:
    // slangc + NVRTC (the actual compile); compile() consults the disk cache
    // first and stores the produced PTX on a miss.
    Result compileSlow( const DslKernel& kernel, const JitToolchain& tool );

    JitCache* cache_ = nullptr;
};
} // namespace PHOENIX::DSL
