#pragma once

// The Slang frontend: one emitted DslKernel -> the backend's intermediate form,
// by invoking slangc.
//
// This is the half of the JIT pipeline both compute backends share. What comes
// out of it differs per target and is fed to a different assembler afterwards:
//   Cuda   -> CUDA C++ text   -> NVRTC -> PTX -> CUmodule  (JitCompiler)
//   SpirV  -> a SPIR-V module -> VkShaderModule + pipeline (the Vulkan runtime)
//
// The emitted Slang source is IDENTICAL for both targets — measured against the
// real kernel families (gp_scalar fp32/fp64, halo_sync, the summation kernels,
// the block reductions): slangc maps `StructuredBuffer<T>` params onto
// descriptor slots in declaration order, the `Arguments` struct onto its own
// slot, and the `Ptr<Ptr<T>>` halo param onto an 8-byte buffer-device-address
// uniform. So there is no per-backend skeleton and no per-backend DSL body.

#include <cstdint>
#include <string>
#include <vector>

#include "dsl/jit_toolchain.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

enum class SlangTarget { Cuda, SpirV };

// "cuda" / "spirv" — the target's identity in the disk-cache tag and in error
// messages.
const char* slangTargetName( SlangTarget target );

struct SlangOutput {
    // Cuda: the emitted CUDA C++ translation unit. Empty for SpirV.
    std::string text;
    // SpirV: the compiled module. Empty for Cuda.
    std::vector<std::uint8_t> spirv;
    // Populated only when `want_reflection` was set: slangc's -reflection-json,
    // which is how the Vulkan runtime learns each param's descriptor index.
    std::string reflection_json;
};

// Runs slangc on `kernel.source` for `target`. `work_dir` on the toolchain must
// be this thread's own scratch directory (the input file is named after the
// kernel entry name, which two baked variants can share).
// Throws std::runtime_error when slangc fails or produces no output.
SlangOutput runSlang( const DslKernel& kernel, const JitToolchain& tool, SlangTarget target,
                      bool want_reflection = false );

} // namespace PHOENIX::DSL
