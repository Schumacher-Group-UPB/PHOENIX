#pragma once

/**
 * @file slang_frontend.hpp
 * @brief The Slang frontend: one emitted DslKernel -> the backend's
 *        intermediate form, by invoking slangc.
 *
 * This is the half of the JIT pipeline both compute backends share. What comes
 * out of it differs per target and is fed to a different assembler afterwards:
 *   - Cuda   -> CUDA C++ text   -> NVRTC -> PTX -> CUmodule
 *   - SpirV  -> a SPIR-V module -> VkShaderModule + pipeline (the Vulkan runtime)
 *
 * The emitted Slang source is IDENTICAL for both targets: slangc maps
 * `StructuredBuffer<T>` params onto descriptor slots in declaration order, the
 * `Arguments` struct onto its own slot, and the `Ptr<Ptr<T>>` halo param onto an
 * 8-byte buffer-device-address uniform. So there is no per-backend skeleton and
 * no per-backend DSL body.
 */

#include <cstdint>
#include <string>
#include <vector>

#include "dsl/jit_toolchain.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

/** @brief Codegen target passed to slangc. */
enum class SlangTarget { Cuda, SpirV };

/**
 * @brief The target's identity in the disk-cache tag and in error messages
 *        ("cuda" / "spirv").
 */
const char* slangTargetName( SlangTarget target );

/** @brief The result of one slangc invocation. */
struct SlangOutput {
    std::string text; ///< Cuda: the emitted CUDA C++ translation unit. Empty for SpirV.
    std::vector<std::uint8_t> spirv; ///< SpirV: the compiled module. Empty for Cuda.
    /**
     * @brief Populated only when `want_reflection` was set: slangc's -reflection-json,
     * which is how the Vulkan runtime learns each param's descriptor index.
     */
    std::string reflection_json;
};

/**
 * @brief Run slangc on `kernel.source` for @p target.
 *
 * `work_dir` on the toolchain must be this thread's own scratch directory (the
 * input file is named after the kernel entry name, which two baked variants can
 * share).
 * @param kernel           the emitted kernel.
 * @param tool             toolchain paths and target identity.
 * @param target           codegen target.
 * @param want_reflection  when true, also request and return -reflection-json.
 * @return the compiler output.
 * @throws std::runtime_error when slangc fails or produces no output.
 */
SlangOutput runSlang( const DslKernel& kernel, const JitToolchain& tool, SlangTarget target,
                      bool want_reflection = false );

} // namespace PHOENIX::DSL
