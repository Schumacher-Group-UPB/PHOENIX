#pragma once

/**
 * @file slang_frontend.hpp
 * @brief The shared half of the JIT pipeline: one emitted DslKernel to the
 *        backend's intermediate form by invoking slangc.
 *
 * Cuda yields CUDA C++ text for NVRTC, PTX and CUmodule; SpirV yields a SPIR-V
 * module for a VkShaderModule and pipeline.
 */

#include <cstdint>
#include <string>
#include <vector>

#include "dsl/jit_toolchain.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Codegen target passed to slangc.
 */
enum class SlangTarget { Cuda, SpirV };

/**
 * @brief The target's identity in the disk-cache tag and error messages ("cuda" / "spirv").
 * @param[in] target [SlangTarget] Slang target.
 * @return [const char*] "spirv" for SpirV, "cuda" otherwise.
 */
const char* slangTargetName( SlangTarget target );

/**
 * @brief The result of one slangc invocation.
 */
struct SlangOutput {
    std::string text; ///< Cuda: the emitted CUDA C++ translation unit. Empty for SpirV.
    std::vector<std::uint8_t> spirv; ///< SpirV: the compiled module. Empty for Cuda.
    std::string reflection_json; ///< Populated only when `want_reflection` was set: slangc's -reflection-json, which is how the Vulkan runtime learns each param's descriptor index.
};

/**
 * @brief Runs slangc on @p kernel and returns the requested target's output.
 * The emitted Slang source is identical for both targets: slangc maps
 * `StructuredBuffer<T>` params onto descriptor slots in declaration order, the
 * `Arguments` struct onto its own slot, and the `Ptr<Ptr<T>>` halo param onto an
 * 8-byte buffer-device-address uniform. Hence no per-backend skeleton or body.
 *
 * The emitted source is self-contained — the prelude is baked into `kernel.source` — so
 * no `-I` is passed and no prelude directory ships. `-line-directive-mode none` keeps
 * the CUDA output free of `#line` references to the scratch file. The scratch file is
 * named after the entry point, so each compile thread must own its `work_dir`.
 * @param[in] kernel [const DslKernel&] Emitted kernel; its source is written to `<work_dir>/<entry_name>.slang`.
 * @param[in] tool [const JitToolchain&] Toolchain providing slangc, the scratch directory and the quiet flag.
 * @param[in] target [SlangTarget] Which module to produce.
 * @param[in] want_reflection [bool] When true, also request and return -reflection-json.
 * @throws std::runtime_error When slangc is not configured, the scratch file cannot be written, or slangc fails or produces no output.
 * @return [SlangOutput] The compiler output.
 * @note The toolchain's `work_dir` must be this thread's own scratch directory:
 * the input file is named after the kernel entry name, which two baked variants
 * can share.
 */
SlangOutput runSlang( const DslKernel& kernel, const JitToolchain& tool, SlangTarget target,
                      bool want_reflection = false );

}
