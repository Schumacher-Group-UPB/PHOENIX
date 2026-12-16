#pragma once

/**
 * @file vk_kernel_program.hpp
 * @brief The Vulkan launch path: builds a launchable KernelProgram from compiled SPIR-V and its
 *        reflection.
 *
 * Separate from kernel_runtime_vulkan.hpp so the pipeline and dispatch code can be built and
 * tested against a real device without linking the Solver-bound runtime.
 */

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backend/kernel_runtime.hpp"
#include "dsl/jit_toolchain.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX {

namespace VK {
class Context;
}

/**
 * @brief Reinterprets a SPIR-V byte blob as 32-bit words.
 * @param[in] data [const void*] SPIR-V bytes.
 * @param[in] bytes [std::size_t] Byte count; must be a non-zero multiple of 4.
 * @param[in] name [const std::string&] Kernel name used in the error message.
 * @throws std::runtime_error when @p bytes is zero or not a multiple of 4.
 * @return [std::vector<std::uint32_t>] The words.
 */
std::vector<std::uint32_t> spirvWords( const void* data, std::size_t bytes, const std::string& name );

/**
 * @brief Builds a launchable program from a compiled SPIR-V module and its reflection JSON.
 * @param[in,out] context [VK::Context&] Context the pipeline is created in; must outlive the program.
 * @param[in] spirv [const std::vector<std::uint32_t>&] SPIR-V module words.
 * @param[in] entry_name [const std::string&] DSL kernel name, used for diagnostics.
 * @param[in] reflection_json [const std::string&] slangc reflection JSON describing the bindings.
 * @return [std::unique_ptr<KernelProgram>] The launchable program.
 */
std::unique_ptr<KernelProgram> makeVulkanProgram( VK::Context& context, const std::vector<std::uint32_t>& spirv,
                                                  const std::string& entry_name, const std::string& reflection_json );

/**
 * @brief Runs slangc on @p meta (no disk cache) and builds the program; for tests and one-off checks.
 * @param[in,out] context [VK::Context&] Context the pipeline is created in.
 * @param[in] meta [const DSL::DslKernel&] Emitted kernel to compile.
 * @param[in] tool [const DSL::JitToolchain&] Toolchain whose slangc is run.
 * @return [std::unique_ptr<KernelProgram>] The launchable program.
 * @note For tests and one-off checks only.
 */
std::unique_ptr<KernelProgram> compileVulkanKernel( VK::Context& context, const DSL::DslKernel& meta,
                                                    const DSL::JitToolchain& tool );

}
