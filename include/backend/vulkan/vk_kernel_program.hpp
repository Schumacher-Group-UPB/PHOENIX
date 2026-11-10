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
 * @param[in] data [const void*] TODO
 * @param[in] bytes [std::size_t] TODO
 * @param[in] name [const std::string&] TODO
 * @throws std::runtime_error TODO
 * @return [std::vector<std::uint32_t>] TODO
 */
std::vector<std::uint32_t> spirvWords( const void* data, std::size_t bytes, const std::string& name );

/**
 * @brief Builds a launchable program from a compiled SPIR-V module and its reflection JSON.
 * @param[in,out] context [VK::Context&] TODO
 * @param[in] spirv [const std::vector<std::uint32_t>&] TODO
 * @param[in] entry_name [const std::string&] TODO
 * @param[in] reflection_json [const std::string&] TODO
 * @return [std::unique_ptr<KernelProgram>] TODO
 */
std::unique_ptr<KernelProgram> makeVulkanProgram( VK::Context& context, const std::vector<std::uint32_t>& spirv,
                                                  const std::string& entry_name, const std::string& reflection_json );

/**
 * @brief Runs slangc on @p meta (no disk cache) and builds the program; for tests and one-off checks.
 * @param[in,out] context [VK::Context&] TODO
 * @param[in] meta [const DSL::DslKernel&] TODO
 * @param[in] tool [const DSL::JitToolchain&] TODO
 * @return [std::unique_ptr<KernelProgram>] TODO
 * @note For tests and one-off checks only.
 */
std::unique_ptr<KernelProgram> compileVulkanKernel( VK::Context& context, const DSL::DslKernel& meta,
                                                    const DSL::JitToolchain& tool );

}
