#pragma once

/**
 * @file vk_kernel_program.hpp
 * @brief The Vulkan launch path: build a launchable KernelProgram from an
 *        already compiled SPIR-V module and its reflection.
 *
 * Deliberately separate from kernel_runtime_vulkan.hpp: this unit depends only
 * on the KernelProgram interface, Vulkan and the DSL, so the pipeline /
 * descriptor / dispatch code can be built and tested against a real device
 * WITHOUT linking the Solver-bound kernel runtime. That is what
 * PHOENIX_vulkan_kernel_test does, and this path is the one most likely to fail
 * silently, so being able to test it in isolation is worth the extra header.
 *
 * KernelRuntimeVulkan adds the disk cache and the async-compile machinery around
 * makeVulkanProgram; this header is only the launch-path seam.
 */

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backend/kernel_runtime.hpp" // KernelProgram
#include "dsl/jit_toolchain.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX {

namespace VK {
class Context;
}

/**
 * @brief SPIR-V is a stream of 32-bit words, but both compile paths receive it as bytes
 * (slangc writes a file; the disk cache stores a blob). Throws when the size is
 * not a whole number of words — a truncated module would otherwise surface as an
 * opaque driver error at pipeline creation.
 */
std::vector<std::uint32_t> spirvWords( const void* data, std::size_t bytes, const std::string& name );

/**
 * @brief Build a launchable program from an already-compiled SPIR-V module and its
 * reflection JSON.
 */
std::unique_ptr<KernelProgram> makeVulkanProgram( VK::Context& context, const std::vector<std::uint32_t>& spirv,
                                                  const std::string& entry_name, const std::string& reflection_json );

/**
 * @brief Same as makeVulkanProgram, but starting from an emitted kernel: runs slangc
 * (no disk cache) and then makeVulkanProgram. For tests and one-off checks.
 */
std::unique_ptr<KernelProgram> compileVulkanKernel( VK::Context& context, const DSL::DslKernel& meta,
                                                    const DSL::JitToolchain& tool );

} // namespace PHOENIX
