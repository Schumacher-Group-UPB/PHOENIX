/**
 * @file vk_vma_impl.cpp
 * @brief The single translation unit that instantiates the Vulkan Memory Allocator.
 *
 * `VMA_IMPLEMENTATION` must be defined exactly once per binary, so the definition
 * lives in a TU of its own and never moves next to the context code.
 */

/**
 * @brief Emits the VMA implementation in this translation unit.
 */
#define VMA_IMPLEMENTATION
#include "backend/vulkan/vk_common.hpp"
