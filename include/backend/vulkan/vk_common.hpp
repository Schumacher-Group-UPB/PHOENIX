#pragma once

/**
 * @file vk_common.hpp
 * @brief The one place that fixes the Vulkan include ORDER for the whole
 *        backend.
 *
 * volk.h must come first: it declares the entry points as function pointers and
 * is what VK_NO_PROTOTYPES leaves vulkan.hpp expecting. vk_mem_alloc.hpp (VMA-Hpp)
 * must come last, because it builds its C++ wrappers on top of both. Getting
 * this wrong produces link errors about missing vk* symbols rather than a
 * compile error, so the order is centralised instead of repeated per file.
 *
 * The configuration macros this relies on (VK_NO_PROTOTYPES,
 * VULKAN_HPP_DISPATCH_LOADER_DYNAMIC, VMA_*) are set on the CMake target
 * PHOENIX::vulkan_deps, never here — a header cannot guarantee it is seen
 * before the first Vulkan include.
 */

#include <volk.h>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <vk_mem_alloc.hpp>
