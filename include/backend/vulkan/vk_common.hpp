#pragma once

/**
 * @file vk_common.hpp
 * @brief The one place that fixes the Vulkan include order for the whole backend.
 *
 * volk.h must come first, since VK_NO_PROTOTYPES leaves vulkan.hpp expecting its declarations, and
 * vk_mem_alloc.hpp last because VMA-Hpp wraps both. Getting the order wrong is a link error rather
 * than a compile error, so it is centralised here.
 */

#include <volk.h>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <vk_mem_alloc.hpp>
