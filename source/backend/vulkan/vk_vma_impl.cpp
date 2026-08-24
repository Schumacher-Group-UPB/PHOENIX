// The single translation unit that instantiates the Vulkan Memory Allocator.
//
// VMA is a header-only library whose implementation must be emitted exactly
// once per binary. It lives alone in its own TU rather than at the top of
// vk_context.cpp for two reasons: the ~20k lines of VMA would otherwise be
// recompiled on every edit to the context, and MSVC's warning level for our own
// code differs from what VMA expects.

#define VMA_IMPLEMENTATION
#include "backend/vulkan/vk_common.hpp"
