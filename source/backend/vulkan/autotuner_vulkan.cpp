// Vulkan half of the autotuner (include/backend/vulkan/autotuner_vulkan.hpp).
// Two overrides; everything else is in source/backend/autotuner.cpp.

#include "backend/vulkan/autotuner_vulkan.hpp"

#include "backend/vulkan/vk_context.hpp"
#include "solver/solver_access.hpp"

namespace PHOENIX {

Type::uint32 AutotunerVulkan::maxThreadsPerBlock() const {
    // Already probed when the device was enumerated
    // (VkPhysicalDeviceLimits::maxComputeWorkGroupInvocations); re-querying here
    // would risk naming a different device than the run actually uses.
    const unsigned int limit = context_.capabilities().max_workgroup_invocations;
    // 1024 is the floor every Vulkan 1.1+ implementation guarantees, so it is the
    // safe answer if the probe came back empty rather than a guess that could
    // admit an unlaunchable candidate.
    return limit > 0 ? Type::uint32( limit ) : Type::uint32( 1024 );
}

} // namespace PHOENIX
