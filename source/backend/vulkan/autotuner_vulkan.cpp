/**
 * @file autotuner_vulkan.cpp
 * @brief Vulkan realisation of the shared Autotuner.
 */

#include "backend/vulkan/autotuner_vulkan.hpp"

#include "backend/vulkan/vk_context.hpp"
#include "solver/solver_access.hpp"

namespace PHOENIX {

Type::uint32 AutotunerVulkan::maxThreadsPerBlock() const {
    const unsigned int limit = context_.capabilities().max_workgroup_invocations;
    return limit > 0 ? Type::uint32( limit ) : Type::uint32( 1024 );
}

}
