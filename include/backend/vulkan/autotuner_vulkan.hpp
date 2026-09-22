#pragma once

/**
 * @file autotuner_vulkan.hpp
 * @brief Vulkan half of the autotuner (include/backend/autotuner.hpp).
 *
 * Two overrides, exactly like AutotunerCUDA; the candidate space, the per-step
 * proxy and the disk cache all live in the backend-neutral base.
 *
 * Timing is not part of the seam. A Vulkan launch outside a recorded plan blocks
 * on a fence for ~100 us, so Dispatcher::timeBatched records a batch of launches
 * into one plan instead: the round trip is paid once per batch and there is
 * nothing to subtract. See backend/kernel_timing.hpp.
 */

#include "backend/autotuner.hpp"

namespace PHOENIX {

class Solver;

namespace VK {
class Context;
}

/**
 * @brief Vulkan autotuner: caps the sweep at the device's workgroup limit.
 */
class AutotunerVulkan final : public Autotuner {
   public:
    /**
     * @brief Construct the Vulkan autotuner.
     * @param solver   the solver whose system settings the sweep applies to.
     * @param context  the Vulkan context the device limit is read from.
     */
    AutotunerVulkan( Solver& solver, VK::Context& context ) : Autotuner( solver ), context_( context ) {}

   protected:
    /**
     * @brief The running device's max invocations per workgroup.
     */
    Type::uint32 maxThreadsPerBlock() const override;

    /**
     * @brief Part of the tuning cache key, which is what stops a CUDA result from ever
     * being served to a Vulkan run (the two backends have entirely different
     * optimal block sizes, and applying the wrong one is silent).
     */
    const char* backendTag() const override {
        return "vulkan";
    }

   private:
    VK::Context& context_; ///< the Vulkan context the device limit is read from
};

} // namespace PHOENIX
