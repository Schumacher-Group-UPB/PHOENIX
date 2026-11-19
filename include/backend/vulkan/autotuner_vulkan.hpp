#pragma once

/**
 * @file autotuner_vulkan.hpp
 * @brief Vulkan realisation of the shared Autotuner.
 *
 * A Vulkan launch outside a recorded plan blocks on a fence for ~100 us, so timing records a batch
 * of launches into one plan and nothing needs subtracting.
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
     * @brief Constructs the autotuner from @p solver and the device limit in @p context.
     * @param[in,out] solver [Solver&] Solver whose settings are tuned; must outlive the autotuner.
     * @param[in,out] context [VK::Context&] Context whose cached device limits bound the sweep; must outlive the autotuner.
     */
    AutotunerVulkan( Solver& solver, VK::Context& context ) : Autotuner( solver ), context_( context ) {}

   protected:
    /**
     * @brief Caps candidate block sizes at the device's invocations-per-workgroup limit.
     * Reads the limit cached at device enumeration instead of re-querying, so the cap
     * cannot name a different device than the run uses. A zero probe result falls back
     * to 1024, the floor every Vulkan 1.1 implementation guarantees.
     * @return [Type::uint32] Device limit on invocations per workgroup.
     */
    Type::uint32 maxThreadsPerBlock() const override;

    /**
     * @brief The tuning cache key tag for Vulkan.
     * @return [const char*] The string "spirv".
     * @note The tag keeps a CUDA result from being served to a Vulkan run, which would silently
     * apply the wrong block size.
     */
    const char* backendTag() const override {
        return "vulkan";
    }

   private:
    VK::Context& context_; ///< the Vulkan context the device limit is read from
};

}
