#pragma once

// Vulkan half of the autotuner (include/backend/autotuner.hpp).
//
// Two overrides, exactly like AutotunerCUDA; the candidate space, the per-step
// proxy and the disk cache all live in the backend-neutral base.
//
// Timing is NOT one of them. It used to be, and it was the ugliest code in the
// autotuner: a Vulkan launch outside a recorded plan blocks on a fence for
// ~100 us, so this class measured an EMPTY submit and subtracted it from every
// reading. Dispatcher::timeBatched records a batch of launches into one plan
// instead, so the round trip is paid once per batch and there is nothing left
// to subtract. See backend/kernel_timing.hpp.

#include "backend/autotuner.hpp"

namespace PHOENIX {

class Solver;

namespace VK {
class Context;
}

class AutotunerVulkan final : public Autotuner {
   public:
    AutotunerVulkan( Solver& solver, VK::Context& context ) : Autotuner( solver ), context_( context ) {}

   protected:
    Type::uint32 maxThreadsPerBlock() const override;

    // Part of the tuning cache key, which is what stops a CUDA result from ever
    // being served to a Vulkan run (the two backends have entirely different
    // optimal block sizes, and applying the wrong one is silent).
    const char* backendTag() const override {
        return "vulkan";
    }

   private:
    VK::Context& context_;
};

} // namespace PHOENIX
