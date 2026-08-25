#pragma once

// Vulkan half of the autotuner (include/backend/autotuner.hpp).
//
// Three overrides, exactly like AutotunerCUDA; the candidate space, the per-step
// proxy and the disk cache all live in the backend-neutral base.

#include <functional>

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
    double timeKernel( const std::function<void()>& launch ) override;

    // Part of the tuning cache key, which is what stops a CUDA result from ever
    // being served to a Vulkan run (the two backends have entirely different
    // optimal block sizes, and applying the wrong one is silent).
    const char* backendTag() const override {
        return "vulkan";
    }

   private:
    // Median wall-clock cost of an EMPTY submit on this queue, in microseconds.
    // Measured once, lazily; see timeKernel for why it has to be subtracted.
    double submitBaselineUs();

    VK::Context& context_;
    double submit_baseline_us_ = -1.0; // < 0 = not measured yet
};

} // namespace PHOENIX
