#pragma once

// CUDA realization of the backend-agnostic Autotuner (include/backend/autotuner.hpp).
//
// The sweep itself — candidate space, the per-step proxy, the disk cache, the
// apply step — is shared. What is genuinely CUDA is only:
//   - the device's max threads per block (bounds the block-size sweep),
//   - the backend's name in the tuning cache key.
//
// Timing used to be a third override (a cudaEvent pair around each launch) and
// is not any more: it goes through Dispatcher::timeBatched, which is neutral.
// See backend/kernel_timing.hpp.

#include "backend/autotuner.hpp"

namespace PHOENIX {

class Solver;

class AutotunerCUDA final : public Autotuner {
   public:
    explicit AutotunerCUDA( Solver& solver ) : Autotuner( solver ) {}

   protected:
    Type::uint32 maxThreadsPerBlock() const override;
    const char* backendTag() const override {
        return "cuda";
    }
};

} // namespace PHOENIX
