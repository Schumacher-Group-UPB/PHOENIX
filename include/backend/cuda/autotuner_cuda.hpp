#pragma once

// CUDA realization of the backend-agnostic Autotuner (include/backend/autotuner.hpp).
//
// The sweep itself — candidate space, the per-step proxy, the disk cache, the
// apply step — is shared. What is genuinely CUDA is only:
//   - the device's max threads per block (bounds the block-size sweep),
//   - the timer: CUDA events around each launch, on the default stream,
//   - the backend's name in the tuning cache key.

#include "backend/autotuner.hpp"

namespace PHOENIX {

class Solver;

class AutotunerCUDA final : public Autotuner {
   public:
    explicit AutotunerCUDA( Solver& solver ) : Autotuner( solver ) {}

   protected:
    Type::uint32 maxThreadsPerBlock() const override;
    double timeKernel( const std::function<void()>& launch ) override;
    const char* backendTag() const override {
        return "cuda";
    }
};

} // namespace PHOENIX
