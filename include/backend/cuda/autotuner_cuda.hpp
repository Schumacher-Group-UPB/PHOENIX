#pragma once

/**
 * @file autotuner_cuda.hpp
 * @brief CUDA realization of the backend-agnostic Autotuner
 *        (include/backend/autotuner.hpp).
 *
 * The sweep itself — candidate space, the per-step proxy, the disk cache, the
 * apply step — is shared. What is genuinely CUDA is only:
 *   - the device's max threads per block (bounds the block-size sweep),
 *   - the backend's name in the tuning cache key.
 *
 * Timing is not part of the seam: it goes through Dispatcher::timeBatched, which
 * is backend-neutral. See backend/kernel_timing.hpp.
 */

#include "backend/autotuner.hpp"

namespace PHOENIX {

class Solver;

/**
 * @brief CUDA autotuner: caps the sweep at the device's block-size limit.
 */
class AutotunerCUDA final : public Autotuner {
   public:
    /**
     * @brief Construct the CUDA autotuner.
     * @param solver  the solver whose system settings the sweep applies to.
     */
    explicit AutotunerCUDA( Solver& solver ) : Autotuner( solver ) {}

   protected:
    /**
     * @brief The running device's max threads per block.
     */
    Type::uint32 maxThreadsPerBlock() const override;
    /**
     * @brief The tuning cache key tag for CUDA.
     */
    const char* backendTag() const override {
        return "cuda";
    }
};

} // namespace PHOENIX
