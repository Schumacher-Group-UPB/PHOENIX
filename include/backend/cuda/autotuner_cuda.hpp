#pragma once

/**
 * @file autotuner_cuda.hpp
 * @brief CUDA realisation of the shared Autotuner.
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
     * @brief Constructs the autotuner for @p solver, which must outlive it.
     * @param[in,out] solver [Solver&] Solver whose settings are tuned; must outlive the autotuner.
     */
    explicit AutotunerCUDA( Solver& solver ) : Autotuner( solver ) {}

   protected:
    /**
     * @brief Queries the running device's max threads per block.
     * Falls back to 1024, the smallest maximum any supported architecture offers, so a failed query can
     * never admit an unlaunchable block size.
     * @return [Type::uint32] Device limit on threads per block.
     */
    Type::uint32 maxThreadsPerBlock() const override;
    /**
     * @brief The tuning cache key tag for CUDA.
     * @return [const char*] The string "cuda".
     */
    const char* backendTag() const override {
        return "cuda";
    }
};

}
