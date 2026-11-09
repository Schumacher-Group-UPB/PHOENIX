#pragma once
#include "solver/solver.hpp"

/**
 * @file ssfm.cuh
 * @brief Split-Step Fourier Method stepper.
 */

namespace PHOENIX {

/** @brief Fixed-step Split-Step Fourier Method stepper. */
class SSFM : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    SSFM( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step ) override;

    /**
     * @brief SSFM launches its kernels directly (no recorded plan), so one
     *        step() call is one step: never fold batched steps into `t`.
     */
    bool batchesFixedSteps() const override { return false; }
};

} // namespace PHOENIX