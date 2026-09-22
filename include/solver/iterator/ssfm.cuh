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
    void step( bool variable_time_step );
};

} // namespace PHOENIX