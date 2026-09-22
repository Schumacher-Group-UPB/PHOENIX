#pragma once
#include "solver/solver.hpp"

/**
 * @file nsrk78.cuh
 * @brief Nullspace Runge-Kutta 13-stage 8(7) embedded stepper.
 */

namespace PHOENIX {

/** @brief Adaptive 13-stage, 8th-order nullspace Runge-Kutta stepper. */
class NSRK78 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    NSRK78( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

} // namespace PHOENIX