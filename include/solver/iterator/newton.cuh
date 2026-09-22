#pragma once
#include "solver/solver.hpp"

/**
 * @file newton.cuh
 * @brief Fixed-step first-order (Euler/Newton) Runge-Kutta stepper.
 */

namespace PHOENIX {

/** @brief Fixed-step first-order (Euler) stepper. */
class Newton : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    Newton( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

} // namespace PHOENIX