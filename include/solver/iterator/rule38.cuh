#pragma once
#include "solver/solver.hpp"

/**
 * @file rule38.cuh
 * @brief Fixed-step 3/8-rule 4th-order Runge-Kutta stepper.
 */

namespace PHOENIX {

/** @brief Fixed-step 3/8-rule 4th-order stepper. */
class Rule38 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    Rule38( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

} // namespace PHOENIX