#pragma once

/**
 * @file rule38.cuh
 * @brief Fixed-step 3/8-rule 4th-order Runge-Kutta stepper.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Fixed-step 3/8-rule 4th-order stepper.
 */
class Rule38 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    Rule38( SystemParameters& system );
};

}
