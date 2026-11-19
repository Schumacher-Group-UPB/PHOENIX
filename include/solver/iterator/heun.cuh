#pragma once

/**
 * @file heun.cuh
 * @brief Fixed-step Heun steppers (orders 2 and 3).
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Fixed-step 2nd-order Heun stepper.
 */
class Heun2 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    Heun2( SystemParameters& system );
};

/**
 * @brief Fixed-step 3rd-order Heun stepper.
 */
class Heun3 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    Heun3( SystemParameters& system );
};
}
