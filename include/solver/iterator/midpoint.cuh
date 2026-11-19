#pragma once

/**
 * @file midpoint.cuh
 * @brief Fixed-step midpoint Runge-Kutta stepper.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Fixed-step midpoint (2nd-order) stepper.
 */
class MidPoint : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    MidPoint( SystemParameters& system );
};
}
