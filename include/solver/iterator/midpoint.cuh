#pragma once
#include "solver/solver.hpp"

/**
 * @file midpoint.cuh
 * @brief Fixed-step midpoint Runge-Kutta stepper.
 */

namespace PHOENIX {

/** @brief Fixed-step midpoint (2nd-order) stepper. */
class MidPoint : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    MidPoint( SystemParameters& system );
};
} // namespace PHOENIX