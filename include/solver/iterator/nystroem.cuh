#pragma once
#include "solver/solver.hpp"

/**
 * @file nystroem.cuh
 * @brief Fixed-step Nystroem 5th-order Runge-Kutta stepper.
 */

namespace PHOENIX {

/** @brief Fixed-step Nystroem 5th-order stepper. */
class Nystroem : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    Nystroem( SystemParameters& system );
};

} // namespace PHOENIX