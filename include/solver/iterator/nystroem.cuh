#pragma once

/**
 * @file nystroem.cuh
 * @brief Fixed-step Nystroem 5th-order Runge-Kutta stepper.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Fixed-step Nystroem 5th-order stepper.
 */
class Nystroem : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    Nystroem( SystemParameters& system );
};

}
