#pragma once

/**
 * @file newton.cuh
 * @brief Fixed-step first-order (Euler/Newton) Runge-Kutta stepper.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Fixed-step first-order (Euler) stepper.
 */
class Newton : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    Newton( SystemParameters& system );
};

}
