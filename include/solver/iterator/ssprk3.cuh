#pragma once

/**
 * @file ssprk3.cuh
 * @brief Strong-Stability-Preserving 3rd-order Runge-Kutta stepper.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Fixed-step strong-stability-preserving 3rd-order stepper.
 */
class SSPRK3 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    SSPRK3( SystemParameters& system );
};

}
