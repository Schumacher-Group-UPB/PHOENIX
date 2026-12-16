#pragma once

/**
 * @file houwen_wray.cuh
 * @brief Fixed-step van der Houwen / Wray 3rd-order Runge-Kutta stepper.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Fixed-step van der Houwen / Wray 3rd-order stepper.
 */
class HouwenWray : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    HouwenWray( SystemParameters& system );
};

}
