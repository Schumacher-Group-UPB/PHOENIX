#pragma once

/**
 * @file runge_kutta.cuh
 * @brief Classic fixed-step Runge-Kutta steppers (orders 3 and 4).
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Fixed-step 3rd-order Runge-Kutta stepper.
 */
class RungeKutta3 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    RungeKutta3( SystemParameters& system );
};

/**
 * @brief Fixed-step 4th-order Runge-Kutta stepper.
 */
class RungeKutta4 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    RungeKutta4( SystemParameters& system );
};

}
