#pragma once
#include "solver/solver.hpp"

/**
 * @file runge_kutta.cuh
 * @brief Classic fixed-step Runge-Kutta steppers (orders 3 and 4).
 */

namespace PHOENIX {

/** @brief Fixed-step 3rd-order Runge-Kutta stepper. */
class RungeKutta3 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    RungeKutta3( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

/** @brief Fixed-step 4th-order Runge-Kutta stepper. */
class RungeKutta4 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    RungeKutta4( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

} // namespace PHOENIX