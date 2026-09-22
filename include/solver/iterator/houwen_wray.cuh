#pragma once
#include "solver/solver.hpp"

/**
 * @file houwen_wray.cuh
 * @brief Fixed-step van der Houwen / Wray 3rd-order Runge-Kutta stepper.
 */

namespace PHOENIX {

/** @brief Fixed-step van der Houwen / Wray 3rd-order stepper. */
class HouwenWray : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    HouwenWray( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

} // namespace PHOENIX