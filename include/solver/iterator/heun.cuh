#pragma once
#include "solver/solver.hpp"

/**
 * @file heun.cuh
 * @brief Fixed-step Heun steppers (orders 2 and 3).
 */

namespace PHOENIX {

/** @brief Fixed-step 2nd-order Heun stepper. */
class Heun2 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    Heun2( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

/** @brief Fixed-step 3rd-order Heun stepper. */
class Heun3 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    Heun3( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};
} // namespace PHOENIX