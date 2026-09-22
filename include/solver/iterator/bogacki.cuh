#pragma once
#include "solver/solver.hpp"

/**
 * @file bogacki.cuh
 * @brief Bogacki-Shampine 3(2) embedded Runge-Kutta stepper.
 */

namespace PHOENIX {

/** @brief Adaptive Bogacki-Shampine 3(2) stepper; the embedded 2nd-order solution supplies the error estimate. */
class BogackiShampine : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    BogackiShampine( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

} // namespace PHOENIX