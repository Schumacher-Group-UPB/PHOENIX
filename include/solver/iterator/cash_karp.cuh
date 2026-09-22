#pragma once
#include "solver/solver.hpp"

/**
 * @file cash_karp.cuh
 * @brief Cash-Karp 5(4) embedded Runge-Kutta stepper.
 */

namespace PHOENIX {

/** @brief Adaptive Cash-Karp 5(4) stepper; the embedded 4th-order solution supplies the error estimate. */
class CashKarp : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    CashKarp( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

} // namespace PHOENIX