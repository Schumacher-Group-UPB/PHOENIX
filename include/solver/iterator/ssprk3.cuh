#pragma once
#include "solver/solver.hpp"

/**
 * @file ssprk3.cuh
 * @brief Strong-Stability-Preserving 3rd-order Runge-Kutta stepper.
 */

namespace PHOENIX {

/** @brief Fixed-step strong-stability-preserving 3rd-order stepper. */
class SSPRK3 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    SSPRK3( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

} // namespace PHOENIX