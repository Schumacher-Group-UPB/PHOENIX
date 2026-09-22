#pragma once
#include "solver/solver.hpp"

/**
 * @file dormand_prince.cuh
 * @brief Dormand-Prince embedded Runge-Kutta steppers.
 */

namespace PHOENIX {

/** @brief Adaptive Dormand-Prince 5(4) stepper. */
class DormandPrince45 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    DormandPrince45( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

/** @brief Adaptive Dormand-Prince 8(5) stepper. */
class DormandPrince85 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    DormandPrince85( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

} // namespace PHOENIX