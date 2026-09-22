#pragma once
#include "solver/solver.hpp"

/**
 * @file fehlberg.cuh
 * @brief Fehlberg embedded Runge-Kutta steppers.
 */

namespace PHOENIX {

/** @brief Adaptive Fehlberg 2(1) stepper. */
class Fehlberg2 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    Fehlberg2( SystemParameters& system );
};

/** @brief Adaptive Fehlberg 5(4) stepper. */
class Fehlberg5 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    Fehlberg5( SystemParameters& system );
};

} // namespace PHOENIX