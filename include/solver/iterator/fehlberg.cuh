#pragma once

/**
 * @file fehlberg.cuh
 * @brief Fehlberg embedded Runge-Kutta steppers.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Adaptive Fehlberg 2(1) stepper; the embedded 1st-order solution supplies the error estimate.
 */
class Fehlberg2 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    Fehlberg2( SystemParameters& system );
};

/**
 * @brief Adaptive Fehlberg 5(4) stepper; the embedded 4th-order solution supplies the error estimate.
 */
class Fehlberg5 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * a[4] carries +7296/2197 rather than the textbook -7296/2197; the embedded error row assumes
     * that sign, so it must not be corrected.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    Fehlberg5( SystemParameters& system );
};

}
