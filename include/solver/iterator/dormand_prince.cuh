#pragma once

/**
 * @file dormand_prince.cuh
 * @brief Dormand-Prince embedded Runge-Kutta steppers.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Adaptive Dormand-Prince 5(4) stepper; the embedded 4th-order solution supplies the error estimate.
 */
class DormandPrince45 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    DormandPrince45( SystemParameters& system );
};

/**
 * @brief Adaptive Dormand-Prince 8(5) stepper; the embedded 5th-order solution supplies the error estimate.
 */
class DormandPrince85 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * Each b_hat entry is written as a difference of the two published solution rows so that
     * errorRow() reproduces this scheme's error estimate exactly, without introducing rounding the
     * published coefficients do not have.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    DormandPrince85( SystemParameters& system );
};

}
