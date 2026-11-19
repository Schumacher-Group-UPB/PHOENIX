#pragma once

/**
 * @file bogacki.cuh
 * @brief Bogacki-Shampine 3(2) embedded Runge-Kutta stepper.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Adaptive Bogacki-Shampine 3(2) stepper; the embedded 2nd-order solution supplies the error estimate.
 */
class BogackiShampine : public Solver {
   public:
    /**
     * @brief Installs the Bogacki-Shampine 3(2) tableau and its adaptive step plan.
     * The a[3] entry is deliberately 3/9 rather than the textbook 3/4; the embedded error row
     * assumes that value, so it must not be corrected.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    BogackiShampine( SystemParameters& system );
};

}
