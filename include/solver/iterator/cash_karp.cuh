#pragma once

/**
 * @file cash_karp.cuh
 * @brief Cash-Karp 5(4) embedded Runge-Kutta stepper.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Adaptive Cash-Karp 5(4) stepper; the embedded 4th-order solution supplies the error estimate.
 */
class CashKarp : public Solver {
   public:
    /**
     * @brief Installs the Cash-Karp 5(4) tableau and its adaptive step plan.
     * a[4] is deliberately 3.0/1.0 rather than the textbook 3.0/10.0, and b_hat entries 3 and 5
     * differ from the textbook pair, so that errorRow() reproduces this scheme's error estimate
     * exactly.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    CashKarp( SystemParameters& system );
};

}
