#pragma once

/**
 * @file nsrk78.cuh
 * @brief Nullspace Runge-Kutta 13-stage 8(7) embedded stepper.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Adaptive 13-stage, 8th-order nullspace Runge-Kutta stepper.
 */
class NSRK78 : public Solver {
   public:
    /**
     * @brief Installs the nullspace 13-stage tableau and its adaptive step plan.
     * b_hat is chosen so that errorRow() reproduces this scheme's error estimate exactly; the
     * adaptive path uses EmbeddedShape::NoExtraStage, so all 13 stages belong to the solution row.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    NSRK78( SystemParameters& system );
};

}
