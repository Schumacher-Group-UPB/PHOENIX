#pragma once

/**
 * @file ssfm.cuh
 * @brief Split-Step Fourier Method stepper.
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Fixed-step Split-Step Fourier Method stepper.
 */
class SSFM : public Solver {
   public:
    /**
     * @brief Installs the non-Runge-Kutta SSFM stepper: no K stages, no halo, fixed step.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    SSFM( SystemParameters& system );

    /**
     * @brief Runs one full SSFM step: linear half-step, nonlinear full step, linear half-step, then
     * the independent pulse/stochastic step and the reservoir swap.
     * The three physics kernels are DSL-generated full-grid kernels that bind `in_<component>` /
     * `out_<component>` over the declared state list; only the 2D FFT stays a library call. A
     * component with FFT scratch reads its spectrum and writes its spatial state, while a reservoir
     * component reads and writes the role pair of the stage: nonlinear advances Current into Buffer,
     * independent consumes that Buffer and writes Current back. The bindings are built per launch
     * because the roles differ per stage.
     * @param[in] variable_time_step [bool] Ignored; SSFM always takes one fixed step.
     */
    void step( bool variable_time_step ) override;

    /**
     * @brief False: SSFM launches its kernels directly, so one step() call is one step.
     * @return [bool] Always `false`.
     * @note Returning true would advance `t` by batch_steps_ * dt while the state advances dt.
     */
    bool batchesFixedSteps() const override { return false; }
};

}
