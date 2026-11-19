#pragma once

/**
 * @file ralston.cuh
 * @brief Fixed-step Ralston Runge-Kutta steppers (orders 2, 3 and 4).
 */

#include "solver/solver.hpp"

namespace PHOENIX {

/**
 * @brief Fixed-step Ralston 2nd-order stepper.
 */
class Ralston : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    Ralston( SystemParameters& system );
};

/**
 * @brief Fixed-step Ralston 3rd-order stepper.
 */
class Ralston3 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    Ralston3( SystemParameters& system );
};

/**
 * @brief Fixed-step Ralston 4th-order stepper.
 */
class Ralston4 : public Solver {
   public:
    /**
     * @brief Constructs the stepper; @p system carries the run's parameters.
     * The tableau has four stages (four calculateK verbs and four final weights), so k_max_ and
     * halo_size_ must both be 4 or currentHaloFor() rejects the generated plan.
     * @param[in,out] system [SystemParameters&] Run parameter set; the Solver base keeps a reference to it.
     */
    Ralston4( SystemParameters& system );
};

}
