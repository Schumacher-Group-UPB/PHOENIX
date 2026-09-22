#pragma once
#include "solver/solver.hpp"

/**
 * @file ralston.cuh
 * @brief Fixed-step Ralston Runge-Kutta steppers (orders 2, 3 and 4).
 */

namespace PHOENIX {

/** @brief Fixed-step Ralston 2nd-order stepper. */
class Ralston : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    Ralston( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

/** @brief Fixed-step Ralston 3rd-order stepper. */
class Ralston3 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    Ralston3( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

/** @brief Fixed-step Ralston 4th-order stepper. */
class Ralston4 : public Solver {
   public:
    /**
     * @brief Construct the stepper.
     * @param system  the run's parameters.
     */
    Ralston4( SystemParameters& system );

    /** @brief Advance the state by one step of the scheme. */
    void step( bool variable_time_step );
};

} // namespace PHOENIX