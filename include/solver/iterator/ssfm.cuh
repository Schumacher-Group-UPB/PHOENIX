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
     * @brief Runs one full SSFM step through the dispatcher's recorded plan: forward FFT, linear
     * half-step, inverse FFT, nonlinear full step, a second linear half-step with its FFT pair, then
     * the independent pulse/stochastic step.
     * The sequence is recorded once and replayed, including the FFTs (a graph node on CUDA, VkFFT
     * commands in the command buffer on Vulkan), and a batch of fixed steps folds into one replay.
     * A zero or zero-flux axis is realised by transforming a reflected copy of the grid, see recordStep().
     * @param[in] variable_time_step [bool] Ignored; SSFM always takes one fixed step.
     */
    void step( bool variable_time_step ) override;

   private:
    /**
     * @brief The step's action sequence, executed by the dispatcher once per recording pass and never on replay.
     * The three physics kernels are DSL-generated full-grid kernels that bind `in_<component>` /
     * `out_<component>` over the declared state list; only the 2D FFT is a library call. A
     * component with FFT scratch reads its spectrum and writes its spatial state, while a reservoir
     * component reads and writes the role pair of the stage: nonlinear advances Current into Buffer,
     * independent consumes that Buffer and writes Current back. The bindings are built once per pass
     * because the roles differ per stage, and re-read `batch_index_` so folded steps pick their own
     * envelope amplitudes.
     *
     * With a periodic box the FFT runs on the field itself. When an axis is a zero wall (DST-I) or a
     * zero-flux wall (DCT, half-sample), each FFT pair is wrapped in a reflection: SpectralExtend copies
     * the component into the first of its two spectral buffers, mirrored oddly or evenly per axis,
     * the FFT of that periodic extension is the sine or cosine transform of the field, the linear
     * kernel runs over the extended grid (its `ssfm_kx` wave numbers are then pi m / ((n + 1) dx) for
     * the odd axis and pi m / (n dx) for the even one) and a Gather copies the interior of the inverse
     * transform back into the compact scratch the nonlinear and independent kernels read.
     */
    void recordStep();
};

}
