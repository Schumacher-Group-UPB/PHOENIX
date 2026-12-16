#pragma once

/**
 * @file kernel_emitter.hpp
 * @brief The phases of KernelRuntime::emitKernel(): one emitter per family group plus the identity step.
 *
 * Private to source/backend/kernel_emit.cpp and KernelRuntime. KernelRuntime befriends the class so
 * the phases can read the solver, the precision ceiling, the target and the scalar baking without
 * widening the runtime's public surface.
 */

#include <string>

#include "backend/kernel_emitted.hpp"
#include "backend/kernel_key.hpp"
#include "dsl/kernel_format.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {

class KernelRuntime;

/**
 * @brief Emits the DSL kernel for one KernelKey and derives its identity keys.
 *
 * One instance serves one emission. The constructor fills the configuration every family shares
 * (kernel name, ceiling, block size, target); emit() then runs the family phase that matches the
 * key and finishes with the identity step.
 */
class KernelEmitter {
   public:
    /**
     * @brief Prepares the shared emit configuration for one key.
     * @param[in,out] runtime [KernelRuntime&] The runtime whose solver, dispatcher, target and scalar baking the phases use.
     * @param[in] key [const KernelKey&] The codegen identity to emit; must outlive the emitter.
     * @param[in] kstr [const std::string&] The caller's already-built key.cacheKey(); the kernel entry name hashes it.
     */
    KernelEmitter( KernelRuntime& runtime, const KernelKey& key, const std::string& kstr );

    /**
     * @brief Runs the family phase and the identity step.
     * @throws std::runtime_error When the active system lacks the needed kernel block, a fused tile
     * exceeds the shared-memory budget, or an envelope slot is not expressible on the device.
     * @return [EmittedKernel] The emitted kernel with its full identity key and variant-group key.
     */
    EmittedKernel emit();

   private:
    /**
     * @brief Dispatches to the phase that owns the key's family.
     * @return [DSL::DslKernel] The emitted kernel.
     */
    DSL::DslKernel emitFamily();

    /**
     * @brief Physics (RK right-hand side) kernel, generated from the system document's compute block.
     * The stage abscissa `w` is baked (an `lf` literal at fp64), and the body is emitted with
     * `EmitConfig::stage_time`, so its `t` reads and inline envelopes see the stage time `t + w * dt`.
     * @return [DSL::DslKernel] The emitted kernel.
     */
    DSL::DslKernel emitPhysics();

    /**
     * @brief The three split-step Fourier kernels (linear, nonlinear, independent) from the system document.
     * @return [DSL::DslKernel] The emitted kernel.
     */
    DSL::DslKernel emitSsfm();

    /**
     * @brief The Runge-Kutta stage-sum kernels (sum-to-input, add-to-input, error), including the system summation hook.
     * @return [DSL::DslKernel] The emitted kernel.
     */
    DSL::DslKernel emitSummation();

    /**
     * @brief The fused fixed-step kernel: the whole stage sequence inlined into one tiled kernel.
     * Emitted with `EmitConfig::stage_time`, so every stage reads `t + w * dt` with its own `w`.
     * @throws std::runtime_error When the tile exceeds the static shared-memory budget.
     * @return [DSL::DslKernel] The emitted kernel.
     */
    DSL::DslKernel emitFused();

    /**
     * @brief The halo family: cross-subgrid sync and the full-grid scatter and gather.
     * @return [DSL::DslKernel] The emitted kernel.
     */
    DSL::DslKernel emitHalo();

    /**
     * @brief The block-reduction family: sum, extrema and statistics, pass 1 and pass 2.
     * @return [DSL::DslKernel] The emitted kernel.
     */
    DSL::DslKernel emitReduce();

    /**
     * @brief The fixed-source utility kernels: FFT mask and shift, bandwidth probe, gather, spectral extension, level transfer, RNG and noise.
     * @return [DSL::DslKernel] The emitted kernel.
     */
    DSL::DslKernel emitUtility();

    /**
     * @brief The device-side envelope fill for one slot.
     * @throws std::runtime_error When the slot is unknown or not expressible on the device.
     * @return [DSL::DslKernel] The emitted kernel.
     */
    DSL::DslKernel emitEnvelopeFill();

    /**
     * @brief Computes the full and variant-group identity of an emitted kernel.
     * The group key is `kstr` plus the geometry and define-map digest, the active system, the baked
     * block size and the inline envelope digest. The full key adds a hash of the emitted source, which
     * is what makes a baked-value edit a new kernel rather than a stale cache hit. The group keeps the
     * old variant alive as the async-compile fallback: block size, system and guard digest sit in it
     * because a variant baked for another of either is never a valid stand-in.
     * @param[in] meta [DSL::DslKernel] The emitted kernel; moved into the result.
     * @return [EmittedKernel] The kernel with both keys.
     */
    EmittedKernel identify( DSL::DslKernel meta );

    /**
     * @brief Sets the halo-padded subgrid geometry.
     * @param[in] ch [int] The baked current halo; 0 for kernels that run over the whole padded subgrid.
     */
    void setSubgridGeometry( int ch );

    /**
     * @brief Sets the unpadded full-grid geometry used by the spectral and split-step kernels.
     */
    void setFullGridGeometry();

    /**
     * @brief Sets the one-dimensional geometry of the linear skeleton over `key.n` elements.
     */
    void setLinearGeometry();

    /**
     * @brief Hands the device-inline envelope specs and their geometry to the emit configuration.
     * Does nothing when the system has no inline envelope; requires the subgrid geometry to be set.
     */
    void applyEnvelopes();

    /**
     * @brief Builds the envelope geometry from the geometry already in the emit configuration.
     * @return [DSL::EnvGeometry] The domain size and grid size of the base grid, the halo and stage stride of the kernel's level, the
     * level itself and the periodic axes of the base grid, as the envelope helpers bake them.
     */
    DSL::EnvGeometry envelopeGeometry() const;

    /**
     * @brief Bakes the per-axis boundary defines of the halo-sync kernel: the periodic flags and, per axis,
     * the wall rule (`PHOENIX_WALL_*`) with its Dirichlet value, Neumann slope (flux times cell size) and, for an
     * absorber, the kept fraction `PHOENIX_KEEP_*` = 1 - c. Every scalar is spelled exactly in the run's precision
     * (an fp64 literal for an FP64 ceiling, the rounded float otherwise), which the fused kernel's wall fill mirrors.
     */
    void bakeBoundary();

    KernelRuntime& runtime_; ///< The runtime whose private state the phases read.
    SystemParameters& system_; ///< The run's parameters.
    const SystemParameters::KernelParameters& lp_; ///< The geometry and time parameters of the key's refinement level: `system_.p` itself for level 0. Every geometry read of the emit phases goes through it.
    const KernelKey& key_; ///< The codegen identity being emitted.
    const std::string& kstr_; ///< The key's cacheKey(), the prefix of both identity keys.
    DSL::EmitConfig cfg_; ///< The emit configuration the phases fill in.
};

}
