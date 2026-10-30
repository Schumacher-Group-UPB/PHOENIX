#pragma once

/**
 * @file solver_access.hpp
 * @brief Host-compiler-safe access to the Solver members the backend-neutral
 *        KernelRuntime needs.
 *
 * The backend-neutral KernelRuntime must not name the Solver type (its header
 * stays CUDA/Vulkan-free), so the accessors below are the complete Solver
 * surface it touches; they are defined out of line in source/solver/solver.cpp,
 * which sees the full Solver definition. Everything else the runtime reads
 * comes from SystemParameters, which is host-safe on its own.
 */

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "system/system_parameters.hpp"

namespace PHOENIX {

class Solver;

/** @return the run's parameters: geometry, physics constants, feature flags and
 *          the --jit configuration. By far the dominant dependency. */
SystemParameters& solverSystem( Solver& solver );

/** @return matrix.halo_map_host.size(); the halo_sync kernel bakes the copy-list
 *          length into its source, so it is part of the kernel's codegen
 *          identity AND its launch domain (one thread per copied element). */
std::size_t solverHaloMapSize( const Solver& solver );

/** @return the temporal-envelope amplitude counts served to the kernels as the
 *          scalars n_pumps / n_pulses / n_potentials. */
std::size_t solverPumpCount( const Solver& solver );
std::size_t solverPulseCount( const Solver& solver );
std::size_t solverPotentialCount( const Solver& solver );

/** @return the declared temporal slot's amplitude count for the general
 *          `n_<slot>` scalar form; 0 when the slot is not a declared temporal
 *          envelope. */
std::size_t solverTemporalSlotCount( const Solver& solver, const std::string& slot );

/** @brief Mark parameters dirty: makes the dispatcher re-record the execution
 *         plan at the next step boundary (set when a newly compiled variant is
 *         installed). */
void solverMarkParametersDirty( Solver& solver );

/** @brief Clear the flag after a successful plan re-record — the mirror of
 *         solverMarkParametersDirty(), needed by every backend's endPlanRecord(). */
void solverMarkParametersClean( Solver& solver );

/** @return the per-slot/per-layer "force cached" flags the adaptive envelope
 *          detector maintains; empty when no layer has been cached. */
const std::map<std::string, std::vector<bool>>& solverForcedCachedLayers( const Solver& solver );

} // namespace PHOENIX
