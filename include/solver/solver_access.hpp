#pragma once

/**
 * @file solver_access.hpp
 * @brief Host-compiler-safe access to the Solver members KernelRuntime needs.
 *
 * The backend-neutral KernelRuntime must not name the Solver type, so these accessors are its
 * complete Solver surface; they are defined out of line in source/solver/solver.cpp.
 */

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "system/system_parameters.hpp"

namespace PHOENIX {

class Solver;

/**
 * @brief Forwards to the run's parameter store.
 * @param[in,out] solver [Solver&] Solver whose state is accessed.
 * @return [SystemParameters&] the run's parameters: geometry, physics constants, feature flags and the --jit config.
 */
SystemParameters& solverSystem( Solver& solver );

/**
 * @brief Forwards the geometry and time parameters of one refinement level.
 * @param[in] solver [const Solver&] Solver whose state is read.
 * @param[in] level [int] Refinement level; 0 is the base grid.
 * @throws std::out_of_range When the level does not exist.
 * @return [const SystemParameters::KernelParameters&] The level's parameters; level 0 is the solver's `system.p` itself.
 */
const SystemParameters::KernelParameters& solverLevelParameters( const Solver& solver, int level );

/**
 * @brief Forwards the host halo map size.
 * @param[in] solver [const Solver&] Solver whose state is read.
 * @param[in] level [int] Refinement level whose matrix container is read; 0 is the base grid.
 * @return [std::size_t] the level's matrix.halo_map_host.size(), which the halo_sync kernel bakes into its source and launch domain.
 */
std::size_t solverHaloMapSize( const Solver& solver, int level = 0 );

/**
 * @brief Forwards the pump slot's amplitude count.
 * @param[in] solver [const Solver&] Solver whose state is read.
 * @return [std::size_t] the temporal-envelope amplitude counts served to the kernels as n_pumps / n_pulses / n_potentials.
 */
std::size_t solverPumpCount( const Solver& solver );
/**
 * @brief Forwards the pulse slot's amplitude count.
 * @param[in] solver [const Solver&] Solver whose state is read.
 * @return [std::size_t] the pulse amplitude count served to the kernels as n_pulses.
 */
std::size_t solverPulseCount( const Solver& solver );
/**
 * @brief Forwards the potential slot's amplitude count.
 * @param[in] solver [const Solver&] Solver whose state is read.
 * @return [std::size_t] the potential amplitude count served to the kernels as n_potentials.
 */
std::size_t solverPotentialCount( const Solver& solver );

/**
 * @brief The declared temporal slot's amplitude count for the general `n_<slot>` scalar form.
 * @param[in] solver [const Solver&] Solver whose state is read.
 * @param[in] slot [const std::string&] Declared temporal envelope slot name.
 * @return [std::size_t] 0 when the slot is not a declared temporal envelope.
 */
std::size_t solverTemporalSlotCount( const Solver& solver, const std::string& slot );

/**
 * @brief Mark parameters dirty so the dispatcher re-records the plan at the next step boundary.
 * @param[in,out] solver [Solver&] Solver whose state is accessed.
 */
void solverMarkParametersDirty( Solver& solver );

/**
 * @brief Clear the flag after a successful plan re-record.
 * @param[in,out] solver [Solver&] Solver whose state is accessed.
 */
void solverMarkParametersClean( Solver& solver );

/**
 * @brief Forwards the per-slot, per-layer force-cached flags.
 * @param[in] solver [const Solver&] Solver whose state is read.
 * @return [const std::map<std::string, std::vector<bool>>&] the per-slot/per-layer "force cached" flags; empty when no layer has been cached.
 */
const std::map<std::string, std::vector<bool>>& solverForcedCachedLayers( const Solver& solver );

}
