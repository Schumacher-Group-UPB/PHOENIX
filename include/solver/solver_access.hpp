#pragma once

// Host-compiler-safe access to the handful of Solver members the backend-neutral
// KernelRuntime needs.
//
// solver/solver.hpp is now host-safe itself, but the backend-neutral KernelRuntime
// must still not name the Solver type (its header stays CUDA/Vulkan-free), so the
// accessors below are the complete Solver surface it touches; they are defined
// out of line in source/solver/solver.cpp, which sees the full Solver definition.
// Everything else the runtime reads comes from SystemParameters, which is
// host-safe on its own.

#include <cstddef>
#include <string>

#include "system/system_parameters.hpp"

namespace PHOENIX {

class Solver;

// The run's parameters: geometry, physics constants, feature flags and the
// --jit / --debug configuration. By far the dominant dependency.
SystemParameters& solverSystem( Solver& solver );

// matrix.halo_map.size(): the halo_sync kernel bakes the map length into its
// source, so it is part of the kernel's codegen identity.
std::size_t solverHaloMapSize( const Solver& solver );

// Temporal-envelope amplitude counts, served to the kernels as the scalars
// n_pumps / n_pulses / n_potentials.
std::size_t solverPumpCount( const Solver& solver );
std::size_t solverPulseCount( const Solver& solver );
std::size_t solverPotentialCount( const Solver& solver );
// The declared temporal slot's amplitude count, for the general `n_<slot>`
// scalar form. 0 when the slot is not a declared temporal envelope.
std::size_t solverTemporalSlotCount( const Solver& solver, const std::string& slot );

// parameters_are_dirty: makes the dispatcher re-record the execution plan at
// the next step boundary (set when a newly compiled variant is installed).
void solverMarkParametersDirty( Solver& solver );
// Clears the flag after a successful plan re-record — the mirror of the above,
// needed by every backend's endPlanRecord().
void solverMarkParametersClean( Solver& solver );

} // namespace PHOENIX
