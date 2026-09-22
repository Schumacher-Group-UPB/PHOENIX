#pragma once

/**
 * @file state_bindings.hpp
 * @brief Shared helpers for resolving a declared state component to its
 *        `in_<name>` / `out_<name>` accessor binding. Host-only,
 *        backend-neutral.
 *
 * The emitter binds `in(m)` as `in_<m>` and `out(m)` as `out_<m>`; the
 * dispatcher step verbs and the SSFM iterator use these helpers to build the
 * matching `KernelRuntime::MatrixBindings`. The component name carries the
 * plus/minus and wavefunction/reservoir identity.
 */

#include <string>

namespace PHOENIX::StateBindings {

/**
 * @brief Whether the component name identifies the minus (TE) branch.
 */
inline bool isMinus( const std::string& name ) {
    return name.find( "minus" ) != std::string::npos;
}

/**
 * @brief `n`, `n_plus`, `n_minus` are the reservoir family; everything else a state
 * component is a wavefunction.
 */
inline bool isReservoir( const std::string& name ) {
    return name == "n" || name.rfind( "n_", 0 ) == 0;
}

/**
 * @brief The `in(<matrix>)` accessor binding name for a component.
 */
inline std::string in( const std::string& matrix ) { return "in_" + matrix; }
/**
 * @brief The `out(<matrix>)` accessor binding name for a component.
 */
inline std::string out( const std::string& matrix ) { return "out_" + matrix; }

} // namespace PHOENIX::StateBindings
