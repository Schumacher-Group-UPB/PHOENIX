#pragma once

// C1 subplan 06 — shared helpers for resolving a declared state component to its
// `in_<name>` / `out_<name>` accessor binding. Host-only, backend-neutral.
//
// The emitter binds `in(m)` as `in_<m>` and `out(m)` as `out_<m>`; the
// dispatcher step verbs and the SSFM iterator use these helpers to build the
// matching `KernelRuntime::MatrixBindings`. During the migration the concrete
// storage is still GP-shaped, so the component name carries the plus/minus and
// wavefunction/reservoir identity.

#include <string>

namespace PHOENIX::StateBindings {

inline bool isMinus( const std::string& name ) {
    return name.find( "minus" ) != std::string::npos;
}

// `n`, `n_plus`, `n_minus` are the reservoir family; everything else a state
// component is a wavefunction.
inline bool isReservoir( const std::string& name ) {
    return name == "n" || name.rfind( "n_", 0 ) == 0;
}

inline std::string in( const std::string& matrix ) { return "in_" + matrix; }
inline std::string out( const std::string& matrix ) { return "out_" + matrix; }

} // namespace PHOENIX::StateBindings
