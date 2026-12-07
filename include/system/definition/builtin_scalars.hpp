#pragma once

/**
 * @file builtin_scalars.hpp
 * @brief The system-agnostic built-in scalars: the single table every scalar consumer
 *        derives from.
 *
 * A built-in is a value the solver owns independently of the active system: grid geometry,
 * time and the SI constants. Every physics value is declared by the system file instead,
 * as a base parameter or a `FORMULA(...)` derived from built-ins and earlier parameters.
 */

#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"
#include "system/param_value.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX::System {

/**
 * @brief The universal SI constants behind the `h_bar`, `m_e` and `e_e` built-ins.
 * @note Fixed literals, not user-settable; derived values stay bit-identical to the ones
 * the solver has always produced.
 */
namespace SI {
inline constexpr double h_bar = 1.0545718e-34;  ///< Reduced Planck constant [J s].
inline constexpr double m_e   = 9.10938356e-31; ///< Electron mass [kg].
inline constexpr double e_e   = 1.60217662e-19; ///< Elementary charge [C].
}

/**
 * @brief One built-in scalar.
 */
struct BuiltinScalar {
    const char* name;                   ///< Name as referenced by kernel bodies / formulas.
    std::vector<DSL::VectorType> types; ///< Declared precision union, highest-first.

    bool kernel; ///< True when the scalar catalog declares it for kernel bodies. @note False for the formula and guard-only names, whose identifiers kernel bodies may reuse for their own locals.

    ParamValue ( *get )( const SystemParameters::KernelParameters&, const SystemParameters& ); ///< Reads the current value: the grid and time values from the given level's parameters, everything else from the run's parameter set; nullptr for `w`, which the emitter bakes per RK stage.
};

/**
 * @brief Builds the built-in table once, in catalog order.
 * The table is static but the getters take the parameters as arguments, so a
 * value is read from the current parameters at call time rather than captured. The
 * level argument of a getter selects the refinement level whose grid and time values are read.
 * @return [const std::vector<BuiltinScalar>&] Table of built-in scalars.
 */
const std::vector<BuiltinScalar>& builtinScalars();

/**
 * @brief Looks up a built-in by name, or nullptr when it is not a built-in.
 * The index is hashed because scalarValue() calls this on every plan sync; a
 * linear scan over the table would run on that same hot path.
 * @param[in] name [const std::string&] Name of the scalar to find.
 * @return [const BuiltinScalar*] Matching entry, or nullptr.
 */
const BuiltinScalar* findBuiltinScalar( const std::string& name );

/**
 * @brief True when `name` names a built-in scalar.
 * @param[in] name [const std::string&] Scalar name to test.
 * @return [bool] true when the name is a built-in.
 */
inline bool isBuiltinScalar( const std::string& name ) {
    return findBuiltinScalar( name ) != nullptr;
}

}

