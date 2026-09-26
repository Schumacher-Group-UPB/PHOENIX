#pragma once

/**
 * @file builtin_scalars.hpp
 * @brief The system-agnostic built-in scalars: the single table every scalar
 *        consumer derives from.
 *
 * A built-in is a value the solver owns independently of the active system —
 * grid geometry (`N_c`, `dx`, `dV`, ...), time (`t`, `dt`, `t_max`, the per-stage
 * abscissa `w`) and constants (`pi`, `imag_unit`, `minus_i`, `half_i`, and the
 * SI constants `h_bar`, `m_e`, `e_e`). Every physics value in solver units (GP
 * or otherwise) is declared by the system file instead, either
 * as a base parameter or as a `FORMULA(...)` derived from built-ins and earlier
 * parameters.
 *
 * Three consumers read this table and nothing else for the built-in names:
 *   - `System::solverScalarCatalog()` declares the `kernel` entries a kernel body
 *     references (kernel_binding.cpp);
 *   - `KernelRuntime::scalarValue()` resolves their values;
 *   - `SystemParameters::resolveIdentifier()` resolves derived-formula and guard
 *     identifiers (built-ins first, then the declared system values).
 * The system parser also uses it to reject formula identifiers that are neither
 * a built-in nor an earlier declared parameter, formulas over the per-step
 * time built-ins (`t`, `dt`, `t_max`, `w`), and parameter names that would
 * shadow a built-in. Euler's number is deliberately not a built-in (it would
 * block a parameter named `e`); a formula spells it `exp(1.0)`.
 *
 * Host-only and CUDA-free: the getters read `SystemParameters` plain data.
 */

#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"
#include "system/param_value.hpp"

namespace PHOENIX {
class SystemParameters;
}

namespace PHOENIX::System {

/**
 * @brief The universal SI constants behind the `h_bar`, `m_e` and `e_e` built-ins,
 *        with the literals the solver has always used (bit-identical derived
 *        values, e.g. the GP `dt_default`). Fixed, not user-settable.
 */
namespace SI {
inline constexpr double h_bar = 1.0545718e-34;  ///< Reduced Planck constant [J s].
inline constexpr double m_e   = 9.10938356e-31; ///< Electron mass [kg].
inline constexpr double e_e   = 1.60217662e-19; ///< Elementary charge [C].
} // namespace SI

/** @brief One built-in scalar. */
struct BuiltinScalar {
    const char* name;                   ///< Name as referenced by kernel bodies / formulas.
    std::vector<DSL::VectorType> types; ///< Declared precision union, highest-first.

    /**
     * @brief True when the scalar catalog declares it for kernel bodies.
     *
     * False for the formula/guard-only names (`N_c`, `N_r`, `N2`, `t`, `t_max`,
     * `pi`, `h_bar`, `m_e`, `e_e`): kernel bodies get the grid extent from the skeleton
     * (`row_stride`, `stage_stride`) and may use these names for their own locals.
     */
    bool kernel;

    /**
     * @brief Current value. nullptr for `w`, which the emitter bakes per RK stage
     * and which therefore has no solver-side value.
     */
    ParamValue ( *get )( const SystemParameters& );
};

/** @brief The built-in table, in catalog order. */
const std::vector<BuiltinScalar>& builtinScalars();

/** @brief The built-in named `name`, or nullptr. */
const BuiltinScalar* findBuiltinScalar( const std::string& name );

/** @brief True when `name` names a built-in scalar. */
inline bool isBuiltinScalar( const std::string& name ) {
    return findBuiltinScalar( name ) != nullptr;
}

} // namespace PHOENIX::System
