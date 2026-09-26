#pragma once

/**
 * @file param_value.hpp
 * @brief A single typed parameter value.
 *
 * Shared by the CLI ParameterRegistry and the generic per-system value store on
 * SystemParameters. It lives in its own header so `SystemParameters` can own a
 * `std::unordered_map<std::string, ParamValue>` without including the full
 * registry (which includes `SystemParameters`). Host-only, backend-neutral.
 */

#include <string>
#include <variant>

#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief A registry parameter value. Typed so a single descriptor can drive editing,
 * config loading, and timeline replay regardless of the underlying member type.
 *
 * `Type::complex` is only ever held by a derived (`FORMULA`) system parameter
 * declared `complex64 | complex32`; such values are computed, never user-set, so
 * no registry descriptor or GUI editor carries one.
 */
using ParamValue = std::variant<Type::real, int, bool, std::string, Type::complex>;

} // namespace PHOENIX
