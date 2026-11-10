#pragma once

/**
 * @file param_value.hpp
 * @brief A single typed parameter value.
 *
 * Lives in its own header so `SystemParameters` can own a value map without including the
 * full registry, which includes `SystemParameters` in turn.
 */

#include <string>
#include <variant>

#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief A registry parameter value, typed so one descriptor can drive editing, config
 * loading and timeline replay regardless of the underlying member type.
 * @note `Type::complex` is only ever held by a derived (`FORMULA`) parameter; those values
 * are computed, never user-set.
 */
using ParamValue = std::variant<Type::real, int, bool, std::string, Type::complex>;

}

