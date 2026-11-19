#pragma once

/**
 * @file state_bindings.hpp
 * @brief Builds the `in_<name>` / `out_<name>` accessor binding for a state component.
 */

#include <string>

namespace PHOENIX::StateBindings {

/**
 * @brief The `in(<matrix>)` accessor binding name for a component.
 * @param[in] matrix [const std::string&] Matrix name.
 * @return [std::string] Binding name `in_<matrix>`.
 */
inline std::string in( const std::string& matrix ) { return "in_" + matrix; }
/**
 * @brief The `out(<matrix>)` accessor binding name for a component.
 * @param[in] matrix [const std::string&] Matrix name.
 * @return [std::string] Binding name `out_<matrix>`.
 */
inline std::string out( const std::string& matrix ) { return "out_" + matrix; }

}
