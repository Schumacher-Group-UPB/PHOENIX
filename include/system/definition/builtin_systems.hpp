#pragma once

/**
 * @file builtin_systems.hpp
 * @brief Embedded built-in system definitions.
 *
 * The `systems/*.system` files are embedded at configure time and parsed at startup by the
 * same parser that reads external files; this header only exposes the name-to-text registry.
 */

#include <string>
#include <vector>

#include "systems_gen.hpp"

namespace PHOENIX::System::Builtin {

/**
 * @brief The embedded built-in system names, in selection order.
 * @return [const std::vector<std::string>&] Names of the built-in systems; the first is the default.
 * @note The first entry is the default system.
 */
inline const std::vector<std::string>& names() {
    static const std::vector<std::string> kNames = { "gpscalar", "gptetm", "nlse2d" };
    return kNames;
}

/**
 * @brief True when `name` is one of the embedded built-in systems.
 * @param[in] name [const std::string&] System name to test.
 * @return [bool] true when the name is a built-in.
 */
inline bool contains( const std::string& name ) {
    for ( const std::string& n : names() )
        if ( n == name ) return true;
    return false;
}

/**
 * @brief Embedded source text for a built-in.
 * @param[in] name [const std::string&] Built-in system name.
 * @return [const char*] A string literal with static storage, or nullptr when @p name is not built in.
 */
inline const char* text( const std::string& name ) {
    if ( name == "gpscalar" ) return kSystemSource_gpscalar;
    if ( name == "gptetm" ) return kSystemSource_gptetm;
    if ( name == "nlse2d" ) return kSystemSource_nlse2d;
    return nullptr;
}

}

