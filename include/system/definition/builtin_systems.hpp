#pragma once

// Built-in system definitions (C1 subplan 02).
//
// The built-in systems (`gpscalar`, `gptetm` and the plain 2D NLSE `nlse2d`
// acceptance system, subplan 17) are plain-text system files (systems/*.system)
// embedded into the binary at configure time as raw string literals by
// cmake/embed_system_sources.cmake. They are parsed at startup by the *same*
// parser that reads external system files (D-C1-8): this header only exposes the
// name -> text registry, never a C++ shortcut of the declarations.
//
// Host-only and backend-neutral.

#include <string>
#include <vector>

#include "systems_gen.hpp" // generated: kSystemSource_gpscalar / _gptetm / _nlse2d

namespace PHOENIX::System::Builtin {

// The embedded built-in system names, in selection order. The first entry is
// the default system (D-C1-37: default `gpscalar`).
inline const std::vector<std::string>& names() {
    static const std::vector<std::string> kNames = { "gpscalar", "gptetm", "nlse2d" };
    return kNames;
}

inline bool contains( const std::string& name ) {
    for ( const std::string& n : names() )
        if ( n == name ) return true;
    return false;
}

// Embedded source text for a built-in, or nullptr when `name` is not built in.
// The returned pointer is to a `constexpr` string literal with static storage.
inline const char* text( const std::string& name ) {
    if ( name == "gpscalar" ) return kSystemSource_gpscalar;
    if ( name == "gptetm" ) return kSystemSource_gptetm;
    if ( name == "nlse2d" ) return kSystemSource_nlse2d;
    return nullptr;
}

} // namespace PHOENIX::System::Builtin
