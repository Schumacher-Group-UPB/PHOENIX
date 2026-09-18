#pragma once

// The active system document (C1 subplan 03).
//
// Exactly one `SystemDocument` is active at a time. It is selected once at
// startup from `--system <name|path>` (defaulting to the built-in `gpscalar`)
// and is what the ParameterRegistry is built from. The holder is process-global
// because the registry is consulted from many places (CLI, --help, config load,
// timeline replay, GUI) that do not all have a SystemParameters at hand.
//
// `activeSystemVersion()` increments on every selection so a consumer that
// caches a registry derived from the document (ParameterRegistry::all) can
// rebuild it when the selection changes. Host-only and backend-neutral.

#include <string>

#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

// Resolve `name_or_path` (a built-in name, or a path to a `.system` file),
// parse it with the one system-file parser and make it active. Throws
// std::runtime_error with the rendered diagnostics when the file does not
// exist or does not parse.
void selectActiveSystem( const std::string& name_or_path );

// The active document. On first use (nothing selected yet) the built-in
// `gpscalar` is loaded lazily, so every consumer sees a valid document.
const SystemDocument& activeDocument();

// Human-readable source of the active document (built-in name or file path).
const std::string& activeSystemSourceName();

// Monotonic counter, incremented by every selectActiveSystem call.
int activeSystemVersion();

} // namespace PHOENIX::System
