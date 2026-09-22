#pragma once

/**
 * @file active_system.hpp
 * @brief The process-global active system document.
 *
 * Exactly one `SystemDocument` is active at a time. It is selected once at
 * startup from `--system <name|path>` (defaulting to the built-in `gpscalar`)
 * and is what the ParameterRegistry is built from. The holder is process-global
 * because the registry is consulted from many places (CLI, `--help`, config
 * load, timeline replay, GUI) that do not all have a SystemParameters at hand.
 *
 * `activeSystemVersion()` increments on every selection so a consumer that caches
 * a registry derived from the document (ParameterRegistry::all) can rebuild it
 * when the selection changes. Host-only and backend-neutral.
 */

#include <string>

#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/**
 * @brief Resolve, parse and activate a system definition.
 * @param name_or_path  a built-in name, or a path to a `.system` file.
 * @throws std::runtime_error  with the rendered diagnostics when the file does
 *         not exist or does not parse.
 */
void selectActiveSystem( const std::string& name_or_path );

/**
 * @brief The active document.
 *
 * On first use (nothing selected yet) the built-in `gpscalar` is loaded lazily,
 * so every consumer sees a valid document.
 */
const SystemDocument& activeDocument();

/** @brief Human-readable source of the active document (built-in name or file path). */
const std::string& activeSystemSourceName();

/**
 * @brief The raw source text the active document was parsed from.
 *
 * Either the embedded built-in text or the external file contents. `.phoenix`
 * embeds it verbatim so a project reproduces its exact system.
 */
const std::string& activeSystemText();

/**
 * @brief Register an in-memory system-definition text under `source_name`.
 *
 * A subsequent `selectActiveSystem(name_or_path)` then resolves to it in
 * preference to a built-in or a file of the same name. `.phoenix` import uses
 * this to reproduce a run's exact system even when its external file is absent.
 * Parses eagerly.
 *
 * @param source_name  the token the text is registered under.
 * @param text         the raw system-definition source.
 * @param err          receives the rendered diagnostics on failure.
 * @return false when the text is not a valid system document.
 */
bool registerSystemText( const std::string& source_name, const std::string& text, std::string& err );

/** @brief Monotonic counter, incremented by every selectActiveSystem call. */
int activeSystemVersion();

} // namespace PHOENIX::System
