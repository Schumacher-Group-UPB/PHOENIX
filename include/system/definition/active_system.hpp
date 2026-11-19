#pragma once

/**
 * @file active_system.hpp
 * @brief The process-global active system document.
 *
 * Process-global because the registry derived from it is consulted from the CLI, `--help`,
 * config load, timeline replay and the GUI, which do not all hold a SystemParameters.
 */

#include <string>

#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/**
 * @brief Resolves the source text, parses it and publishes the new document.
 * Precedence is registered text, then built-in, then file path: the registered
 * text wins so a `.phoenix` import reproduces its exact system even when a file
 * of the same name is present. Re-selecting an unchanged source is a no-op that
 * deliberately skips the version bump, because ParameterRegistry::all() rebuilds
 * on every bump and the GUI validates candidate runstrings against the running
 * system.
 * @param[in] name_or_path [const std::string&] A built-in name, or a path to a `.system` file.
 * @throws std::runtime_error when the source is empty, unknown, unreadable or not a valid system document.
 */
void selectActiveSystem( const std::string& name_or_path );

/**
 * @brief Loads the built-in default on first use, then returns the document.
 * @return [const SystemDocument&] Active system document, valid for the process lifetime until the next selection.
 * @note The built-in `gpscalar` is loaded lazily on first use, so every consumer sees a
 * valid document.
 */
const SystemDocument& activeDocument();

/**
 * @brief Human-readable source of the active document (built-in name or file path).
 * @return [const std::string&] Name of a built-in or the path of the loaded file.
 */
const std::string& activeSystemSourceName();

/**
 * @brief Loads the built-in default on first use, then returns its text.
 * @return [const std::string&] Active system text.
 * @note A `.phoenix` project embeds it verbatim, so the run reproduces its exact system.
 */
const std::string& activeSystemText();

/**
 * @brief Parses and stores a system text for later selection by name.
 * @param[in] source_name [const std::string&] Name under which the text is selected.
 * @param[in] text [const std::string&] System document text to parse and store.
 * @param[in,out] err [std::string&] Receives the rendered diagnostics on failure.
 * @return [bool] false when the text is not a valid system document.
 * @note Parses eagerly, and a later selectActiveSystem() prefers the registered text over
 * a built-in or a file of the same name.
 */
bool registerSystemText( const std::string& source_name, const std::string& text, std::string& err );

/**
 * @brief Loads the built-in default on first use, then returns the version.
 * @return [int] Revision counter of the active system; changes whenever a different source is selected.
 */
int activeSystemVersion();

}

