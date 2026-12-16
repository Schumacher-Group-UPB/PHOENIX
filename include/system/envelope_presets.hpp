#pragma once

/**
 * @file envelope_presets.hpp
 * @brief Envelope presets stored as `--envelope` clause files in the workspace folder.
 *
 * A preset is a plain text file `<workspace>/presets/envelopes/<name>.env` that holds the envelope's
 * clause lines (see EnvelopeText::clause), optionally preceded by `#` comment lines. The same text
 * can be pasted into a runstring or loaded with `--config`.
 */

#include <filesystem>
#include <string>
#include <vector>

#include "system/envelope.hpp"

namespace PHOENIX::EnvelopePresets {

/**
 * @brief Folder that holds the presets of a workspace.
 * @param[in] workspace [const std::filesystem::path&] Workspace folder.
 * @return [std::filesystem::path] `<workspace>/presets/envelopes`.
 */
std::filesystem::path directory( const std::filesystem::path& workspace );

/**
 * @brief Checks that @p name is usable as a preset file name.
 * A name is 1 to 64 characters of letters, digits, `_`, `-`, `.` and spaces, and does not start with a dot.
 * @param[in] name [const std::string&] Candidate preset name, without extension.
 * @param[out] error [std::string&] Receives the reason when the name is rejected.
 * @return [bool] true when the name is valid.
 */
bool validName( const std::string& name, std::string& error );

/**
 * @brief Lists the presets of a workspace.
 * @param[in] workspace [const std::filesystem::path&] Workspace folder.
 * @return [std::vector<std::string>] Preset names (file stems of `*.env`), sorted; empty when the folder does not exist.
 */
std::vector<std::string> list( const std::filesystem::path& workspace );

/**
 * @brief Writes an envelope as a preset, replacing an existing preset of the same name.
 * @param[in] workspace [const std::filesystem::path&] Workspace folder; the preset folder is created when missing.
 * @param[in] name [const std::string&] Preset name, without extension.
 * @param[in] envelope [const Envelope&] Finalized envelope to store.
 * @param[in] slots [const std::vector<std::string>&] Slots written into the clause (more than one gives a joint `a+b` clause); the slot a preset is later loaded into is the caller's choice.
 * @param[out] error [std::string&] Receives the reason on failure.
 * @return [bool] true when the file was written.
 */
bool save( const std::filesystem::path& workspace, const std::string& name, const Envelope& envelope,
           const std::vector<std::string>& slots, std::string& error );

/**
 * @brief Reads a preset back into an envelope.
 * @param[in] workspace [const std::filesystem::path&] Workspace folder.
 * @param[in] name [const std::string&] Preset name, without extension.
 * @param[out] out [Envelope&] Receives the finalized envelope.
 * @param[out] slots [std::vector<std::string>&] Receives the slots the preset was saved for.
 * @param[out] error [std::string&] Receives the reason on failure: unknown preset, unreadable file or invalid clause text.
 * @return [bool] true when the preset parsed.
 */
bool load( const std::filesystem::path& workspace, const std::string& name, Envelope& out,
           std::vector<std::string>& slots, std::string& error );

/**
 * @brief Deletes a preset file.
 * @param[in] workspace [const std::filesystem::path&] Workspace folder.
 * @param[in] name [const std::string&] Preset name, without extension.
 * @param[out] error [std::string&] Receives the reason on failure.
 * @return [bool] true when the preset existed and was removed.
 */
bool remove( const std::filesystem::path& workspace, const std::string& name, std::string& error );

}
