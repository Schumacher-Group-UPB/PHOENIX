#pragma once

// Small, GUI-independent CSV / file-path helpers for PHOENIX::Analysis.
//
// The GUI's exports (Time Evolution, Kymograph, Overview) historically lived in
// gui/render/panel_export.hpp and needed SFML; the headless analysis engine must
// be able to write the SAME tables without any GUI dependency, so the writing
// primitives are here. They are pure host-side std::filesystem/std::fstream code
// with no ImGui, no solver and no DeviceMatrix dependency.

#include <string>
#include <vector>

namespace PHOENIX::Analysis {

// Replace every byte that is not a legal Windows filename guard with '_' and
// strip an ImGui "##id" suffix, so a label like "Psi+ @ (100, 50)##tev" becomes
// a safe file component. This mirrors Gui::sanitiseFileComponent exactly.
std::string sanitiseFileComponent( const std::string& s );

// "<dir>/<name>" with collision avoidance: if the target exists, "_2", "_3", …
// is inserted before the extension, so two exports at the same simulation time
// never silently overwrite one another. Mirrors Gui::uniqueExportPath.
std::string uniqueExportPath( const std::string& dir, const std::string& fname );

// Write a CSV table (`header` then one line per `rows` entry) to `path`.
// RFC-4180 quoting: a field is wrapped in quotes when it contains a comma,
// quote, newline or CR; embedded quotes are doubled. Returns false when the
// file cannot be opened. Mirrors Gui::writeCsvFile.
bool writeCsvFile( const std::string& path,
                   const std::vector<std::string>& header,
                   const std::vector<std::vector<std::string>>& rows );

} // namespace PHOENIX::Analysis
