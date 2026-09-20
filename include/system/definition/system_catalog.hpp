#pragma once

// C1 subplan 16 — the catalogue of selectable system definitions.
//
// The catalogue is the single list the Setup window's system picker renders:
// the embedded built-ins (always present, in selection order) plus every
// external `.system` file the user has loaded, either from the command line
// (`--system <path>`, registered by noteActive) or from the picker itself
// (addFile). Each entry keeps the parsed document and the raw source text so
// the picker can show diagnostics and the `.phoenix` writer can embed the exact
// definition (D-C1-40).
//
// `selection` is the token that goes after `--system` — a built-in name or an
// external file path; `label` is the human-readable name shown in the picker
// (the document's declared `-- System --` name when present, otherwise the file
// stem). Parsing happens once, at load time: nothing here is on the hot path.
//
// Host-only and backend-neutral.

#include <string>
#include <vector>

#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

// One selectable system definition.
struct SystemCatalogEntry {
    std::string selection; // token for `--system` (built-in name or file path)
    std::string label;     // display name for the picker
    std::string path;      // external file path; empty for built-ins
    bool        builtin = false;
    bool        valid   = true;
    std::string text;      // raw source (for .phoenix embedding)
    std::string error;     // rendered diagnostics when !valid
    SystemDocument document; // parsed document; empty when !valid
};

// An ordered list of available systems. The built-ins are seeded by the
// constructor and reset() and are never removed; external entries append after
// them. Owned by the GUI (one per application session) so it survives the
// session relaunch a system switch performs.
class SystemCatalog {
   public:
    SystemCatalog();

    // Forget every external entry and re-seed the built-ins.
    void reset();

    const std::vector<SystemCatalogEntry>& entries() const { return entries_; }

    // Index of the entry whose `selection` equals `selection`, or -1.
    int indexOf( const std::string& selection ) const;

    // Read + parse an external system file and register it (replacing an entry
    // with the same path). Returns false and fills `err` with the rendered
    // diagnostics when the file cannot be read or does not parse; no entry is
    // added in that case, so the picker never lists an unusable system.
    bool addFile( const std::string& path, std::string& err );

    // Make sure the currently active system is listed and its text is current.
    // Called once per launched session so a `--system <path>` (or a `.phoenix`
    // embedded definition registered under a name) appears in the picker.
    void noteActive( const std::string& selection, const std::string& text );

   private:
    std::vector<SystemCatalogEntry> entries_;
};

} // namespace PHOENIX::System
