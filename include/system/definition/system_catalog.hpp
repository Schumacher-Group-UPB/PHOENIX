#pragma once

/**
 * @file system_catalog.hpp
 * @brief The catalogue of selectable system definitions.
 *
 * The catalogue is the single list the Setup window's system picker renders: the
 * embedded built-ins (always present, in selection order) plus every external
 * `.system` file the user has loaded, either from the command line
 * (`--system <path>`, registered by noteActive) or from the picker itself
 * (addFile). Each entry keeps the parsed document and the raw source text so the
 * picker can show diagnostics and the `.phoenix` writer can embed the exact
 * definition.
 *
 * `selection` is the token that goes after `--system` — a built-in name or an
 * external file path; `label` is the human-readable name shown in the picker
 * (the document's declared `-- System --` name when present, otherwise the file
 * stem). Parsing happens once, at load time: nothing here is on the hot path.
 *
 * Host-only and backend-neutral.
 */

#include <string>
#include <vector>

#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/** @brief One selectable system definition. */
struct SystemCatalogEntry {
    std::string selection;   ///< Token for `--system` (built-in name or file path).
    std::string label;       ///< Display name for the picker (the document's `title` when set).
    std::string title;       ///< Document's `title`, if any (empty otherwise).
    std::string description; ///< Document's `description`, if any (empty otherwise).
    std::string path;        ///< External file path; empty for built-ins.
    bool        builtin = false; ///< True for an embedded built-in system.
    bool        valid   = true;  ///< True when the document parsed.
    std::string text;        ///< Raw source (for .phoenix embedding).
    std::string error;       ///< Rendered diagnostics when `!valid`.
    SystemDocument document; ///< Parsed document; empty when `!valid`.
};

/**
 * @brief An ordered list of available systems.
 *
 * The built-ins are seeded by the constructor and `reset()` and are never
 * removed; external entries append after them. Owned by the GUI (one per
 * application session) so it survives the session relaunch a system switch
 * performs.
 */
class SystemCatalog {
   public:
    /** @brief Construct and seed the built-in entries. */
    SystemCatalog();

    /** @brief Forget every external entry and re-seed the built-ins. */
    void reset();

    /** @brief The ordered entries. */
    const std::vector<SystemCatalogEntry>& entries() const { return entries_; }

    /** @brief Index of the entry whose `selection` equals `selection`, or -1. */
    int indexOf( const std::string& selection ) const;

    /**
     * @brief Read + parse an external system file and register it.
     *
     * Replaces an entry with the same path.
     * @return false and fills `err` with the rendered diagnostics when the file
     *         cannot be read or does not parse; no entry is added in that case,
     *         so the picker never lists an unusable system.
     */
    bool addFile( const std::string& path, std::string& err );

    /**
     * @brief Make sure the currently active system is listed and its text is current.
     * Called once per launched session so a `--system <path>` (or a `.phoenix`
     * embedded definition registered under a name) appears in the picker.
     */
    void noteActive( const std::string& selection, const std::string& text );

   private:
    std::vector<SystemCatalogEntry> entries_; ///< The ordered entries.
};

} // namespace PHOENIX::System
