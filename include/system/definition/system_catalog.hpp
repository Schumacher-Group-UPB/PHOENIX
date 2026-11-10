#pragma once

/**
 * @file system_catalog.hpp
 * @brief The catalogue of selectable system definitions.
 *
 * The single list the Setup window's system picker renders: the embedded built-ins plus
 * every external `.system` file loaded. Each entry keeps its parsed document and raw source
 * so the `.phoenix` writer can embed the exact definition.
 */

#include <string>
#include <vector>

#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/**
 * @brief One selectable system definition.
 */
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
 * @note Built-ins are seeded by the constructor and `reset()` and are never removed;
 * external entries append after them. Owned by the GUI so it survives a system switch.
 */
class SystemCatalog {
   public:
    /**
     * @brief Construct and seed the built-in entries.
     */
    SystemCatalog();

    /**
     * @brief Clears the list and re-seeds the built-ins, parsing each one.
     */
    void reset();

    /**
     * @brief The ordered entries.
     * @return [const std::vector<SystemCatalogEntry>&] TODO
     */
    const std::vector<SystemCatalogEntry>& entries() const { return entries_; }

    /**
     * @brief Index of the entry whose `selection` equals `selection`, or -1.
     * @param[in] selection [const std::string&] TODO
     * @return [int] TODO
     */
    int indexOf( const std::string& selection ) const;

    /**
     * @brief Read and parse an external system file, replacing an entry with the same path.
     * @param[in] path [const std::string&] TODO
     * @param[in,out] err [std::string&] TODO
     * @return [bool] false, with @p err carrying the diagnostics, when the file cannot be read or
     * does not parse; no entry is added then, so the picker never lists an unusable system.
     */
    bool addFile( const std::string& path, std::string& err );

    /**
     * @brief Make sure the currently active system is listed and its text is current.
     * An existing entry keeps its place but gets the new source text, because a
     * `.phoenix` import can register an embedded definition under a name that a
     * built-in or a same-named file already occupies, and the picker must embed the
     * text that is actually active.
     * @param[in] selection [const std::string&] TODO
     * @param[in] text [const std::string&] TODO
     * @note Called once per launched session, so a `--system <path>` or an embedded
     * definition appears in the picker.
     */
    void noteActive( const std::string& selection, const std::string& text );

   private:
    std::vector<SystemCatalogEntry> entries_; ///< The ordered entries.
};

}

