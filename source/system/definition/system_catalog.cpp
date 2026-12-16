/**
 * @file system_catalog.cpp
 * @brief Seeds and maintains the catalogue of selectable system definitions.
 */

#include "system/definition/system_catalog.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

#include "system/definition/builtin_systems.hpp"

namespace {

/**
 * @brief Filename stem of `path`, or `path` itself when it has none.
 * @param[in] path [const std::string&] Path or selection token.
 * @return [std::string] The filename without directory or extension, or @p path unchanged when that is empty.
 */
std::string pathStem( const std::string& path ) {
    std::filesystem::path p( path );
    const std::string stem = p.stem().string();
    return stem.empty() ? path : stem;
}

/**
 * @brief Picker label for one entry.
 * Precedence is the document `title`, then its declared `-- System --` name when
 * it differs from the selection token, then the file stem. parseSystemSource()
 * falls back to the source name, so "declared name differs" is exactly what an
 * explicit name looks like.
 * @param[in] selection [const std::string&] Token the system was selected by: a path or a built-in name.
 * @param[in] doc [const PHOENIX::System::SystemDocument&] Parsed system document supplying `title` and `name`.
 * @return [std::string] Label shown in the system picker.
 */
std::string labelFor( const std::string& selection, const PHOENIX::System::SystemDocument& doc ) {
    if ( !doc.title.empty() ) return doc.title;
    if ( !doc.name.empty() && doc.name != selection ) return doc.name;
    return pathStem( selection );
}

/**
 * @brief Copies the picker label and the GUI metadata off a parsed document.
 * @param[in,out] e [PHOENIX::System::SystemCatalogEntry&] Entry whose `selection` is read and whose `label`, `title` and `description` are written.
 * @param[in] doc [const PHOENIX::System::SystemDocument&] Parsed system document supplying the title and description.
 */
void fillEntryMetadata( PHOENIX::System::SystemCatalogEntry& e,
                        const PHOENIX::System::SystemDocument& doc ) {
    e.label       = labelFor( e.selection, doc );
    e.title       = doc.title;
    e.description = doc.description;
}

/**
 * @brief Reads a whole file as binary text; empty when it cannot be opened.
 * @param[in] path [const std::string&] File path to read.
 * @return [std::string] The file contents, or an empty string when the file cannot be opened.
 */
std::string readFile( const std::string& path ) {
    std::ifstream file( path, std::ios::binary );
    if ( !file ) return {};
    std::ostringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

}

namespace PHOENIX::System {

SystemCatalog::SystemCatalog() {
    reset();
}

void SystemCatalog::reset() {
    entries_.clear();
    for ( const std::string& name : Builtin::names() ) {
        SystemCatalogEntry e;
        e.selection = name;
        e.label     = name;
        e.builtin   = true;
        const char* src = Builtin::text( name );
        e.text = src ? src : "";

        SystemParseResult r = parseSystemSource( e.text, name );
        if ( r.ok() ) {
            e.valid = true;
            fillEntryMetadata( e, r.document );
            e.document = std::move( r.document );
        } else {
            e.valid = false;
            e.error = formatDiagnostics( r.diagnostics, name );
        }
        entries_.push_back( std::move( e ) );
    }
}

int SystemCatalog::indexOf( const std::string& selection ) const {
    for ( std::size_t i = 0; i < entries_.size(); ++i )
        if ( entries_[i].selection == selection ) return (int)i;
    return -1;
}

bool SystemCatalog::addFile( const std::string& path, std::string& err ) {
    const std::string text = readFile( path );
    if ( text.empty() ) {
        err = "Cannot read system file '" + path + "' (missing or empty).";
        return false;
    }

    SystemParseResult r = parseSystemSource( text, path );
    if ( !r.ok() ) {
        err = "Invalid system definition '" + path + "':\n" + formatDiagnostics( r.diagnostics, path );
        return false;
    }

    SystemCatalogEntry e;
    e.selection = path;
    e.path      = path;
    e.builtin   = false;
    e.valid     = true;
    e.text      = text;
    fillEntryMetadata( e, r.document );
    e.document  = std::move( r.document );

    const int idx = indexOf( path );
    if ( idx >= 0 ) entries_[(std::size_t)idx] = std::move( e );
    else            entries_.push_back( std::move( e ) );
    return true;
}

void SystemCatalog::noteActive( const std::string& selection, const std::string& text ) {
    if ( selection.empty() ) return;

    const int idx = indexOf( selection );
    if ( idx >= 0 ) {
        entries_[(std::size_t)idx].text = text;
        return;
    }

    SystemCatalogEntry e;
    e.selection = selection;
    e.builtin   = Builtin::contains( selection );
    e.path      = e.builtin ? "" : selection;
    e.text      = text;

    SystemParseResult r = parseSystemSource( text, selection );
    if ( r.ok() ) {
        e.valid = true;
        fillEntryMetadata( e, r.document );
        e.document = std::move( r.document );
    } else {
        e.valid = false;
        e.error = formatDiagnostics( r.diagnostics, selection );
        e.label = pathStem( selection );
    }
    entries_.push_back( std::move( e ) );
}

}
