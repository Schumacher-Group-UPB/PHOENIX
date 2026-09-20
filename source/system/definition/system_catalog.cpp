#include "system/definition/system_catalog.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

#include "system/definition/builtin_systems.hpp"

namespace {

std::string pathStem( const std::string& path ) {
    std::filesystem::path p( path );
    const std::string stem = p.stem().string();
    return stem.empty() ? path : stem;
}

// The label for an entry: the document's declared `-- System --` name when the
// file carries one, otherwise the file stem. `parseSystemSource` falls back to
// the source name (the path) when no name is declared, so an explicit name is
// exactly "the parsed name differs from the selection token".
std::string labelFor( const std::string& selection, const PHOENIX::System::SystemDocument& doc ) {
    if ( !doc.name.empty() && doc.name != selection ) return doc.name;
    return pathStem( selection );
}

std::string readFile( const std::string& path ) {
    std::ifstream file( path, std::ios::binary );
    if ( !file ) return {};
    std::ostringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

} // namespace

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
            e.valid    = true;
            e.label    = labelFor( name, r.document );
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
    e.label     = labelFor( path, r.document );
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
        // Refresh the source text: a `.phoenix` import can register an embedded
        // definition under a name a built-in or a same-named file already holds,
        // and the picker must embed the text that is actually active.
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
        e.valid    = true;
        e.label    = labelFor( selection, r.document );
        e.document = std::move( r.document );
    } else {
        e.valid = false;
        e.error = formatDiagnostics( r.diagnostics, selection );
        e.label = pathStem( selection );
    }
    entries_.push_back( std::move( e ) );
}

} // namespace PHOENIX::System
