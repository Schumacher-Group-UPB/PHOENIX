/**
 * @file active_system.cpp
 * @brief Resolution, caching and versioning of the process-global active system.
 */

#include "system/definition/active_system.hpp"

#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "system/definition/builtin_systems.hpp"

namespace {

/**
 * @brief Process-wide state of the active system definition and its registered import texts.
 */
struct ActiveSystemStorage {
    PHOENIX::System::SystemDocument document; ///< Parsed active system document; meaningful only when `loaded`.
    std::string source_name; ///< Name or path the active system was loaded under.
    std::string text; ///< raw source the document was parsed from
    bool loaded = false; ///< True once a system has been loaded.
    int version = 0; ///< Counter that changes each time the active system is replaced.
    std::map<std::string, std::string> registered; ///< Texts registered by a .phoenix import, keyed by the name/path the runstring uses for `--system`.
};

/**
 * @brief The single storage instance shared by every accessor in this file.
 * @return [ActiveSystemStorage&] Storage shared by every accessor in this file.
 */
ActiveSystemStorage& storage() {
    static ActiveSystemStorage s;
    return s;
}

/**
 * @brief Reads a whole file as binary text.
 * @param[in] path [const std::string&] File path to read.
 * @throws std::runtime_error When the file cannot be opened.
 * @return [std::string] The file contents, unmodified.
 */
std::string readFile( const std::string& path ) {
    std::ifstream file( path, std::ios::binary );
    if ( !file )
        throw std::runtime_error( "Cannot open system file '" + path + "'." );
    std::ostringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

}

namespace PHOENIX::System {

void selectActiveSystem( const std::string& name_or_path ) {
    if ( name_or_path.empty() )
        throw std::runtime_error( "Empty system name/path." );

    ActiveSystemStorage& s = storage();

    std::string text;
    std::string source = name_or_path;
    const auto reg = s.registered.find( name_or_path );
    if ( reg != s.registered.end() ) {
        text = reg->second;
    } else if ( const char* embedded = Builtin::text( name_or_path ) ) {
        text = embedded;
    } else if ( std::filesystem::exists( name_or_path ) ) {
        text = readFile( name_or_path );
    } else {
        std::string names;
        for ( const std::string& n : Builtin::names() )
            names += ( names.empty() ? "" : ", " ) + n;
        throw std::runtime_error( "Unknown system '" + name_or_path +
                                  "' (built-ins: " + names +
                                  "; or pass a path to a .system file)." );
    }

    if ( s.loaded && s.source_name == source && s.text == text )
        return;

    SystemParseResult result = parseSystemSource( text, source );
    if ( !result.ok() )
        throw std::runtime_error( "Invalid system definition '" + name_or_path + "':\n" +
                                  formatDiagnostics( result.diagnostics, source ) );

    s.document = std::move( result.document );
    s.source_name = std::move( source );
    s.text = std::move( text );
    s.loaded = true;
    ++s.version;
}

bool registerSystemText( const std::string& source_name, const std::string& text, std::string& err ) {
    if ( source_name.empty() ) {
        err = "Cannot register a system definition without a source name.";
        return false;
    }
    SystemParseResult result = parseSystemSource( text, source_name );
    if ( !result.ok() ) {
        err = "Embedded system definition '" + source_name + "' is invalid:\n" +
              formatDiagnostics( result.diagnostics, source_name );
        return false;
    }
    storage().registered[source_name] = text;
    return true;
}

const SystemDocument& activeDocument() {
    ActiveSystemStorage& s = storage();
    if ( !s.loaded )
        selectActiveSystem( "gpscalar" );
    return s.document;
}

const std::string& activeSystemSourceName() {
    ActiveSystemStorage& s = storage();
    if ( !s.loaded )
        selectActiveSystem( "gpscalar" );
    return s.source_name;
}

const std::string& activeSystemText() {
    ActiveSystemStorage& s = storage();
    if ( !s.loaded )
        selectActiveSystem( "gpscalar" );
    return s.text;
}

int activeSystemVersion() {
    ActiveSystemStorage& s = storage();
    if ( !s.loaded )
        selectActiveSystem( "gpscalar" );
    return s.version;
}

}
