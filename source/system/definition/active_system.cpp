#include "system/definition/active_system.hpp"

#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "system/definition/builtin_systems.hpp"

namespace {

struct ActiveSystemStorage {
    PHOENIX::System::SystemDocument document;
    std::string source_name;
    std::string text; // raw source the document was parsed from (subplan 14)
    bool loaded = false;
    int version = 0;
    // Subplan 14: in-memory system texts registered by a .phoenix import, keyed
    // by the name/path the runstring uses for `--system`.
    std::map<std::string, std::string> registered;
};

ActiveSystemStorage& storage() {
    static ActiveSystemStorage s;
    return s;
}

std::string readFile( const std::string& path ) {
    std::ifstream file( path, std::ios::binary );
    if ( !file )
        throw std::runtime_error( "Cannot open system file '" + path + "'." );
    std::ostringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

} // namespace

namespace PHOENIX::System {

void selectActiveSystem( const std::string& name_or_path ) {
    if ( name_or_path.empty() )
        throw std::runtime_error( "Empty system name/path." );

    ActiveSystemStorage& s = storage();

    std::string text;
    std::string source = name_or_path;
    // Subplan 14: a text registered by a .phoenix import wins over a built-in or
    // a same-named file, so the project reproduces its exact system.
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

    // Re-selecting the same source with the same text is a no-op: it is
    // immutable, and avoiding the version bump keeps ParameterRegistry::all()
    // from rebuilding when the GUI validates a candidate runstring for the
    // running system.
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

} // namespace PHOENIX::System
