#include "system/definition/active_system.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "system/definition/builtin_systems.hpp"

namespace {

struct ActiveSystemStorage {
    PHOENIX::System::SystemDocument document;
    std::string source_name;
    bool loaded = false;
    int version = 0;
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

    std::string text;
    std::string source = name_or_path;
    if ( const char* embedded = Builtin::text( name_or_path ) ) {
        text = embedded;
        source = name_or_path;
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

    ActiveSystemStorage& s = storage();
    // Re-selecting the same embedded built-in is a no-op: it is immutable, and
    // avoiding the version bump keeps ParameterRegistry::all() from rebuilding
    // when the GUI validates a candidate runstring for the running system.
    if ( s.loaded && s.source_name == source && Builtin::contains( name_or_path ) )
        return;

    SystemParseResult result = parseSystemSource( text, source );
    if ( !result.ok() )
        throw std::runtime_error( "Invalid system definition '" + name_or_path + "':\n" +
                                  formatDiagnostics( result.diagnostics, source ) );

    s.document = std::move( result.document );
    s.source_name = std::move( source );
    s.loaded = true;
    ++s.version;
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

int activeSystemVersion() {
    ActiveSystemStorage& s = storage();
    if ( !s.loaded )
        selectActiveSystem( "gpscalar" );
    return s.version;
}

} // namespace PHOENIX::System
