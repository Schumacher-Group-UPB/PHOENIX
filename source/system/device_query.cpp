/**
 * @file device_query.cpp
 * @brief Implements the `--list-devices` and `--capabilities-json` run modes.
 */

#include "system/device_query.hpp"

#include "backend/backend.hpp"
#include "compute/device.hpp"
#include "misc/commandline_io.hpp"
#include "system/definition/builtin_systems.hpp"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

namespace PHOENIX::DeviceQuery {

namespace {

/**
 * @brief Value of the option @p flag, or an empty string when it is absent.
 * @param[in] argc [int] Number of entries in @p argv.
 * @param[in,out] argv [char**] Argument vector searched; not modified.
 * @param[in] flag [const char*] Option name to look up, e.g. "--backend".
 * @return [std::string] The token following @p flag, or an empty string when @p flag is absent.
 */
std::string readString( int argc, char** argv, const char* flag ) {
    const int idx = PHOENIX::CLIO::findInArgv( flag, argc, argv );
    if ( idx == -1 ) return {};
    int i = idx + 1;
    return PHOENIX::CLIO::getNextStringInput( argv, argc, flag, i );
}

/**
 * @brief Integer value of @p flag, or @p fallback when it is absent.
 * @param[in] argc [int] Number of entries in @p argv.
 * @param[in,out] argv [char**] Argument vector searched; not modified.
 * @param[in] flag [const char*] Option name to look up, e.g. "--device".
 * @param[in] fallback [int] Value returned when @p flag is absent.
 * @return [int] The value after @p flag truncated to int, or @p fallback.
 */
int readInt( int argc, char** argv, const char* flag, int fallback ) {
    const int idx = PHOENIX::CLIO::findInArgv( flag, argc, argv );
    if ( idx == -1 ) return fallback;
    int i = idx + 1;
    return (int)PHOENIX::CLIO::getNextInput( argv, argc, flag, i );
}

/**
 * @brief Backend named by `--backend`, else the compile-time default.
 * @param[in] argc [int] Number of entries in @p argv.
 * @param[in,out] argv [char**] Argument vector searched; not modified.
 * @return [std::string] Backend name from `--backend`, or the registry default when the flag is absent or empty.
 */
std::string resolveBackend( int argc, char** argv ) {
    std::string b = readString( argc, argv, "--backend" );
    if ( b.empty() ) b = PHOENIX::BackendRegistry::defaultBackend().name;
    return b;
}

/**
 * @brief Removes ANSI CSI escape sequences from @p s.
 * @param[in] s [const std::string&] Text that may contain ANSI escape sequences.
 * @return [std::string] Printable text, suitable for embedding in JSON.
 */
std::string stripAnsi( const std::string& s ) {
    std::string out;
    out.reserve( s.size() );
    for ( std::size_t i = 0; i < s.size(); ++i ) {
        if ( s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[' ) {
            i += 2;
            while ( i < s.size() && !( s[i] >= '@' && s[i] <= '~' ) ) ++i;
            continue;
        }
        out += s[i];
    }
    return out;
}

}

int listDevices( int argc, char** argv ) {
    const std::string backend = resolveBackend( argc, argv );
    if ( !PHOENIX::BackendRegistry::isAvailable( backend ) ) {
        std::cerr << "--list-devices: unknown or unavailable backend '" << backend
                  << "'. Available: " << PHOENIX::BackendRegistry::availableNames() << "\n";
        return 1;
    }

    const int  hint = readInt( argc, argv, "--gpu", 0 );
    bool as_json = false;
    {
        const int flag_idx = PHOENIX::CLIO::findInArgv( "--list-devices", argc, argv );
        const std::string format = flag_idx != -1 && flag_idx + 1 < argc && argv[flag_idx + 1] ? argv[flag_idx + 1] : "";
        as_json = format == "json";
    }

    const int  n        = PHOENIX::Compute::Device::count( backend );
    const int  selected = PHOENIX::Compute::Device::selected( backend, hint );

    if ( as_json ) {
        nlohmann::json arr = nlohmann::json::array();
        for ( int i = 0; i < n; ++i ) {
            const auto info = PHOENIX::Compute::Device::info( backend, i );
            arr.push_back( { { "index", i },
                             { "name", info.name },
                             { "description", info.description },
                             { "backend", backend },
                             { "selected", i == selected } } );
        }
        std::cout << arr.dump( 2 ) << "\n";
        return 0;
    }

    const auto* caps = PHOENIX::BackendRegistry::find( backend );
    std::cout << ( caps ? caps->display_name : backend.c_str() ) << " devices:\n";
    if ( n <= 0 ) {
        std::cout << "  (none available)\n";
    } else {
        for ( int i = 0; i < n; ++i ) {
            const auto info = PHOENIX::Compute::Device::info( backend, i );
            std::cout << "  " << i << " - " << info.name;
            if ( !info.description.empty() ) std::cout << " (" << info.description << ")";
            if ( i == selected ) std::cout << "  [selected]";
            std::cout << "\n";
        }
    }
    return 0;
}

int capabilitiesJson( int argc, char** argv ) {
    (void)argc;
    (void)argv;

    nlohmann::json out;
    nlohmann::json backends = nlohmann::json::array();
    for ( const auto& b : PHOENIX::BackendRegistry::all() ) {
        nlohmann::json precisions = nlohmann::json::array();
        if ( b.supports_fp16 ) precisions.push_back( "fp16" );
        if ( b.supports_fp32 ) precisions.push_back( "fp32" );
        if ( b.supports_fp64 ) precisions.push_back( "fp64" );

        nlohmann::json rng = nlohmann::json::array();
        for ( const char* e : b.rng_engines ) rng.push_back( e );

        backends.push_back( { { "name", b.name },
                              { "display_name", b.display_name },
                              { "precisions", precisions },
                              { "rng_engines", rng },
                              { "accent", stripAnsi( *b.accent_color ) } } );
    }
    out["backends"] = backends;

    nlohmann::json systems = nlohmann::json::array();
    for ( const std::string& s : PHOENIX::System::Builtin::names() ) systems.push_back( s );
    out["systems"] = systems;

    out["project_supports_none"] = true;

    std::cout << out.dump( 2 ) << "\n";
    return 0;
}

}

