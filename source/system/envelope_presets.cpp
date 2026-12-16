/**
 * @file envelope_presets.cpp
 * @brief Envelope preset files in the workspace folder.
 */

#include "system/envelope_presets.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <system_error>

#include "system/envelope_runstring.hpp"

namespace PHOENIX::EnvelopePresets {

namespace {

/**
 * @brief Path of the file that stores preset @p name.
 * @param[in] workspace [const std::filesystem::path&] Workspace folder.
 * @param[in] name [const std::string&] Preset name.
 * @return [std::filesystem::path] `<workspace>/presets/envelopes/<name>.env`.
 */
std::filesystem::path presetFile( const std::filesystem::path& workspace, const std::string& name ) {
    return directory( workspace ) / ( name + ".env" );
}


/**
 * @brief True for the Windows reserved device names (CON, PRN, AUX, NUL, COM1-9, LPT1-9), also with an extension.
 * @param[in] name [const std::string&] Candidate file name.
 * @return [bool] true when the part before the first dot, ignoring case, is a reserved device name.
 */
bool isReservedDeviceName( const std::string& name ) {
    std::string stem = name.substr( 0, name.find( '.' ) );
    while ( !stem.empty() && stem.back() == ' ' ) stem.pop_back();
    for ( char& c : stem ) c = static_cast<char>( std::toupper( static_cast<unsigned char>( c ) ) );
    if ( stem == "CON" || stem == "PRN" || stem == "AUX" || stem == "NUL" ) return true;
    return stem.size() == 4 && ( stem.compare( 0, 3, "COM" ) == 0 || stem.compare( 0, 3, "LPT" ) == 0 ) && stem[3] >= '1' && stem[3] <= '9';
}

}

std::filesystem::path directory( const std::filesystem::path& workspace ) {
    return workspace / "presets" / "envelopes";
}

bool validName( const std::string& name, std::string& error ) {
    if ( name.empty() || name.size() > 64 ) {
        error = "A preset name has 1 to 64 characters.";
        return false;
    }
    if ( name.front() == '.' ) {
        error = "A preset name cannot start with a dot.";
        return false;
    }
    if ( name.back() == '.' || name.back() == ' ' ) {
        error = "A preset name cannot end with a dot or a space.";
        return false;
    }
    if ( isReservedDeviceName( name ) ) {
        error = "'" + name + "' is a reserved system name; choose another preset name.";
        return false;
    }
    for ( const char c : name ) {
        if ( !( std::isalnum( static_cast<unsigned char>( c ) ) || c == '_' || c == '-' || c == '.' || c == ' ' ) ) {
            error = std::string( "A preset name may only contain letters, digits, '_', '-', '.' and spaces (found '" ) + c + "').";
            return false;
        }
    }
    return true;
}

std::vector<std::string> list( const std::filesystem::path& workspace ) {
    std::vector<std::string> names;
    std::error_code ec;
    for ( const auto& entry : std::filesystem::directory_iterator( directory( workspace ), ec ) ) {
        if ( entry.is_regular_file() && entry.path().extension() == ".env" )
            names.push_back( entry.path().stem().string() );
    }
    std::sort( names.begin(), names.end() );
    return names;
}

bool save( const std::filesystem::path& workspace, const std::string& name, const Envelope& envelope,
           const std::vector<std::string>& slots, std::string& error ) {
    if ( !validName( name, error ) ) return false;
    if ( slots.empty() ) {
        error = "A preset needs at least one slot name.";
        return false;
    }
    const std::string text = EnvelopeText::clause( envelope, slots );
    if ( text.empty() ) {
        error = "The envelope is empty; there is nothing to save.";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories( directory( workspace ), ec );
    if ( ec ) {
        error = "Cannot create '" + directory( workspace ).string() + "': " + ec.message();
        return false;
    }
    std::ofstream file( presetFile( workspace, name ), std::ios::binary | std::ios::trunc );
    if ( !file ) {
        error = "Cannot write '" + presetFile( workspace, name ).string() + "'.";
        return false;
    }
    file << "# PHOENIX envelope preset\n" << text;
    file.close();
    if ( !file ) {
        error = "Writing '" + presetFile( workspace, name ).string() + "' failed.";
        return false;
    }
    return true;
}

bool load( const std::filesystem::path& workspace, const std::string& name, Envelope& out,
           std::vector<std::string>& slots, std::string& error ) {
    if ( !validName( name, error ) ) return false;
    const std::filesystem::path path = presetFile( workspace, name );
    std::ifstream file( path, std::ios::binary );
    if ( !file ) {
        error = "No preset '" + name + "' in '" + directory( workspace ).string() + "'.";
        return false;
    }
    std::stringstream text;
    text << file.rdbuf();
    std::string reason;
    if ( !EnvelopeText::parseClause( text.str(), slots, out, reason ) ) {
        error = "Preset '" + name + "' is invalid: " + reason + ".";
        return false;
    }
    return true;
}

bool remove( const std::filesystem::path& workspace, const std::string& name, std::string& error ) {
    if ( !validName( name, error ) ) return false;
    std::error_code ec;
    const bool removed = std::filesystem::remove( presetFile( workspace, name ), ec );
    if ( ec ) {
        error = "Cannot delete preset '" + name + "': " + ec.message();
        return false;
    }
    if ( !removed ) {
        error = "No preset '" + name + "' to delete.";
        return false;
    }
    return true;
}

}
