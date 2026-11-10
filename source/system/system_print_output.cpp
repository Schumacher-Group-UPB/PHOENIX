/**
 * @file system_print_output.cpp
 * @brief The startup banner, the `--help` renderer and the run reports.
 */

#include <cctype>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "system/system_parameters.hpp"
#include "system/parameter_registry.hpp"
#include "solver/device_matrix_base.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/kernel_cost.hpp"
#include "misc/timeit.hpp"
#include "solver/iterator_info.hpp"
#include "system/definition/active_system.hpp"
#include "backend/backend.hpp"
#include "compute/device.hpp"
#include "omp.h"

#ifndef PHOENIX_VERSION
    /**
     * @brief TODO
     */
    #define PHOENIX_VERSION "unknown"
#endif

static char major_seperator = '='; ///< TODO
static char minor_seperator = '-'; ///< TODO
static char seperator = '.'; ///< TODO

/**
 * @brief Width available to a presentation block once the log gutter is taken out.
 * Deliberately a function rather than a cached constant, so a `--cli width` given
 * later still applies. Falls back to 40 once the terminal is no wider than the
 * gutter.
 * @return [size_t] TODO
 */
static size_t content_width() {
    const size_t full   = ( size_t )PHOENIX::print::width();
    const size_t gutter = PHOENIX::print::prefixWidth();
    return full > gutter ? full - gutter : 40;
}

/**
 * @brief Prints the version banner with its citation block.
 */
void print_name() {
    std::ostringstream os;

    os << PHOENIX::print::fillLine( content_width(), major_seperator ) << "\n";
    os << "\n";

    os << EscapeSequence::ORANGE << EscapeSequence::BOLD << PHOENIX::print::centerString( " _____    _     _    _____    _______   __   _   _____   _     _  ", content_width() ) << "\n";
    os << EscapeSequence::ORANGE << EscapeSequence::BOLD << PHOENIX::print::centerString( "|_____]   |_____|   |     |   |______   | \\  |     |      \\___/   ", content_width() ) << "\n";
    os << EscapeSequence::ORANGE << EscapeSequence::BOLD << PHOENIX::print::centerString( "|       . |     | . |_____| . |______ . |  \\_| . __|__ . _/   \\_ .", content_width() ) << "\n";
    os << "\n";

    std::stringstream ss;

    ss << EscapeSequence::RESET << EscapeSequence::UNDERLINE << EscapeSequence::BOLD << EscapeSequence::BLUE << "P" << EscapeSequence::GRAY << "aderborn " << EscapeSequence::BLUE << "H" << EscapeSequence::GRAY << "ighly " << EscapeSequence::BLUE << "O" << EscapeSequence::GRAY << "ptimized and " << EscapeSequence::BLUE << "E" << EscapeSequence::GRAY << "nergy efficient solver for two-dimensional" << EscapeSequence::RESET;
    os << PHOENIX::print::centerStringRaw( ss.str(), content_width(), "Paderborn Highly Optimized and Energy efficient solver for two-dimensional" ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << EscapeSequence::RESET << EscapeSequence::UNDERLINE << EscapeSequence::BLUE << "N" << EscapeSequence::GRAY << "onlinear Schroedinger equations with " << EscapeSequence::BLUE << "I" << EscapeSequence::GRAY << "ntegrated e" << EscapeSequence::BLUE << "X" << EscapeSequence::GRAY << "tensions" << EscapeSequence::RESET;
    os << PHOENIX::print::centerStringRaw( ss.str(), content_width(), "Nonlinear Schroedinger equations with Integrated Xtensions" ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << "Version: " << EscapeSequence::BOLD << EscapeSequence::BLUE << PHOENIX_VERSION << EscapeSequence::RESET;
    os << PHOENIX::print::centerStringRaw( ss.str(), content_width(), "Version: " + std::string( PHOENIX_VERSION ) ) << "\n";

    os << "\n" << PHOENIX::print::fillLine( content_width(), minor_seperator ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << "If you use this program, please cite the repository using: " << EscapeSequence::RESET;
    os << EscapeSequence::BOLD << EscapeSequence::GRAY << PHOENIX::print::centerStringRaw( ss.str(), content_width() ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << "Bauch, D., Schade, R., Wingenbach, J., and Schumacher, S.";
    os << EscapeSequence::ORANGE << PHOENIX::print::centerStringRaw( ss.str(), content_width() ) << EscapeSequence::RESET << "\n";
    ss.str( "" );
    ss.clear();
    ss << "PHOENIX: A High-Performance Solver for the Gross-Pitaevskii Equation [Computer software].";
    os << EscapeSequence::ORANGE << PHOENIX::print::centerStringRaw( ss.str(), content_width() ) << EscapeSequence::RESET << "\n";
    ss.str( "" );
    ss.clear();
    ss << "https://github.com/Schumacher-Group-UPB/PHOENIX";
    os << EscapeSequence::ORANGE << PHOENIX::print::centerStringRaw( ss.str(), content_width() ) << EscapeSequence::RESET << "\n";

    PHOENIX::print::print( os.str() );
}

namespace {

/**
 * @brief Canonical key followed by its aliases, dash-prefixed.
 * The registry stores aliases space-separated and without dashes; the prefix is
 * a single dash for one-letter flags and a double dash otherwise.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] TODO
 * @return [std::string] TODO
 */
std::string flagNames( const PHOENIX::ParameterDescriptor& d ) {
    std::string out = d.cli_key ? d.cli_key : "";
    if ( !d.aliases || !*d.aliases ) return out;
    const std::string prefix = d.is_flag || ( d.cli_key && d.cli_key[0] == '-' && d.cli_key[1] != '-' ) ? "-" : "--";
    std::string bare_key = out;
    while ( !bare_key.empty() && bare_key[0] == '-' ) bare_key.erase( bare_key.begin() );
    std::istringstream iss( d.aliases );
    std::string alias;
    while ( iss >> alias ) {
        if ( alias == bare_key ) continue;
        out += ", " + prefix + alias;
    }
    return out;
}

/**
 * @brief Text shown in the "Inputs" column: the explicit signature, else the type.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] TODO
 * @return [std::string] TODO
 */
std::string inputSignature( const PHOENIX::ParameterDescriptor& d ) {
    if ( d.arg_signature && *d.arg_signature ) return d.arg_signature;
    return PHOENIX::paramTypeName( d.type );
}

/**
 * @brief "Default is '<value><unit>'", or empty when there is no meaningful default.
 * The value comes from `default_fn`, else from the live getter, else from the
 * static `default_text`; a real is printed in scientific notation.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] TODO
 * @param[in,out] sys [PHOENIX::SystemParameters&] TODO
 * @return [std::string] TODO
 */
std::string defaultText( const PHOENIX::ParameterDescriptor& d, PHOENIX::SystemParameters& sys ) {
    std::string value;
    if ( d.default_fn ) {
        value = d.default_fn( sys );
    } else if ( d.get ) {
        const PHOENIX::ParamValue v = d.get( sys );
        if ( const auto* r = std::get_if<PHOENIX::Type::real>( &v ) ) {
            std::ostringstream oss;
            oss << std::scientific << std::setprecision( 6 ) << *r;
            value = oss.str();
        } else if ( const auto* b = std::get_if<bool>( &v ) ) {
            value = *b ? "true" : "false";
        } else {
            value = PHOENIX::paramValueToString( v );
        }
    } else if ( d.default_text ) {
        value = d.default_text;
    }
    if ( value.empty() ) return "";
    return "Default is '" + value + "'" + ( d.unit ? d.unit : "" );
}

/**
 * @brief Bare value of the default text, without the "Default is '...'" wrapper.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] TODO
 * @param[in,out] sys [PHOENIX::SystemParameters&] TODO
 * @return [std::string] TODO
 */
std::string defaultRawText( const PHOENIX::ParameterDescriptor& d, PHOENIX::SystemParameters& sys ) {
    std::string t = defaultText( d, sys );
    const std::string prefix = "Default is '";
    if ( t.rfind( prefix, 0 ) == 0 ) {
        t.erase( 0, prefix.size() );
        const std::size_t q = t.rfind( '\'' );
        if ( q != std::string::npos ) t.erase( q );
    }
    return t;
}

/**
 * @brief The runtime-edit annotations of one flag, each in parentheses.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] TODO
 * @return [std::string] TODO
 */
std::string flagNotes( const PHOENIX::ParameterDescriptor& d ) {
    std::string s;
    if ( d.requires_restart ) s += " (restart required)";
    if ( d.multi_value ) s += " (multi-value)";
    if ( d.gpu_only ) s += " (GPU builds only)";
    if ( d.cpu_only ) s += " (CPU builds only)";
    return s;
}

/**
 * @brief Splits @p s on newlines.
 * @param[in] s [const std::string&] TODO
 * @return [std::vector<std::string>] TODO
 */
std::vector<std::string> splitLines( const std::string& s ) {
    std::vector<std::string> out;
    std::string line;
    std::istringstream iss( s );
    while ( std::getline( iss, line ) ) out.push_back( line );
    return out;
}

/**
 * @brief One block per backend listing the devices it can see.
 * Shared by `--help` and the startup capability report, so the two answers cannot
 * drift apart. The marker comes from `Compute::Device::selected()`, which for
 * Vulkan does not always honour the requested index.
 * @param[in] device_hint [int] The run's `--gpu` index, used for the [selected] marker.
 * @return [std::string] TODO
 */
std::string backendDevicesText( int device_hint ) {
    std::ostringstream os;
    for ( const auto& b : PHOENIX::BackendRegistry::all() ) {
        const std::string& accent = *b.accent_color;
        const int n_devices = PHOENIX::Compute::Device::count( b.name );

        os << accent << EscapeSequence::BOLD << b.display_name << EscapeSequence::RESET;
        if ( n_devices <= 0 ) {
            os << " devices: none available\n";
            continue;
        }
        os << " devices:\n";

        const int selected = PHOENIX::Compute::Device::selected( b.name, device_hint );
        for ( int i = 0; i < n_devices; i++ ) {
            const auto info = PHOENIX::Compute::Device::info( b.name, i );
            os << "  " << accent << i << " - " << info.name << EscapeSequence::RESET
               << " (" << info.description << ")"
               << ( i == selected ? "  [selected]" : "" ) << "\n";
        }
    }
    return os.str();
}

/**
 * @brief Compact bound label for the Range line.
 * @param[in] v [double] TODO
 * @return [std::string] TODO
 */
std::string fmtBound( double v ) {
    std::ostringstream ss;
    ss << v;
    return ss.str();
}

/**
 * @brief Lower-case copy of @p s.
 * @param[in] s [std::string] TODO
 * @return [std::string] TODO
 */
std::string lowerCopy( std::string s ) {
    for ( char& c : s ) c = (char)std::tolower( (unsigned char)c );
    return s;
}

/**
 * @brief True when @p f contains a `*` or `?` wildcard.
 * @param[in] f [const std::string&] TODO
 * @return [bool] TODO
 */
bool looksLikeGlob( const std::string& f ) { return f.find_first_of( "*?" ) != std::string::npos; }

/**
 * @brief True when @p f names the section @p s, exactly or as a glob.
 * Matching is exact rather than a substring test, so the topic `time` does not
 * also pull in "Runtime & Modes".
 * @param[in] f [const std::string&] TODO
 * @param[in] s [PHOENIX::HelpSection] TODO
 * @return [bool] TODO
 */
bool sectionMatches( const std::string& f, PHOENIX::HelpSection s ) {
    const std::string key   = PHOENIX::helpSectionKey( s );
    const std::string title = PHOENIX::helpSectionTitle( s );
    if ( looksLikeGlob( f ) ) return PHOENIX::CLIO::globMatch( f, key ) || PHOENIX::CLIO::globMatch( f, title );
    const std::string lf = lowerCopy( f );
    return lf == lowerCopy( key ) || lf == lowerCopy( title );
}

/**
 * @brief Case-insensitive match: a glob filter is glob-matched, else a substring test.
 * @param[in] filter [const std::string&] TODO
 * @param[in] target [const std::string&] TODO
 * @return [bool] TODO
 */
bool textMatches( const std::string& filter, const std::string& target ) {
    if ( filter.empty() ) return false;
    if ( looksLikeGlob( filter ) ) return PHOENIX::CLIO::globMatch( filter, target );
    return lowerCopy( target ).find( lowerCopy( filter ) ) != std::string::npos;
}

/**
 * @brief True when @p filter names the key, the display name or an alias of @p d.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] TODO
 * @param[in] filter [const std::string&] TODO
 * @return [bool] TODO
 */
bool descriptorMatchesFilter( const PHOENIX::ParameterDescriptor& d, const std::string& filter ) {
    if ( d.cli_key ) {
        if ( textMatches( filter, d.cli_key ) ) return true;
        std::string bare = d.cli_key;
        while ( !bare.empty() && bare[0] == '-' ) bare.erase( bare.begin() );
        if ( textMatches( filter, bare ) ) return true;
    }
    if ( d.display_name && textMatches( filter, d.display_name ) ) return true;
    if ( d.aliases ) {
        std::istringstream iss( d.aliases );
        std::string a;
        while ( iss >> a )
            if ( textMatches( filter, a ) ) return true;
    }
    return false;
}

/**
 * @brief Renders tab-separated `keyword<TAB>description` rows as a two-column block.
 * @param[in,out] os [std::ostringstream&] TODO
 * @param[in] rows [const std::string&] TODO
 * @param[in] indent [size_t] TODO
 * @param[in] width [size_t] TODO
 */
void renderSubRows( std::ostringstream& os, const std::string& rows, size_t indent, size_t width ) {
    std::vector<std::pair<std::string, std::string>> parsed;
    size_t kw = 0;
    for ( const std::string& row : splitLines( rows ) ) {
        const auto tab = row.find( '\t' );
        if ( tab == std::string::npos ) continue;
        std::string k = row.substr( 0, tab );
        std::string v = row.substr( tab + 1 );
        kw = std::max( kw, PHOENIX::print::displayWidth( k ) );
        parsed.emplace_back( std::move( k ), std::move( v ) );
    }
    if ( parsed.empty() ) return;
    if ( kw > 22 ) kw = 22;
    const std::string pad_left( indent, ' ' );
    const size_t desc_col = indent + kw + 2;
    const size_t desc_w   = width > desc_col + 8 ? width - desc_col : 16;
    for ( auto& [k, v] : parsed ) {
        const size_t klen = PHOENIX::print::displayWidth( k );
        const std::string kpad( kw > klen ? kw - klen : 0, ' ' );
        const auto vlines = PHOENIX::print::wrapText( v, desc_w );
        if ( vlines.empty() ) { os << pad_left << k << "\n"; continue; }
        os << pad_left << k << kpad << "  " << vlines.front() << "\n";
        for ( size_t i = 1; i < vlines.size(); ++i )
            os << std::string( desc_col, ' ' ) << vlines[i] << "\n";
    }
}

/**
 * @brief Renders one flag as a self-contained block.
 * A signature that fits stays on the key line, otherwise it is wrapped onto its
 * own indented lines so the head never runs past the terminal.
 * @param[in,out] os [std::ostringstream&] TODO
 * @param[in] d [const PHOENIX::ParameterDescriptor&] TODO
 * @param[in,out] sys [PHOENIX::SystemParameters&] TODO
 * @param[in] verbose [bool] TODO
 * @param[in] width [size_t] Content width; the body is indented by four columns.
 */
void renderEntry( std::ostringstream& os, const PHOENIX::ParameterDescriptor& d,
                  PHOENIX::SystemParameters& sys, bool verbose, size_t width ) {
    const size_t indent = 4;
    const std::string pad( indent, ' ' );

    const std::string keys  = flagNames( d );
    std::string sig         = inputSignature( d );
    if ( sig == "no arguments" ) sig.clear();
    const std::string unit_suffix = ( d.unit && *d.unit ) ? "  [" + std::string( d.unit ) + "]" : "";
    const std::string notes = flagNotes( d );

    const std::string head = keys + ( sig.empty() ? "" : " " + sig ) + unit_suffix;
    if ( PHOENIX::print::displayWidth( head ) + PHOENIX::print::displayWidth( notes ) <= width ) {
        os << EscapeSequence::BOLD << head << EscapeSequence::RESET;
        if ( !notes.empty() ) os << EscapeSequence::GRAY << notes << EscapeSequence::RESET;
        os << "\n";
    } else {
        os << EscapeSequence::BOLD << keys << EscapeSequence::RESET;
        if ( !notes.empty() ) os << EscapeSequence::GRAY << notes << EscapeSequence::RESET;
        os << "\n";
        if ( !sig.empty() )
            for ( const std::string& line : PHOENIX::print::wrapText( sig + unit_suffix, width, pad ) )
                os << line << "\n";
    }

    const std::string body = ( verbose && d.details )
                                 ? d.details
                                 : ( d.tooltip ? d.tooltip : ( d.display_name ? d.display_name : "" ) );
    for ( const std::string& line :
          PHOENIX::print::wrapText( body, width > indent ? width - indent : 20, pad ) )
        os << line << "\n";

    const std::string def = defaultText( d, sys );
    if ( !def.empty() ) os << pad << EscapeSequence::GRAY << def << EscapeSequence::RESET << "\n";

    std::string range;
    if ( d.choices && *d.choices ) {
        range = "Choices: " + std::string( d.choices );
    } else if ( d.min || d.max ) {
        range = "Range: " + ( d.min ? fmtBound( *d.min ) : std::string( "-inf" ) ) + " .. " +
                ( d.max ? fmtBound( *d.max ) : std::string( "+inf" ) );
    }
    if ( !range.empty() ) os << pad << EscapeSequence::GRAY << range << EscapeSequence::RESET << "\n";

    if ( d.sub_rows ) renderSubRows( os, d.sub_rows, indent, width );

    if ( d.cli_key && std::string( d.cli_key ) == "--solver" ) {
        os << pad << "Available schemes:\n";
        const bool ssfm_ok = PHOENIX::System::activeDocument().hasSsfm();
        for ( auto& [key, info] : PHOENIX::IteratorInfoRegistry::registry() ) {
            if ( key == "SSFM" && !ssfm_ok ) continue;
            os << pad << "  " << key << ": " << info.description
               << ( info.is_adaptive ? " (adaptive)" : " (fixed)" ) << "\n";
        }
    }

    if ( d.cli_key && std::string( d.cli_key ) == "--envelope" ) {
        const auto& doc = PHOENIX::System::activeDocument();
        const std::vector<int> envs = doc.envelopeMatrices();
        if ( !envs.empty() ) {
            os << pad << "Declared slots: ";
            for ( size_t i = 0; i < envs.size(); ++i )
                os << ( i ? ", " : "" ) << doc.matrices[(std::size_t)envs[i]].name;
            os << "\n";
        }
    }

    if ( verbose && d.examples ) {
        for ( const std::string& ex : splitLines( d.examples ) )
            os << pad << EscapeSequence::GRAY << "Example: " << ex << EscapeSequence::RESET << "\n";
    }
}

/**
 * @brief Escapes @p in for use inside a JSON string literal.
 * @param[in] in [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string json_escape( const std::string& in ) {
    std::string out;
    out.reserve( in.size() + 8 );
    for ( const char c : in ) {
        switch ( c ) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if ( (unsigned char)c < 0x20 ) {
                    char buf[8];
                    std::snprintf( buf, sizeof( buf ), "\\u%04x", (unsigned char)c );
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}
/**
 * @brief @p in as a quoted JSON string.
 * @param[in] in [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string json_string( const std::string& in ) { return "\"" + json_escape( in ) + "\""; }
/**
 * @brief Splits a space-separated descriptor text into words.
 * @param[in] text [const char*] TODO
 * @return [std::vector<std::string>] TODO
 */
std::vector<std::string> split_words( const char* text ) {
    std::vector<std::string> out;
    if ( !text ) return out;
    std::istringstream iss( text );
    std::string word;
    while ( iss >> word ) out.push_back( word );
    return out;
}
/**
 * @brief Splits a newline-separated descriptor text into lines.
 * @param[in] text [const char*] TODO
 * @return [std::vector<std::string>] TODO
 */
std::vector<std::string> split_lines( const char* text ) {
    std::vector<std::string> out;
    if ( !text ) return out;
    std::istringstream iss( text );
    std::string line;
    while ( std::getline( iss, line ) ) out.push_back( line );
    return out;
}
/**
 * @brief JSON spelling of a parameter type.
 * @param[in] t [PHOENIX::ParamType] TODO
 * @return [const char*] TODO
 */
const char* param_type_name( PHOENIX::ParamType t ) {
    switch ( t ) {
        case PHOENIX::ParamType::Real:   return "real";
        case PHOENIX::ParamType::Int:    return "int";
        case PHOENIX::ParamType::Bool:   return "bool";
        case PHOENIX::ParamType::String: return "string";
    }
    return "string";
}

}

void PHOENIX::SystemParameters::printHelp( const HelpOptions& options ) {
    const bool verbose  = options.verbose;
    const bool markdown = options.markdown;
    const size_t width  = content_width();

    std::vector<const ParameterDescriptor*> entries;
    {
        std::set<std::string> seen;
        for ( const auto& d : ParameterRegistry::all() ) {
            if ( !d.cli_arg || !d.cli_key ) continue;
            if ( !seen.insert( d.cli_key ).second ) continue;
            entries.push_back( &d );
        }
    }

    const auto sectionTitle = []( HelpSection s ) -> std::string {
        if ( s == HelpSection::System ) return "System: " + System::activeDocument().name;
        return helpSectionTitle( s );
    };

    std::set<HelpSection> whole_sections;
    for ( const std::string& f : options.filters )
        for ( HelpSection s : helpSectionOrder() )
            if ( sectionMatches( f, s ) ) whole_sections.insert( s );

    {
        const auto& doc = PHOENIX::System::activeDocument();
        const std::string& source = PHOENIX::System::activeSystemSourceName();
        std::vector<std::string> names = { doc.name, source };
        if ( !source.empty() ) {
            const std::size_t slash = source.find_last_of( "/\\" );
            if ( slash != std::string::npos ) names.push_back( source.substr( slash + 1 ) );
            const std::size_t dot = source.find_last_of( '.' );
            if ( dot != std::string::npos && ( slash == std::string::npos || dot > slash ) )
                names.push_back( source.substr( 0, dot ) );
        }
        const auto namesSystem = [&]( const std::string& f ) {
            for ( const std::string& n : names ) {
                if ( n.empty() ) continue;
                if ( looksLikeGlob( f ) ) {
                    if ( PHOENIX::CLIO::globMatch( f, n ) ) return true;
                } else if ( lowerCopy( f ) == lowerCopy( n ) ) {
                    return true;
                }
            }
            return false;
        };
        for ( const std::string& f : options.filters )
            if ( namesSystem( f ) ) whole_sections.insert( HelpSection::System );
    }

    const bool filtered = !options.filters.empty();
    const auto entrySelected = [&]( const ParameterDescriptor& d ) {
        if ( !filtered ) return true;
        if ( whole_sections.count( helpSectionOf( d ) ) ) return true;
        for ( const std::string& f : options.filters )
            if ( descriptorMatchesFilter( d, f ) ) return true;
        return false;
    };

    if ( options.json ) {
        std::ostringstream os;
        os << "{\n  \"schema\": 1,\n";
        os << "  \"usage\": " << json_string( "PHOENIX --system <name> [<param> <value> ...] [--time <END> [step <DT>] [at <T> step <DT>] ...] [--solver ...] [--output <WHAT> <params>]... [--path <dir>]" ) << ",\n";
        os << "  \"topics\": [";
        {
            bool first = true;
            for ( HelpSection s : helpSectionOrder() ) {
                if ( !first ) os << ", ";
                os << json_string( helpSectionKey( s ) );
                first = false;
            }
        }
        os << "],\n  \"parameters\": [\n";
        bool first_param = true;
        for ( const auto* d : entries ) {
            if ( !entrySelected( *d ) ) continue;
            if ( !first_param ) os << ",\n";
            first_param = false;
            os << "    {\n";
            os << "      \"key\": " << json_string( d->cli_key ? d->cli_key : "" ) << ",\n";
            os << "      \"display_name\": " << json_string( d->display_name ? d->display_name : "" ) << ",\n";
            os << "      \"section\": " << json_string( helpSectionKey( helpSectionOf( *d ) ) ) << ",\n";
            os << "      \"signature\": " << json_string( inputSignature( *d ) ) << ",\n";
            os << "      \"type\": " << json_string( param_type_name( d->type ) ) << ",\n";
            os << "      \"unit\": " << json_string( d->unit ? d->unit : "" ) << ",\n";
            os << "      \"default\": " << json_string( defaultRawText( *d, *this ) ) << ",\n";
            os << "      \"repeat\": " << json_string( d->multi_value ? "multi" : "single" ) << ",\n";
            os << "      \"runtime_updatable\": " << ( d->runtime_updatable ? "true" : "false" ) << ",\n";
            os << "      \"requires_restart\": " << ( d->requires_restart ? "true" : "false" ) << ",\n";
            os << "      \"structural\": " << ( d->structural ? "true" : "false" ) << ",\n";
            os << "      \"launch_directive\": " << ( d->launch_directive ? "true" : "false" ) << ",\n";
            os << "      \"aliases\": [";
            {
                const auto aliases = split_words( d->aliases );
                bool first = true;
                for ( const auto& a : aliases ) {
                    if ( !first ) os << ", ";
                    const std::string full = ( a.rfind( "--", 0 ) == 0 || a.rfind( "-", 0 ) == 0 ) ? a : "--" + a;
                    os << json_string( full );
                    first = false;
                }
            }
            os << "],\n";
            os << "      \"choices\": [";
            {
                const auto choices = split_words( d->choices );
                bool first = true;
                for ( const auto& c : choices ) {
                    if ( !first ) os << ", ";
                    os << json_string( c );
                    first = false;
                }
            }
            os << "],\n";
            os << "      \"min\": ";
            if ( d->min ) os << *d->min; else os << "null";
            os << ",\n      \"max\": ";
            if ( d->max ) os << *d->max; else os << "null";
            os << ",\n";
            os << "      \"description\": " << json_string( d->tooltip ? d->tooltip : ( d->display_name ? d->display_name : "" ) ) << ",\n";
            os << "      \"details\": " << json_string( d->details ? d->details : "" ) << ",\n";
            os << "      \"examples\": [";
            {
                const auto examples = split_lines( d->examples );
                bool first = true;
                for ( const auto& e : examples ) {
                    if ( !first ) os << ", ";
                    os << json_string( e );
                    first = false;
                }
            }
            os << "]\n    }";
        }
        os << "\n  ],\n";
        os << "  \"deprecated\": [\n";
        const std::pair<const char*, const char*> deprecated[] = {
            { "--tmax",              "--time <END>" },
            { "--tend",              "--time <END>" },
            { "--tstep",             "--time ... step <DT>" },
            { "--dt",                "--time ... step <DT>" },
            { "--dt-adaptive",       "--time at <T> step <DT>" },
            { "--tstep-adaptive",    "--time at <T> step <DT>" },
            { "--timeline-offset",   "--timeline <FILE> offset <OFFSET>" },
            { "--historyMatrix",     "--output matrices ..." },
            { "--hM / --hm",         "--output matrices ..." },
            { "--outputFileType",    "--output type <npy|ash|txt>" },
            { "--of",                "--output type <npy|ash|txt>" },
            { "--fileoutPrecision",  "--output precision <int>" },
            { "--output every X WHAT", "--output WHAT every X" },
            { "noDivide",            "omit it (peak amplitude is now the default); use `normalize` for the old division" },
            { "pol",                 "omit it; the envelope slot name selects the component" }
        };
        bool first_dep = true;
        for ( const auto& [old_key, replacement] : deprecated ) {
            if ( !first_dep ) os << ",\n";
            first_dep = false;
            os << "    { \"key\": " << json_string( old_key )
               << ", \"replacement\": " << json_string( replacement ) << " }";
        }
        os << "\n  ]\n}\n";
        PHOENIX::print::raw( os.str() );
        return;
    }

    if ( markdown ) {
        std::ostringstream os;
        os << "# PHOENIX command line reference\n\n";
        os << "Generated from `ParameterRegistry` (include/system/parameter_registry.hpp).\n\n";
        os << "> Deprecated: `--tmax`/`--tstep`/`--dt-adaptive` -> `--time`; "
              "`--timeline-offset` -> `--timeline ... offset`; `--historyMatrix` -> "
              "`--output matrices`; `--outputFileType`/`--fileoutPrecision` -> "
              "`--output type`/`--output precision`; envelope `noDivide` -> omit "
              "(peak is default) or `normalize`.\n\n";
        bool any = false;
        for ( HelpSection sec : helpSectionOrder() ) {
            std::vector<const ParameterDescriptor*> rows;
            for ( const auto* d : entries )
                if ( helpSectionOf( *d ) == sec && entrySelected( *d ) ) rows.push_back( d );
            if ( rows.empty() ) continue;
            any = true;
            os << "\n## " << sectionTitle( sec ) << "\n\n";
            os << "| Option | Inputs | Description | Default |\n|---|---|---|---|\n";
            for ( const auto* d : rows ) {
                std::string desc = d->tooltip ? d->tooltip : ( d->display_name ? d->display_name : "" );
                desc += flagNotes( *d );
                for ( auto& c : desc )
                    if ( c == '|' ) c = '/';
                const std::string def = defaultText( *d, *this );
                os << "| `" << flagNames( *d ) << "` | `" << inputSignature( *d ) << "` | " << desc << " | "
                   << ( def.empty() ? "" : def ) << " |\n";
            }
        }
        if ( !any && filtered ) os << "\n_No options matched._\n";
        os << "\n";
        PHOENIX::print::raw( os.str() );
        return;
    }

    print_name();

    std::ostringstream os;
    os << PHOENIX::print::fillLine( width, major_seperator ) << "\n";

    if ( !verbose )
        os << "Pass " << EscapeSequence::BOLD << "--help verbose" << EscapeSequence::RESET
           << " (or -hv) for long descriptions and examples, " << EscapeSequence::BOLD << "--help markdown"
           << EscapeSequence::RESET << " (or -mk) for a Markdown table, or " << EscapeSequence::BOLD
           << "--help json" << EscapeSequence::RESET << " for a machine-readable registry.\n";

    os << EscapeSequence::BOLD << "USAGE" << EscapeSequence::RESET
       << "  PHOENIX --system <name> [<param> <value> ...] [options]\n";
    os << "         [--time <END> [step <DT>] [at <T> step <DT>] ...]\n";
    os << "         [--solver <scheme> [fused|auto] [adaptive [tol T] [min dt] [max dt]] ...]\n";
    os << "         [--output <WHAT> <params...>]...   (repeatable; see --help output)\n";
    os << "         [--path <dir>]\n";
    os << "         e.g. --time 1000 step 0.01 --output all every 1ps exactly\n";
    os << "Filter this reference with " << EscapeSequence::BOLD << "--help <topic>" << EscapeSequence::RESET
       << ", e.g. " << EscapeSequence::BOLD << "--help solver" << EscapeSequence::RESET << " or "
       << EscapeSequence::BOLD << "--help output envelope" << EscapeSequence::RESET << ".\n";
    os << "Topics: ";
    {
        bool first = true;
        for ( HelpSection s : helpSectionOrder() ) {
            if ( !first ) os << ", ";
            os << helpSectionKey( s );
            first = false;
        }
        os << ".\n";
    }
    os << "Deprecated: --tmax/--tstep/--dt-adaptive -> --time; --timeline-offset -> --timeline ... offset; "
          "--historyMatrix -> --output matrices; --outputFileType/--fileoutPrecision -> --output type/precision; "
          "envelope noDivide -> omit (peak is default) or use normalize.\n";
    os << PHOENIX::print::fillLine( width, major_seperator ) << "\n";

    bool printed_any = false;
    for ( HelpSection sec : helpSectionOrder() ) {
        std::vector<const ParameterDescriptor*> rows;
        for ( const auto* d : entries )
            if ( helpSectionOf( *d ) == sec && entrySelected( *d ) ) rows.push_back( d );
        if ( rows.empty() ) continue;
        printed_any = true;

        os << "\n" << EscapeSequence::ORANGE << EscapeSequence::BOLD << sectionTitle( sec )
           << EscapeSequence::RESET << "\n";
        os << PHOENIX::print::fillLine( width, minor_seperator ) << "\n\n";
        for ( size_t i = 0; i < rows.size(); ++i ) {
            renderEntry( os, *rows[i], *this, verbose, width );
            if ( i + 1 < rows.size() ) os << "\n";
        }
    }

    if ( !printed_any ) {
        os << "\n" << EscapeSequence::YELLOW << "No options matched: ";
        for ( const std::string& f : options.filters ) os << "'" << f << "' ";
        os << EscapeSequence::RESET << "\nUse --help with no topic to list everything.\n";
    }

    os << "\n" << PHOENIX::print::fillLine( width, minor_seperator ) << "\n";
    os << EscapeSequence::ORANGE << EscapeSequence::BOLD << "Available compute devices" << EscapeSequence::RESET
       << "  (select with --backend <name> --gpu <index>)\n";
    os << backendDevicesText( cuda_device );

    os << PHOENIX::print::fillLine( width, major_seperator ) << "\n";
    PHOENIX::print::print( os.str() );
}

void PHOENIX::SystemParameters::printCapabilities() {
    const size_t L1 = std::min<size_t>( 0.3 * content_width() - 1, 50 );
    const size_t L2 = std::min<size_t>( 0.3 * content_width() - 1, 50 );
    const size_t L3 = content_width() - 15 - L2 - L1;

    std::ostringstream os;
    os << PHOENIX::print::fillLine( content_width(), minor_seperator ) << "\n";
    os << "Backend Capabilities:\n";
    for ( const auto& b : PHOENIX::BackendRegistry::all() ) {
        const bool active = ( backend == b.name );
        os << PHOENIX::print::unifyLength( b.name, PHOENIX::BackendRegistry::precisionString( b ),
                                           std::string( b.display_name ) + ( active ? " (active)" : "" ),
                                           L1, L2, L3 )
           << "\n";
    }

    os << backendDevicesText( cuda_device );

    for ( const auto& b : PHOENIX::BackendRegistry::all() )
        os << b.display_name << " RNG engines: " << PHOENIX::BackendRegistry::rngEngineNames( b.name ) << "\n";
    os << PHOENIX::print::fillLine( content_width(), minor_seperator ) << "\n";
    PHOENIX::print::print( os.str() );
}

void PHOENIX::SystemParameters::printSummary( std::map<std::string, std::vector<double>> timeit_times, std::map<std::string, double> timeit_times_total ) {
    print_name();
    const int l = 35;

    std::ostringstream os;

    os << EscapeSequence::BOLD << PHOENIX::print::fillLine( content_width(), major_seperator ) << EscapeSequence::RESET << "\n";
    os << EscapeSequence::BOLD << PHOENIX::print::centerString( " Parameters ", content_width(), '-' ) << EscapeSequence::RESET << "\n";

    os << PHOENIX::print::unifyLength( "Grid Configuration", "---", "---", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "N", std::to_string( p.N_c ) + ", " + std::to_string( p.N_r ), "", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "N^2", std::to_string( p.N_c * p.N_r ), "", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "Subgrids", std::to_string( p.subgrids_columns ) + ", " + std::to_string( p.subgrids_rows ), "", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "Total Subgrids", std::to_string( p.subgrids_columns * p.subgrids_rows ), "", l, l, l, " " ) << "\n";

    const double subgrid_overhead = ( ( p.subgrid_N_r + 2.0 * p.halo_size ) * ( p.subgrid_N_c + 2 * p.halo_size ) * ( p.subgrids_columns * p.subgrids_rows ) / ( p.N_r * p.N_c ) - 1.0 ) * 100.0;
    os << PHOENIX::print::unifyLength( "Subgrid Overhead", std::to_string( subgrid_overhead ), "%", l, l, l, " " ) << "\n";

    os << PHOENIX::print::unifyLength( "Lx", PHOENIX::CLIO::to_str( p.L_x ), "mum", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "Ly", PHOENIX::CLIO::to_str( p.L_y ), "mum", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "dx", PHOENIX::CLIO::to_str( p.dx ), "mum", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "dy", PHOENIX::CLIO::to_str( p.dx ), "mum", l, l, l, " " ) << "\n";

    os << PHOENIX::print::unifyLength( "System Configuration", "---", "---", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "tmax", PHOENIX::CLIO::to_str( t_max ), "ps", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "dt", PHOENIX::CLIO::to_str( p.dt ), "ps", l, l, l, " " ) << "\n";
    for ( const PHOENIX::System::ParameterDecl& d : PHOENIX::System::activeDocument().params ) {
        if ( !hasSystemValue( d.name ) ) continue;
        const ParamValue v = systemValue( d.name );
        std::string text;
        if ( const auto* r = std::get_if<Type::real>( &v ) ) text = PHOENIX::CLIO::to_str( *r );
        else if ( const auto* i = std::get_if<int>( &v ) ) text = std::to_string( *i );
        else if ( const auto* b = std::get_if<bool>( &v ) ) text = *b ? "true" : "false";
        else if ( const auto* s = std::get_if<std::string>( &v ) ) text = *s;
        else if ( const auto* c = std::get_if<Type::complex>( &v ) )
            text = "(" + PHOENIX::CLIO::to_str( c->real() ) + ", " + PHOENIX::CLIO::to_str( c->imag() ) + ")";
        os << PHOENIX::print::unifyLength( d.name, text, d.unit, l, l, l, " " ) << "\n";
    }

    os << "Boundary Condition: " << formatBoundarySpec( p.boundary_x ) << " (x), "
       << formatBoundarySpec( p.boundary_y ) << " (y)\n";

    os << PHOENIX::print::centerString( " Envelope Functions ", content_width(), '-' ) << "\n";
    for ( const System::EnvelopeSlot& s : envelope_registry.slots() ) {
        if ( !s.envelope || s.envelope->size() == 0 ) continue;
        os << s.name << " Envelopes:\n" << s.envelope->toString();
    }

    os << EscapeSequence::BOLD << PHOENIX::print::centerString( " Runtime Statistics ", content_width(), '-' ) << EscapeSequence::RESET << "\n";
    const double total      = PHOENIX::TimeIt::wallElapsed();
    const double prep       = PHOENIX::TimeIt::preparationSeconds();
    const double steady_sim = p.t - PHOENIX::TimeIt::wallStartSim();
    const double steady_iter = double( iteration ) - double( PHOENIX::TimeIt::wallStartIter() );
    os << "Preparation: " << prep << " s\n";
    os << "Total Runtime: " << total << " s";
    if ( total > 0.0 && steady_sim > 0.0 )
        os << " --> " << ( total / steady_sim * 1E3 ) << " ms/ps --> " << ( steady_sim / total ) << " ps/s";
    if ( total > 0.0 && steady_iter > 0.0 )
        os << " --> " << ( total / steady_iter ) * 1e6 << " mus/it";
    os << "\n";

    os << EscapeSequence::BOLD << PHOENIX::print::centerString( " Infos ", content_width(), '-' ) << EscapeSequence::RESET << "\n";
    auto available_iterators = PHOENIX::IteratorInfoRegistry::registry();
    os << "Calculations done using the '" << iterator << " - " << available_iterators.at( iterator ).description << "' solver\n";
    if ( use_adaptive_timestep ) {
        os << " = Tolerance used: " << tolerance << "\n";
        os << " = dt_max used: " << dt_max << "\n";
        os << " = dt_min used: " << dt_min << "\n";
    } else {
        os << " = Fixed timestep used: " << p.dt << "\n";
    }

    os << "Calculated until t = " << p.t << "ps\n";
    if ( fftScheduled() )
        os << "Applying FFT every " << formatCadence( fft_cadence )
           << ( fft_cadence.once ? " (once, then disabled)" : "" ) << "\n";
    os << "Output variables and plots every " << formatCadence( output_schedule.global )
       << ( output_schedule.global.exact ? " exactly" : "" ) << "\n";
    for ( int c = 0; c < kOutputChannelCount; ++c ) {
        const auto ch = static_cast<OutputChannel>( c );
        if ( output_schedule.isOverridden( ch ) ) {
            const Cadence& cad = output_schedule.effective( ch );
            os << "  " << outputChannelName( ch ) << " channel every "
               << formatCadence( cad ) << ( cad.exact ? " exactly" : "" ) << "\n";
        }
    }
    os << "Total allocated space for Device Matrices: " << DeviceMatrixBase::global_total_device_mb_max << " MB.\n";
    os << "Total allocated space for Host Matrices: " << DeviceMatrixBase::global_total_host_mb_max << " MB.\n";
    os << "Random Seed: " << random_seed << "\n";
    os << "RNG Engine: " << rng_engine << "\n";

    os << "Device kernels run with " << EscapeSequence::UNDERLINE << EscapeSequence::BLUE
       << DSL::precisionCeilingName( precision ) << EscapeSequence::RESET << " precision.\n";

    PHOENIX::print::result( os.str() );
    os.str( "" );
    os.clear();

    const auto* caps = PHOENIX::BackendRegistry::find( backend );
    const auto& accent = *( caps ? caps->accent_color : &EscapeSequence::GREEN );
    const int device_index = PHOENIX::Compute::Device::selected( backend, cuda_device );
    const auto device_info = PHOENIX::Compute::Device::info( backend, device_index );

    os << "Device Used: " << accent << EscapeSequence::BOLD << device_info.name
       << EscapeSequence::RESET << "\n";
    for ( const auto& [label, value] : device_info.details )
        os << "  " << label << ": " << value << "\n";

    const double measured_gbs = PHOENIX::KernelCostStore::peakBandwidthGBs();
    if ( measured_gbs > 0.0 ) {
        const char* basis = benchmark.peak_gbs > 0.0 ? "datasheet/override" : "measured copy";
        os << "  Memory bandwidth (" << basis << ", basis for benchmark %peak): "
           << std::fixed << std::setprecision( 1 ) << measured_gbs << " GB/s\n";
    }

    PHOENIX::print::print( os.str() );

    PHOENIX::print::result(
        EscapeSequence::BOLD + PHOENIX::print::fillLine( content_width(), '=' ) + EscapeSequence::RESET + "\n" );
}

void PHOENIX::SystemParameters::printCMD( double complete_duration, double complete_iterations, double t_start ) {
    print::Stats stats;
    stats.t            = p.t;
    stats.t_max        = t_max;
    stats.runtime_s    = complete_duration;
    stats.iterations   = complete_iterations;
    stats.dt           = p.dt;
    const double steady_sim_elapsed = p.t - t_start;
    stats.remaining_s  = steady_sim_elapsed > 0.0 ? complete_duration * ( t_max - p.t ) / steady_sim_elapsed : 0.0;
    stats.it_per_s     = complete_duration > 0.0 ? complete_iterations / complete_duration : 0.0;
    stats.ms_per_iter  = complete_iterations > 0.0 ? complete_duration / complete_iterations * 1e3 : 0.0;
    stats.memory_mb    = (double)DeviceMatrixBase::global_total_device_mb_max;
    stats.iterator     = iterator;
    {
        const std::size_t ncomp = System::activeDocument().stateMatrices().size();
        stats.system = ( ncomp > 1 ? std::to_string( ncomp ) + "-component" : "Scalar" )
                     + ( evaluateStochastic() ? " +stoch" : "" );
    }
    stats.precision    = DSL::precisionCeilingName( precision );
    stats.backend      = backend;
    stats.grid         = std::to_string( p.N_c ) + "x" + std::to_string( p.N_r );
    print::progress( stats );
}

void PHOENIX::SystemParameters::finishCMD() {
    print::endcli();
}
