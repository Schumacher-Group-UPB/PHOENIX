/**
 * @file system_print_output.cpp
 * @brief The startup banner, the `--help` renderer and the run reports.
 */

#include <cctype>
#include <cmath>
#include <functional>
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
#include "misc/string_util.hpp"
#include "system/cli_clause_helpers.hpp"

#ifndef PHOENIX_VERSION
    /**
     * @brief Version string of the build; defaults to "unknown" when not supplied by the build.
     */
    #define PHOENIX_VERSION "unknown"
#endif

static char major_seperator = '='; ///< Rule character for major section dividers.
static char minor_seperator = '-'; ///< Rule character for minor section dividers.
static char seperator = '.'; ///< Rule character for item separators.

/**
 * @brief Width available to a presentation block once the log gutter is taken out.
 * Deliberately a function rather than a cached constant, so a `--cli width` given
 * later still applies. Falls back to 40 once the terminal is no wider than the
 * gutter.
 * @return [size_t] Columns available to a block: the terminal width minus the gutter, or 40 when the terminal is no wider than the gutter.
 */
static size_t content_width() {
    const size_t full   = ( size_t )PHOENIX::print::width();
    const size_t gutter = PHOENIX::print::prefixWidth();
    return full > gutter ? full - gutter : 40;
}

/**
 * @brief Prints the version banner with its citation block.
 * @param[in] gutter [bool] True to print through the log gutter (run reports); false to write the banner verbatim at the full terminal width (`--help`).
 */
void print_name( bool gutter = true ) {
    const size_t width = gutter ? content_width() : ( size_t )PHOENIX::print::width();
    std::ostringstream os;

    os << PHOENIX::print::fillLine( width, major_seperator ) << "\n";
    os << "\n";

    os << EscapeSequence::ORANGE << EscapeSequence::BOLD << PHOENIX::print::centerString( " _____    _     _    _____    _______   __   _   _____   _     _  ", width ) << "\n";
    os << EscapeSequence::ORANGE << EscapeSequence::BOLD << PHOENIX::print::centerString( "|_____]   |_____|   |     |   |______   | \\  |     |      \\___/   ", width ) << "\n";
    os << EscapeSequence::ORANGE << EscapeSequence::BOLD << PHOENIX::print::centerString( "|       . |     | . |_____| . |______ . |  \\_| . __|__ . _/   \\_ .", width ) << "\n";
    os << "\n";

    std::stringstream ss;

    ss << EscapeSequence::RESET << EscapeSequence::UNDERLINE << EscapeSequence::BOLD << EscapeSequence::BLUE << "P" << EscapeSequence::GRAY << "aderborn " << EscapeSequence::BLUE << "H" << EscapeSequence::GRAY << "ighly " << EscapeSequence::BLUE << "O" << EscapeSequence::GRAY << "ptimized and " << EscapeSequence::BLUE << "E" << EscapeSequence::GRAY << "nergy efficient solver for two-dimensional" << EscapeSequence::RESET;
    os << PHOENIX::print::centerStringRaw( ss.str(), width, "Paderborn Highly Optimized and Energy efficient solver for two-dimensional" ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << EscapeSequence::RESET << EscapeSequence::UNDERLINE << EscapeSequence::BLUE << "N" << EscapeSequence::GRAY << "onlinear Schroedinger equations with " << EscapeSequence::BLUE << "I" << EscapeSequence::GRAY << "ntegrated e" << EscapeSequence::BLUE << "X" << EscapeSequence::GRAY << "tensions" << EscapeSequence::RESET;
    os << PHOENIX::print::centerStringRaw( ss.str(), width, "Nonlinear Schroedinger equations with Integrated Xtensions" ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << "Version: " << EscapeSequence::BOLD << EscapeSequence::BLUE << PHOENIX_VERSION << EscapeSequence::RESET;
    os << PHOENIX::print::centerStringRaw( ss.str(), width, "Version: " + std::string( PHOENIX_VERSION ) ) << "\n";

    os << "\n" << PHOENIX::print::fillLine( width, minor_seperator ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << "If you use this program, please cite the repository using: " << EscapeSequence::RESET;
    os << EscapeSequence::BOLD << EscapeSequence::GRAY << PHOENIX::print::centerStringRaw( ss.str(), width ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << "Bauch, D., Schade, R., Wingenbach, J., and Schumacher, S.";
    os << EscapeSequence::ORANGE << PHOENIX::print::centerStringRaw( ss.str(), width ) << EscapeSequence::RESET << "\n";
    ss.str( "" );
    ss.clear();
    ss << "PHOENIX: A High-Performance Solver for the Gross-Pitaevskii Equation [Computer software].";
    os << EscapeSequence::ORANGE << PHOENIX::print::centerStringRaw( ss.str(), width ) << EscapeSequence::RESET << "\n";
    ss.str( "" );
    ss.clear();
    ss << "https://github.com/Schumacher-Group-UPB/PHOENIX";
    os << EscapeSequence::ORANGE << PHOENIX::print::centerStringRaw( ss.str(), width ) << EscapeSequence::RESET << "\n";

    if ( gutter ) PHOENIX::print::print( os.str() );
    else PHOENIX::print::raw( os.str() );
}

namespace {

/**
 * @brief The dash-prefixed alias spellings of a descriptor.
 * The registry stores aliases space-separated and without dashes; the prefix is
 * a single dash for one-letter flags and a double dash otherwise.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor from the registry.
 * @return [std::vector<std::string>] Alias flags such as `-c`, without the canonical key.
 */
std::vector<std::string> aliasFlags( const PHOENIX::ParameterDescriptor& d ) {
    std::vector<std::string> out;
    if ( !d.aliases || !*d.aliases ) return out;
    const std::string prefix = d.is_flag || ( d.cli_key && d.cli_key[0] == '-' && d.cli_key[1] != '-' ) ? "-" : "--";
    std::string bare_key = d.cli_key ? d.cli_key : "";
    while ( !bare_key.empty() && bare_key[0] == '-' ) bare_key.erase( bare_key.begin() );
    std::istringstream iss( d.aliases );
    std::string alias;
    while ( iss >> alias )
        if ( alias != bare_key ) out.push_back( prefix + alias );
    return out;
}

/**
 * @brief Canonical key followed by its aliases, dash-prefixed.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor from the registry.
 * @return [std::string] Key followed by ", " separated alias flags, e.g. "--cli, -c".
 */
std::string flagNames( const PHOENIX::ParameterDescriptor& d ) {
    std::string out = d.cli_key ? d.cli_key : "";
    for ( const std::string& a : aliasFlags( d ) ) out += ", " + a;
    return out;
}

/**
 * @brief Text shown in the "Inputs" column: the explicit signature, else the type.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor from the registry.
 * @return [std::string] The explicit `arg_signature`, else the parameter type name.
 */
std::string inputSignature( const PHOENIX::ParameterDescriptor& d ) {
    if ( d.arg_signature && *d.arg_signature ) return d.arg_signature;
    return PHOENIX::paramTypeName( d.type );
}

/**
 * @brief The default of a descriptor as bare text, without unit.
 * The value comes from `default_fn`, else from the live getter, else from the
 * static `default_text`; a real is printed in its shortest round-trip form.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor from the registry.
 * @param[in,out] sys [PHOENIX::SystemParameters&] System parameters read for live default values.
 * @return [std::string] The default value text, or an empty string when no default is known.
 */
std::string defaultValue( const PHOENIX::ParameterDescriptor& d, PHOENIX::SystemParameters& sys ) {
    if ( d.default_fn ) return d.default_fn( sys );
    if ( d.get ) {
        const PHOENIX::ParamValue v = d.get( sys );
        if ( const auto* r = std::get_if<PHOENIX::Type::real>( &v ) ) return PHOENIX::formatRealShort( double( *r ) );
        if ( const auto* b = std::get_if<bool>( &v ) ) return *b ? "true" : "false";
        return PHOENIX::paramValueToString( v );
    }
    return d.default_text ? d.default_text : "";
}

/**
 * @brief The default with its unit, e.g. `3e-06 eV*mum^2`.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor from the registry.
 * @param[in,out] sys [PHOENIX::SystemParameters&] System parameters read for live default values.
 * @return [std::string] The value followed by a space and the unit, or an empty string when no default is known.
 */
std::string defaultWithUnit( const PHOENIX::ParameterDescriptor& d, PHOENIX::SystemParameters& sys ) {
    const std::string value = defaultValue( d, sys );
    if ( value.empty() ) return "";
    return value + ( d.unit && *d.unit ? std::string( " " ) + d.unit : std::string() );
}

/**
 * @brief "Default is '<value> <unit>'", or empty when there is no meaningful default.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor from the registry.
 * @param[in,out] sys [PHOENIX::SystemParameters&] System parameters read for live default values.
 * @return [std::string] The sentence, or an empty string when no default is known.
 */
std::string defaultText( const PHOENIX::ParameterDescriptor& d, PHOENIX::SystemParameters& sys ) {
    const std::string value = defaultWithUnit( d, sys );
    return value.empty() ? "" : "Default is '" + value + "'";
}

/**
 * @brief The runtime-edit annotations of one flag, each in parentheses.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor from the registry.
 * @return [std::string] Concatenated notes such as " (restart required)", or an empty string.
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
 * @param[in] s [const std::string&] Text to split.
 * @return [std::vector<std::string>] Lines without their newline terminators.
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
 * @return [std::string] One block per backend listing its devices, or "none available" when a backend sees none.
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
 * @param[in] v [double] Value to format.
 * @return [std::string] @p v streamed with default precision.
 */
std::string fmtBound( double v ) {
    std::ostringstream ss;
    ss << v;
    return ss.str();
}

/**
 * @brief The "Choices: ..." or "Range: a .. b" line of a descriptor.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor from the registry.
 * @return [std::string] The line, or an empty string when the descriptor has neither choices nor bounds.
 */
std::string rangeText( const PHOENIX::ParameterDescriptor& d ) {
    if ( d.choices && *d.choices ) return "Choices: " + std::string( d.choices );
    if ( d.min || d.max )
        return "Range: " + ( d.min ? fmtBound( *d.min ) : std::string( "-inf" ) ) + " .. " +
               ( d.max ? fmtBound( *d.max ) : std::string( "+inf" ) );
    return "";
}

/**
 * @brief True when @p f contains a `*` or `?` wildcard.
 * @param[in] f [const std::string&] Help filter or topic text.
 * @return [bool] True when @p f contains `*` or `?`.
 */
bool looksLikeGlob( const std::string& f ) { return f.find_first_of( "*?" ) != std::string::npos; }

/**
 * @brief True when @p f names the section @p s, exactly or as a glob.
 * Matching is exact rather than a substring test, so the topic `time` does not
 * also pull in "Runtime & Modes".
 * @param[in] f [const std::string&] Help filter or topic text.
 * @param[in] s [PHOENIX::HelpSection] Text to split.
 * @return [bool] True when @p f equals the key or title of @p s (case-insensitive), or a glob filter matches either.
 */
bool sectionMatches( const std::string& f, PHOENIX::HelpSection s ) {
    const std::string key   = PHOENIX::helpSectionKey( s );
    const std::string title = PHOENIX::helpSectionTitle( s );
    if ( looksLikeGlob( f ) ) return PHOENIX::CLIO::globMatch( f, key ) || PHOENIX::CLIO::globMatch( f, title );
    const std::string lf = PHOENIX::Str::toLower( f );
    return lf == PHOENIX::Str::toLower( key ) || lf == PHOENIX::Str::toLower( title );
}

/**
 * @brief Case-insensitive match: a glob filter is glob-matched, else a substring test.
 * @param[in] filter [const std::string&] Help filter text; a glob when it contains `*` or `?`, otherwise a case-insensitive substring.
 * @param[in] target [const std::string&] Text the filter is tested against.
 * @return [bool] True when the target matches; false when @p filter is empty.
 */
bool textMatches( const std::string& filter, const std::string& target ) {
    if ( filter.empty() ) return false;
    if ( looksLikeGlob( filter ) ) return PHOENIX::CLIO::globMatch( filter, target );
    return PHOENIX::Str::toLower( target ).find( PHOENIX::Str::toLower( filter ) ) != std::string::npos;
}

/**
 * @brief True when @p filter names the key, the display name or an alias of @p d.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor from the registry.
 * @param[in] filter [const std::string&] Help filter text; a glob when it contains `*` or `?`, otherwise a case-insensitive substring.
 * @return [bool] True when @p filter matches the CLI key, the key without dashes, the display name or an alias.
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
 * @param[in,out] os [std::ostringstream&] Stream the text is appended to.
 * @param[in] rows [const std::string&] Newline-separated rows, each `keyword<TAB>description`; rows without a tab are skipped.
 * @param[in] indent [size_t] Left indent in columns.
 * @param[in] width [size_t] Total width in display columns available to the block.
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
 * Examples are shown in verbose mode; the compact view shows only the first example of the envelope and analysis options.
 * A signature that fits stays on the key line, otherwise it is wrapped onto its
 * own indented lines so the head never runs past the terminal.
 * @param[in,out] os [std::ostringstream&] Stream the text is appended to.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor from the registry.
 * @param[in,out] sys [PHOENIX::SystemParameters&] System parameters read for live default values.
 * @param[in] verbose [bool] True to show the long details and examples instead of the tooltip.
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

    const std::string range = rangeText( d );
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

    if ( d.examples ) {
        const PHOENIX::HelpSection section = PHOENIX::helpSectionOf( d );
        const bool first_only = !verbose && ( section == PHOENIX::HelpSection::Envelope || section == PHOENIX::HelpSection::Analysis );
        if ( verbose || first_only ) {
            for ( const std::string& ex : splitLines( d.examples ) ) {
                os << pad << EscapeSequence::GRAY << "Example: " << ex << EscapeSequence::RESET << "\n";
                if ( first_only ) break;
            }
        }
    }
}

/**
 * @brief Escapes @p in for use inside a JSON string literal.
 * @param[in] in [const std::string&] Text to convert.
 * @return [std::string] @p in with quotes, backslashes and control characters escaped.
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
 * @param[in] in [const std::string&] Text to convert.
 * @return [std::string] @p in escaped and wrapped in double quotes.
 */
std::string json_string( const std::string& in ) { return "\"" + json_escape( in ) + "\""; }
/**
 * @brief Splits a space-separated descriptor text into words.
 * @param[in] text [const char*] Descriptor text; may be null.
 * @return [std::vector<std::string>] Whitespace-separated words; empty for a null text.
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
 * @param[in] text [const char*] Descriptor text; may be null.
 * @return [std::vector<std::string>] Lines without their newline terminators; empty for a null text.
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
 * @param[in] t [PHOENIX::ParamType] Parameter type.
 * @return [const char*] "real", "int", "bool" or "string".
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

/**
 * @brief Descriptors of one help section, in print order.
 */
using SectionRows = std::vector<std::pair<PHOENIX::HelpSection, std::vector<const PHOENIX::ParameterDescriptor*>>>;

/**
 * @brief Escapes @p in so it is literal text inside a GFM table cell or paragraph.
 * `|`, `<`, `>`, `&` and `*` become character references and a newline becomes `<br>`, so a
 * cell can neither end early nor open an HTML tag. Using references rather than backslashes
 * keeps every `|` in the output a real column separator.
 * @param[in] in [const std::string&] Raw text.
 * @return [std::string] The escaped text.
 */
std::string mdEscape( const std::string& in ) {
    std::string out;
    out.reserve( in.size() + 16 );
    for ( const char c : in ) {
        switch ( c ) {
            case '|':  out += "&#124;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '&':  out += "&amp;"; break;
            case '*':  out += "&#42;"; break;
            case '\n': out += "<br>"; break;
            case '\r': break;
            default:   out += c;
        }
    }
    return out;
}

/**
 * @brief Escapes @p in and renders its backtick spans as `<code>` elements.
 * A code span written as backticks would show the character references of its content literally,
 * so spans become `<code>` elements, which decode them.
 * @param[in] in [const std::string&] Raw text with optional `code` spans.
 * @return [std::string] Escaped text safe for a table cell or paragraph.
 */
std::string mdInline( const std::string& in ) {
    std::string out;
    std::size_t i = 0;
    while ( i < in.size() ) {
        if ( in[i] == '`' ) {
            const std::size_t end = in.find( '`', i + 1 );
            if ( end != std::string::npos ) {
                out += "<code>" + mdEscape( in.substr( i + 1, end - i - 1 ) ) + "</code>";
                i = end + 1;
                continue;
            }
        }
        out += mdEscape( in.substr( i, 1 ) );
        ++i;
    }
    return out;
}

/**
 * @brief Wraps @p in in a `<code>` element, escaped.
 * @param[in] in [const std::string&] Raw text.
 * @return [std::string] The element, or an empty string for empty input.
 */
std::string mdCode( const std::string& in ) { return in.empty() ? "" : "<code>" + mdEscape( in ) + "</code>"; }

/**
 * @brief Writes the long description of an option as Markdown paragraphs and bullet lists.
 * A line indented by two or more spaces becomes a bullet; every other line is its own paragraph.
 * @param[in,out] os [std::ostringstream&] Stream the text is appended to.
 * @param[in] text [const std::string&] Newline-separated description.
 */
void mdDetails( std::ostringstream& os, const std::string& text ) {
    bool in_list = false;
    for ( const std::string& line : splitLines( text ) ) {
        const std::size_t first = line.find_first_not_of( " \t" );
        if ( first == std::string::npos ) continue;
        const std::string trimmed = line.substr( first );
        if ( first >= 2 ) {
            os << "- " << mdInline( trimmed ) << "\n";
            in_list = true;
        } else {
            if ( in_list ) { os << "\n"; in_list = false; }
            os << mdInline( trimmed ) << "\n\n";
        }
    }
    if ( in_list ) os << "\n";
}

/**
 * @brief Renders the per-option section of the verbose Markdown reference.
 * @param[in,out] os [std::ostringstream&] Stream the text is appended to.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Option to describe.
 * @param[in,out] sys [PHOENIX::SystemParameters&] System parameters read for live default values.
 */
void mdOptionSection( std::ostringstream& os, const PHOENIX::ParameterDescriptor& d, PHOENIX::SystemParameters& sys ) {
    const bool has_body = d.details || d.sub_rows || d.examples;
    if ( !has_body ) return;
    os << "\n### `" << flagNames( d ) << "`\n\n";
    std::string sig = inputSignature( d );
    if ( sig != "no arguments" && !sig.empty() ) os << "Inputs: " << mdCode( sig ) << "\n\n";
    mdDetails( os, d.details ? d.details : ( d.tooltip ? d.tooltip : "" ) );
    const std::string def = defaultWithUnit( d, sys );
    if ( !def.empty() ) os << "Default: " << mdInline( "`" + def + "`" ) << "\n\n";
    const std::string range = rangeText( d );
    if ( !range.empty() ) os << mdInline( range ) << "\n\n";
    if ( d.sub_rows ) {
        std::ostringstream rows;
        for ( const std::string& row : splitLines( d.sub_rows ) ) {
            const auto tab = row.find( '\t' );
            if ( tab == std::string::npos ) continue;
            rows << "- " << mdCode( row.substr( 0, tab ) ) << ": " << mdInline( row.substr( tab + 1 ) ) << "\n";
        }
        if ( !rows.str().empty() ) os << "Keywords:\n\n" << rows.str() << "\n";
    }
    if ( d.examples ) {
        os << "Examples:\n\n```text\n";
        for ( const std::string& ex : splitLines( d.examples ) ) os << ex << "\n";
        os << "```\n";
    }
}

/**
 * @brief Renders the reference as GitHub-flavoured Markdown.
 * One table per section with a fixed column count, followed in verbose mode by one subsection
 * per option carrying its long description, keyword list and examples.
 * @param[in] sections [const SectionRows&] Selected descriptors per section.
 * @param[in,out] sys [PHOENIX::SystemParameters&] System parameters read for live default values.
 * @param[in] verbose [bool] True to add the per-option subsections.
 * @param[in] sectionTitle [const std::function<std::string( PHOENIX::HelpSection )>&] Heading text of a section.
 * @return [std::string] The Markdown document.
 */
std::string renderMarkdown( const SectionRows& sections, PHOENIX::SystemParameters& sys, bool verbose,
                            const std::function<std::string( PHOENIX::HelpSection )>& sectionTitle ) {
    std::ostringstream os;
    os << "# PHOENIX command line reference\n\n";
    os << "Generated from `ParameterRegistry` (include/system/parameter_registry.hpp) by `--help markdown"
       << ( verbose ? " verbose" : "" ) << "`.\n";
    for ( const auto& [sec, rows] : sections ) {
        os << "\n## " << sectionTitle( sec ) << "\n\n";
        os << "| Option | Inputs | Description | Default |\n|---|---|---|---|\n";
        for ( const auto* d : rows ) {
            std::string sig = inputSignature( *d );
            if ( sig == "no arguments" ) sig.clear();
            std::string desc = d->tooltip ? d->tooltip : ( d->display_name ? d->display_name : "" );
            desc += flagNotes( *d );
            const std::string range = rangeText( *d );
            if ( !range.empty() ) desc += "\n" + range;
            os << "| " << mdCode( flagNames( *d ) ) << " | " << mdCode( sig ) << " | " << mdInline( desc ) << " | "
               << mdInline( defaultWithUnit( *d, sys ) ) << " |\n";
        }
        if ( verbose )
            for ( const auto* d : rows ) mdOptionSection( os, *d, sys );
    }
    os << "\n";
    return os.str();
}

/**
 * @brief JSON array of strings.
 * @param[in] items [const std::vector<std::string>&] Elements.
 * @return [std::string] `["a", "b"]`.
 */
std::string jsonStrings( const std::vector<std::string>& items ) {
    std::string out = "[";
    for ( std::size_t i = 0; i < items.size(); ++i ) out += ( i ? ", " : "" ) + json_string( items[i] );
    return out + "]";
}

/**
 * @brief Machine-readable default of a descriptor as a JSON value.
 * A live getter gives a number, integer or boolean. Otherwise the default text is typed: one number,
 * an array when it is a list of numbers, a boolean, else a string. A text with a parenthesised remark
 * (a machine-dependent default) gives `null` and the text goes to @p note.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor from the registry.
 * @param[in,out] sys [PHOENIX::SystemParameters&] System parameters read for live default values.
 * @param[out] note [std::string&] Receives the explanatory text for a `null` computed default; left empty otherwise.
 * @return [std::string] A JSON number, array, boolean or string; `null` when no default is known.
 */
std::string jsonDefaultValue( const PHOENIX::ParameterDescriptor& d, PHOENIX::SystemParameters& sys, std::string& note ) {
    if ( !d.default_fn && d.get ) {
        const PHOENIX::ParamValue v = d.get( sys );
        if ( const auto* r = std::get_if<PHOENIX::Type::real>( &v ) )
            return std::isfinite( double( *r ) ) ? PHOENIX::formatRealShort( double( *r ) ) : "null";
        if ( const auto* i = std::get_if<int>( &v ) ) return std::to_string( *i );
        if ( const auto* b = std::get_if<bool>( &v ) ) return *b ? "true" : "false";
    }
    const std::string text = defaultValue( d, sys );
    if ( text.empty() ) return d.get ? json_string( text ) : "null";
    if ( text.find( '(' ) != std::string::npos ) {
        note = text;
        return "null";
    }
    if ( text == "true" || text == "false" ) return text;
    std::vector<std::string> numbers;
    std::istringstream words( text );
    std::string word;
    bool all_numeric = true;
    while ( words >> word ) {
        char* end = nullptr;
        const double v = std::strtod( word.c_str(), &end );
        if ( end != word.c_str() + word.size() || !std::isfinite( v ) ) { all_numeric = false; break; }
        numbers.push_back( PHOENIX::formatRealShort( v ) );
    }
    if ( !all_numeric || numbers.empty() ) return json_string( text );
    if ( numbers.size() == 1 ) return numbers.front();
    std::string out = "[";
    for ( std::size_t i = 0; i < numbers.size(); ++i ) out += ( i ? ", " : "" ) + numbers[i];
    return out + "]";
}

/**
 * @brief Renders the registry as JSON; always complete, whatever the verbosity.
 * @param[in] entries [const std::vector<const PHOENIX::ParameterDescriptor*>&] Selected descriptors, hidden ones included.
 * @param[in,out] sys [PHOENIX::SystemParameters&] System parameters read for live default values.
 * @param[in] suggestions [const std::vector<std::string>&] Close topic names offered when nothing matched.
 * @return [std::string] The JSON document.
 */
std::string renderJson( const std::vector<const PHOENIX::ParameterDescriptor*>& entries, PHOENIX::SystemParameters& sys,
                        const std::vector<std::string>& suggestions ) {
    std::ostringstream os;
    os << "{\n  \"schema\": 2,\n";
    os << "  \"usage\": " << json_string( "PHOENIX --system <name> [<param> <value> ...] [options]" ) << ",\n";
    os << "  \"system\": " << json_string( PHOENIX::System::activeDocument().name ) << ",\n";
    {
        std::vector<std::string> topics;
        for ( PHOENIX::HelpSection s : PHOENIX::helpSectionOrder() ) topics.push_back( PHOENIX::helpSectionKey( s ) );
        os << "  \"topics\": " << jsonStrings( topics ) << ",\n";
    }
    os << "  \"suggestions\": " << jsonStrings( suggestions ) << ",\n";
    os << "  \"parameters\": [\n";
    bool first_param = true;
    for ( const auto* d : entries ) {
        if ( !first_param ) os << ",\n";
        first_param = false;
        os << "    {\n";
        os << "      \"key\": " << json_string( d->cli_key ? d->cli_key : "" ) << ",\n";
        os << "      \"display_name\": " << json_string( d->display_name ? d->display_name : "" ) << ",\n";
        os << "      \"section\": " << json_string( PHOENIX::helpSectionKey( PHOENIX::helpSectionOf( *d ) ) ) << ",\n";
        os << "      \"hidden\": " << ( d->cli_arg ? "false" : "true" ) << ",\n";
        os << "      \"signature\": " << json_string( inputSignature( *d ) ) << ",\n";
        os << "      \"type\": " << json_string( param_type_name( d->type ) ) << ",\n";
        os << "      \"unit\": " << json_string( d->unit ? d->unit : "" ) << ",\n";
        os << "      \"default\": " << json_string( defaultWithUnit( *d, sys ) ) << ",\n";
        std::string default_note;
        os << "      \"default_value\": " << jsonDefaultValue( *d, sys, default_note ) << ",\n";
        os << "      \"default_note\": " << json_string( default_note ) << ",\n";
        os << "      \"repeat\": " << json_string( d->multi_value ? "multi" : "single" ) << ",\n";
        os << "      \"runtime_updatable\": " << ( d->runtime_updatable ? "true" : "false" ) << ",\n";
        os << "      \"requires_restart\": " << ( d->requires_restart ? "true" : "false" ) << ",\n";
        os << "      \"structural\": " << ( d->structural ? "true" : "false" ) << ",\n";
        os << "      \"launch_directive\": " << ( d->launch_directive ? "true" : "false" ) << ",\n";
        os << "      \"aliases\": " << jsonStrings( aliasFlags( *d ) ) << ",\n";
        os << "      \"choices\": " << jsonStrings( split_words( d->choices ) ) << ",\n";
        os << "      \"range\": ";
        if ( d->min || d->max ) {
            os << "{\"min\": ";
            if ( d->min ) os << *d->min; else os << "null";
            os << ", \"max\": ";
            if ( d->max ) os << *d->max; else os << "null";
            os << "}";
        } else {
            os << "null";
        }
        os << ",\n";
        os << "      \"description\": " << json_string( d->tooltip ? d->tooltip : ( d->display_name ? d->display_name : "" ) ) << ",\n";
        std::string details = d->details ? d->details : "";
        if ( details.empty() ) {
            details = d->tooltip ? d->tooltip : ( d->display_name ? d->display_name : "" );
            if ( d->unit && *d->unit ) details += " Unit: " + std::string( d->unit ) + ".";
            if ( !d->cli_arg ) details += " This is a GUI and timeline field with no command-line spelling.";
        }
        os << "      \"details\": " << json_string( details ) << ",\n";
        os << "      \"examples\": " << jsonStrings( split_lines( d->examples ) ) << ",\n";
        os << "      \"sub_rows\": [";
        bool first_row = true;
        for ( const std::string& row : split_lines( d->sub_rows ) ) {
            const auto tab = row.find( '\t' );
            if ( tab == std::string::npos ) continue;
            os << ( first_row ? "" : ", " ) << "{\"keyword\": " << json_string( row.substr( 0, tab ) )
               << ", \"description\": " << json_string( row.substr( tab + 1 ) ) << "}";
            first_row = false;
        }
        os << "]\n    }";
    }
    os << "\n  ]\n}\n";
    return os.str();
}

/**
 * @brief Topic names close to the filters that matched nothing.
 * @param[in] filters [const std::vector<std::string>&] The `--help <topic>` words.
 * @param[in] entries [const std::vector<const PHOENIX::ParameterDescriptor*>&] Listed descriptors whose names are valid topics.
 * @return [std::vector<std::string>] One nearest topic per filter that has a close one, without duplicates.
 */
std::vector<std::string> suggestTopics( const std::vector<std::string>& filters,
                                        const std::vector<const PHOENIX::ParameterDescriptor*>& entries ) {
    std::vector<std::string> candidates;
    for ( PHOENIX::HelpSection s : PHOENIX::helpSectionOrder() ) candidates.push_back( PHOENIX::helpSectionKey( s ) );
    for ( const auto* d : entries ) {
        std::string bare = d->cli_key ? d->cli_key : "";
        while ( !bare.empty() && bare[0] == '-' ) bare.erase( bare.begin() );
        candidates.push_back( bare );
        for ( const std::string& a : aliasFlags( *d ) ) candidates.push_back( a.substr( a.find_first_not_of( '-' ) ) );
    }
    std::vector<std::string> out;
    for ( const std::string& f : filters ) {
        const std::string near = PHOENIX::cli::closestMatch( f, candidates );
        if ( !near.empty() && std::find( out.begin(), out.end(), near ) == out.end() ) out.push_back( near );
    }
    return out;
}

}

void PHOENIX::SystemParameters::printHelp( const HelpOptions& options ) {
    const bool verbose  = options.verbose;
    const size_t width  = ( size_t )PHOENIX::print::width();

    std::vector<const ParameterDescriptor*> listed;
    std::vector<const ParameterDescriptor*> all_entries;
    {
        std::set<std::string> seen;
        for ( const auto& d : ParameterRegistry::all() ) {
            if ( !d.cli_key ) continue;
            if ( !seen.insert( d.cli_key ).second ) continue;
            all_entries.push_back( &d );
            if ( d.cli_arg ) listed.push_back( &d );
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
                } else if ( PHOENIX::Str::toLower( f ) == PHOENIX::Str::toLower( n ) ) {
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

    SectionRows sections;
    for ( HelpSection sec : helpSectionOrder() ) {
        std::vector<const ParameterDescriptor*> rows;
        for ( const auto* d : listed )
            if ( helpSectionOf( *d ) == sec && entrySelected( *d ) ) rows.push_back( d );
        if ( !rows.empty() ) sections.emplace_back( sec, std::move( rows ) );
    }
    const std::vector<std::string> suggestions =
        sections.empty() ? suggestTopics( options.filters, listed ) : std::vector<std::string>{};

    if ( options.json ) {
        std::vector<const ParameterDescriptor*> selected;
        for ( const auto* d : all_entries )
            if ( entrySelected( *d ) ) selected.push_back( d );
        PHOENIX::print::raw( renderJson( selected, *this, suggestions ) );
        return;
    }

    if ( options.markdown ) {
        std::string doc = renderMarkdown( sections, *this, verbose, sectionTitle );
        if ( sections.empty() ) {
            doc += "_No options matched._";
            for ( std::size_t i = 0; i < suggestions.size(); ++i )
                doc += ( i ? ", `" : " Did you mean: `" ) + suggestions[i] + "`" + ( i + 1 == suggestions.size() ? "?" : "" );
            doc += "\n";
        }
        PHOENIX::print::raw( doc );
        return;
    }

    std::ostringstream os;
    if ( sections.empty() ) {
        os << EscapeSequence::YELLOW << "No help topic matches ";
        for ( const std::string& f : options.filters ) os << "'" << f << "' ";
        os << EscapeSequence::RESET << "\n";
        if ( !suggestions.empty() ) {
            os << "Did you mean: ";
            for ( std::size_t i = 0; i < suggestions.size(); ++i ) os << ( i ? ", " : "" ) << suggestions[i];
            os << "?\n";
        }
        os << "Topics: ";
        for ( HelpSection s : helpSectionOrder() ) os << helpSectionKey( s ) << ( s == helpSectionOrder().back() ? ".\n" : ", " );
        os << "Run --help with no topic to list everything.\n";
        PHOENIX::print::raw( os.str() );
        return;
    }

    print_name( false );

    os << PHOENIX::print::fillLine( width, major_seperator ) << "\n";

    if ( !verbose )
        os << "Pass " << EscapeSequence::BOLD << "--help verbose" << EscapeSequence::RESET
           << " (or -hv) for long descriptions and examples, " << EscapeSequence::BOLD << "--help markdown"
           << EscapeSequence::RESET << " (or -mk) for Markdown tables, or " << EscapeSequence::BOLD
           << "--help json" << EscapeSequence::RESET << " for a machine-readable registry.\n";

    os << EscapeSequence::BOLD << "USAGE" << EscapeSequence::RESET
       << "  PHOENIX --system <name> [<param> <value> ...] [options]\n";
    os << "         [--N <nx> <ny>] [--L <lx> <ly>] [--boundary <spec> [<spec>]] [--backend <name>]\n";
    os << "         [--envelope <slot> <amp> <behaviour> [width <wx> <wy>] ...]...   (repeatable; see --help envelope)\n";
    os << "         [--time <END> [step <DT>] [at <T> step <DT>] ...]\n";
    os << "         [--solver <scheme> [fused|sequential|auto] [adaptive [tol T] [min dt] [max dt]] ...]\n";
    os << "         [--process output <WHAT> <params...>]...   (file output, repeatable; --output is an alias; see --help output)\n";
    os << "         [--process <channel> every <X> | at <t>... | never]...   (repeatable; see --help output)\n";
    os << "         [--path <dir>]\n";
    os << EscapeSequence::BOLD << "QUICK START" << EscapeSequence::RESET << "  a Gaussian-pumped condensate on a periodic 256 x 256 grid, tracked at its centre\n";
    {
        bool first = true;
        for ( const std::string& line : splitLines( kQuickStartRunstring ) ) {
            os << ( first ? "  PHOENIX " : "          " ) << line << "\n";
            first = false;
        }
    }
    os << "  Add " << EscapeSequence::BOLD << "-start" << EscapeSequence::RESET
       << " to open the GUI on that run, or " << EscapeSequence::BOLD << "-headless" << EscapeSequence::RESET
       << " to run without a window (see " << EscapeSequence::BOLD << "--help gui" << EscapeSequence::RESET
       << " for -start, -headless and --screenshot).\n";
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
    os << PHOENIX::print::fillLine( width, major_seperator ) << "\n";

    for ( const auto& [sec, rows] : sections ) {
        os << "\n" << EscapeSequence::ORANGE << EscapeSequence::BOLD << sectionTitle( sec )
           << EscapeSequence::RESET << EscapeSequence::GRAY << "   (--help " << helpSectionKey( sec ) << ")"
           << EscapeSequence::RESET << "\n";
        os << PHOENIX::print::fillLine( width, minor_seperator ) << "\n\n";
        for ( size_t i = 0; i < rows.size(); ++i ) {
            renderEntry( os, *rows[i], *this, verbose, width );
            if ( i + 1 < rows.size() ) os << "\n";
        }
    }

    os << "\n" << PHOENIX::print::fillLine( width, minor_seperator ) << "\n";
    os << EscapeSequence::ORANGE << EscapeSequence::BOLD << "Available compute devices" << EscapeSequence::RESET
       << "  (select with --backend <name> --gpu <index>)\n";
    os << backendDevicesText( cuda_device );

    os << PHOENIX::print::fillLine( width, major_seperator ) << "\n";
    PHOENIX::print::raw( os.str() );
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
        const std::vector<AtTime>& at = output_schedule.at[static_cast<std::size_t>( c )];
        if ( !output_schedule.isOverridden( ch ) && at.empty() ) continue;
        const Cadence& cad = output_schedule.effective( ch );
        os << "  " << outputChannelName( ch ) << " channel";
        if ( cad.enabled ) os << " every " << formatCadence( cad ) << ( cad.exact ? " exactly" : "" );
        if ( !at.empty() ) os << " at " << formatAtTimes( at );
        if ( !cad.enabled && at.empty() ) os << " never";
        os << "\n";
    }
    if ( !output_plan.at_times.empty() )
        os << "  output at " << formatAtTimes( output_plan.at_times ) << "\n";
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
