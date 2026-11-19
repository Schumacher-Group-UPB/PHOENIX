/**
 * @file cli_common.cpp
 * @brief Token helpers shared by the command-line clause parsers.
 */

#include <cctype>
#include <string>
#include <thread>
#include "system/cadence.hpp"
#include "system/system_parameters.hpp"
#include "misc/print.hpp"
#include "system/cli_clause_helpers.hpp"
#include "misc/string_util.hpp"

namespace PHOENIX::cli {

bool isBlockSeparator( const char* token ) {
    const std::string t( token ? token : "" );
    return t.find_first_not_of( " \t" ) == std::string::npos;
}

void appendSelectionToken( std::vector<std::string>& dst, const std::string& tok ) {
    std::string cur;
    for ( const char c : tok ) {
        if ( c == ',' || std::isspace( (unsigned char)c ) ) {
            if ( !cur.empty() ) { dst.push_back( cur ); cur.clear(); }
        } else {
            cur.push_back( c );
        }
    }
    if ( !cur.empty() ) dst.push_back( cur );
}

size_t parseSizeBytes( const std::string& s ) {
    size_t i = 0;
    while ( i < s.size() && ( std::isdigit( (unsigned char)s[i] ) || s[i] == '.' ) ) i++;
    double val = 0.0;
    if ( i > 0 ) val = std::stod( s.substr( 0, i ) );
    const std::string suf = Str::toLower( s.substr( i ) );
    size_t mult = 1;
    if ( suf == "k" || suf == "kb" )          mult = 1024ull;
    else if ( suf == "m" || suf == "mb" )     mult = 1024ull * 1024;
    else if ( suf == "g" || suf == "gb" )     mult = 1024ull * 1024 * 1024;
    else if ( !suf.empty() && suf != "b" )    return 0;
    return (size_t)( val * mult );
}

unsigned defaultOmpThreads() {
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 1 ? hw - 1 : 1u;
}

int parseCadenceClause( char** argv, int i, int end, const char* what, bool& found, Cadence& out ) {
    found = false;
    while ( i < end && isBlockSeparator( argv[i] ) ) ++i;
    if ( i >= end ) return i;
    const std::string tok = argv[i];
    if ( tok == "every" ) {
        ++i;
    } else if ( !tok.empty() && ( std::isdigit( (unsigned char)tok[0] ) || tok[0] == '.' ) ) {
    } else {
        return i;
    }
    while ( i < end && isBlockSeparator( argv[i] ) ) ++i;
    if ( i >= end ) {
        PHOENIX::print::warn( std::string( what ) + " every needs <X>; ignored." );
        return i;
    }
    Type::real  value = 0.0;
    std::string suffix;
    {
        const std::string vtok = argv[i];
        std::size_t       pos  = 0;
        try {
            value = std::stod( vtok, &pos );
        } catch ( ... ) {
            PHOENIX::print::warn( std::string( what ) + " every: '" + vtok + "' is not a number; ignored." );
            return i + 1;
        }
        suffix = vtok.substr( pos );
    }
    ++i;

    CadenceUnit unit = CadenceUnit::Iterations;
    const double value_in = value;
    bool         unit_given = false;
    std::string  unit_text;
    const auto  applyUnit = [&]( const std::string& u ) -> bool {
        if ( u == "it" || u == "iter" || u == "iters" || u == "iteration" || u == "iterations" ) {
            unit = CadenceUnit::Iterations;
            unit_given = true; unit_text = u;
            return true;
        }
        double f_ps = 0.0;
        if ( u == "fs" )      f_ps = 1e-3;
        else if ( u == "ps" ) f_ps = 1.0;
        else if ( u == "ns" ) f_ps = 1e3;
        else if ( u == "us" ) f_ps = 1e6;
        else if ( u == "ms" ) f_ps = 1e9;
        else if ( u == "s" || u == "sec" || u == "second" || u == "seconds" ) f_ps = 1e12;
        if ( f_ps != 0.0 ) {
            value *= f_ps;
            unit = CadenceUnit::Picoseconds;
            unit_given = true; unit_text = u;
            return true;
        }
        if ( u == "walltime" || u == "wall" || u == "wallclock" ) {
            unit = CadenceUnit::Seconds;
            unit_given = true; unit_text = u;
            return true;
        }
        return false;
    };
    if ( !suffix.empty() ) {
        if ( !applyUnit( suffix ) ) {
            PHOENIX::print::warn( std::string( what ) + " every: unknown unit '" + suffix
                                  + "' in '" + argv[i - 1] + "'; ignored." );
            return i;
        }
    } else if ( i < end && !isBlockSeparator( argv[i] ) ) {
        const std::string utok = argv[i];
        if ( applyUnit( utok ) ) ++i;
    }
    bool wall_kw = false;
    if ( i < end && !isBlockSeparator( argv[i] ) ) {
        const std::string k = argv[i];
        if ( k == "walltime" || k == "wall" || k == "wallclock" ) {
            if ( unit == CadenceUnit::Picoseconds ) value /= 1e12;
            unit = CadenceUnit::Seconds;
            wall_kw = true;
            ++i;
        }
    }
    if ( unit_given && ( value != value_in || wall_kw || unit == CadenceUnit::Seconds ) ) {
        PHOENIX::print::info( "Unit conversion: " + std::string( what ) + " cadence = "
                                  + std::to_string( value_in ) + unit_text + "  ->  "
                                  + std::to_string( value ) + " " + cadenceUnitName( unit ),
                              PHOENIX::print::Style::Secondary );
    }
    bool exact = false;
    while ( i < end && isBlockSeparator( argv[i] ) ) ++i;
    if ( i < end && !isBlockSeparator( argv[i] ) && std::string( argv[i] ) == "exactly" ) {
        exact = true;
        ++i;
    }
    bool once = false;
    while ( i < end && isBlockSeparator( argv[i] ) ) ++i;
    if ( i < end && !isBlockSeparator( argv[i] ) && std::string( argv[i] ) == "once" ) {
        once = true;
        ++i;
    }
    found = true;
    out = { value, unit, true };
    out.exact = exact;
    out.once = once;
    return i;
}

}
