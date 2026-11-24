/**
 * @file cli_common.cpp
 * @brief Token helpers shared by the command-line clause parsers.
 */

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <stdexcept>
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

int parseAtClause( char** argv, int i, int end, const std::string& what, std::vector<AtTime>& out ) {
    const std::size_t first_new = out.size();
    for ( ;; ) {
        while ( i < end && isBlockSeparator( argv[i] ) ) ++i;
        if ( i >= end ) break;
        const std::string tok = argv[i];
        if ( tok.empty() || !( std::isdigit( (unsigned char)tok[0] ) || tok[0] == '.' ) ) break;
        std::size_t pos = 0;
        double      value = 0.0;
        try {
            value = std::stod( tok, &pos );
        } catch ( ... ) {
            throw std::runtime_error( what + " at: '" + tok + "' is not a time." );
        }
        const std::string suffix = tok.substr( pos );
        AtTime a;
        if ( suffix == "%" ) {
            if ( value < 0.0 || value > 100.0 )
                throw std::runtime_error( what + " at: '" + tok + "' is outside 0% to 100% of the run." );
            a.value = (Type::real)value;
            a.percent = true;
        } else {
            double f_ps = 0.0;
            if ( suffix.empty() || suffix == "ps" ) f_ps = 1.0;
            else if ( suffix == "fs" )              f_ps = 1e-3;
            else if ( suffix == "ns" )              f_ps = 1e3;
            else if ( suffix == "us" )              f_ps = 1e6;
            else if ( suffix == "ms" )              f_ps = 1e9;
            else if ( suffix == "s" )               f_ps = 1e12;
            else
                throw std::runtime_error( what + " at: '" + tok + "' has unit '" + suffix + "'; an `at` list takes "
                                          "simulation times (fs, ps, ns) or % of the run. Wall-clock and iteration "
                                          "counts belong in `every <X>walltime` / `every <N>it`." );
            if ( !std::isfinite( value ) || value < 0.0 )
                throw std::runtime_error( what + " at: '" + tok + "' must be a time >= 0." );
            a.value = (Type::real)( value * f_ps );
        }
        out.push_back( a );
        ++i;
    }
    if ( out.size() == first_new )
        throw std::runtime_error( what + " at needs at least one time, e.g. `at 5ps 12.3ps 50%`." );
    while ( i < end && isBlockSeparator( argv[i] ) ) ++i;
    if ( i < end && std::string( argv[i] ) == "exactly" ) {
        for ( std::size_t k = first_new; k < out.size(); ++k ) out[k].exact = true;
        ++i;
    }
    return i;
}

bool parseAtText( const std::string& text, std::vector<AtTime>& out ) {
    std::vector<std::string> words;
    std::istringstream       iss( text );
    for ( std::string w; iss >> w; ) words.push_back( w );
    std::vector<char*> argv;
    for ( auto& w : words ) argv.push_back( w.data() );
    std::vector<AtTime> parsed;
    try {
        for ( int i = 0; i < (int)argv.size(); ) {
            if ( std::string( argv[(std::size_t)i] ) == "at" ) { ++i; continue; }
            i = parseAtClause( argv.data(), i, (int)argv.size(), "--process", parsed );
        }
    } catch ( const std::exception& ) {
        return false;
    }
    out = std::move( parsed );
    return true;
}

namespace {

/**
 * @brief Levenshtein distance between two words.
 * @param[in] a [const std::string&] First word.
 * @param[in] b [const std::string&] Second word.
 * @return [std::size_t] Minimum number of single-character edits turning @p a into @p b.
 */
std::size_t editDistance( const std::string& a, const std::string& b ) {
    std::vector<std::size_t> row( b.size() + 1 );
    for ( std::size_t j = 0; j <= b.size(); ++j ) row[j] = j;
    for ( std::size_t i = 1; i <= a.size(); ++i ) {
        std::size_t diag = row[0];
        row[0] = i;
        for ( std::size_t j = 1; j <= b.size(); ++j ) {
            const std::size_t up = row[j];
            row[j] = std::min( { row[j] + 1, row[j - 1] + 1, diag + ( a[i - 1] == b[j - 1] ? 0 : 1 ) } );
            diag = up;
        }
    }
    return row[b.size()];
}

}

std::string closestMatch( const std::string& word, const std::vector<std::string>& candidates ) {
    if ( word.size() < 3 ) return {};
    const std::size_t limit = std::max<std::size_t>( 1, word.size() / 3 );
    std::size_t best = limit + 1;
    std::string out;
    for ( const std::string& c : candidates ) {
        const std::size_t d = editDistance( word, c );
        if ( d < best ) { best = d; out = c; }
    }
    return out;
}

}
