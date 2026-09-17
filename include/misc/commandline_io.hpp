#pragma once
#include <string>
#include <iostream>
#include <limits>
#include <stdexcept>
#include "core/types.hpp"
#include "misc/print.hpp"

namespace PHOENIX::CLIO {

// Console decoration (the old prettyPrint/Control) and the layout helpers
// (fillLine / unifyLength / centerString*) now live in PHOENIX::print
// (include/misc/print.hpp). This header keeps only the argv parsing helpers.

/**
 * @brief Finds a string in a the argv array and returns its index.
 * @param toFind The string to find.
 * @param argc The number of commandline arguments.
 * @param argv The commandline arguments.
 * @param start The index to start searching from.
 */
int findInArgv( const std::string& toFind, int argc, char** argv, int start = 0 );
int findInArgv( const std::vector<std::string>& toFind, int argc, char** argv, int start = 0, const std::string& prefix = "" );

/**
 * @brief Case-insensitive shell-style glob match supporting '*' and '?'.
 * Backs the CLI's name filters (`--benchmark filter <glob>`, `--debug kernels
 * <glob>`). Iterative backtracking, so a pathological pattern cannot blow the
 * stack.
 * @param pattern The glob pattern.
 * @param text The string to test against it.
 */
bool globMatch( const std::string& pattern, const std::string& text );

/**
 * @brief End index of a keyword block. Several flags take a trailing block of
 * keywords rather than a fixed argument list (`--benchmark from 10 filter K*
 * verbose`, `--harness spec reps 50`, `--debug kernels sum*`). The block runs
 * from just after the flag up to the next dash-prefixed argument.
 * @param argc The number of commandline arguments.
 * @param argv The commandline arguments.
 * @param begin First index of the block (usually flag index + 1).
 * @return One past the last token belonging to the block.
 */
int keywordBlockEnd( int argc, char** argv, int begin );

/**
 * @brief Matches one keyword inside a keyword block (see keywordBlockEnd).
 *
 * If `argv[index]` is `keyword` — and, for the value-taking overloads, a value
 * follows it — the value is parsed into `out`, `index` is advanced past what was
 * consumed, and true is returned. Otherwise `index` is left untouched and false
 * is returned, so a caller can chain matchers with `else if` and fall through to
 * an "unknown keyword" warning.
 *
 * The `bool&` overload matches a bare toggle keyword that takes no value.
 *
 * Advancing `index` here rather than at each call site is the point: the
 * hand-rolled versions each had to remember to continue from the value's index
 * without skipping the following keyword.
 *
 * @param argc Upper bound for reads. Pass the block end from keywordBlockEnd so
 * a keyword missing its value cannot swallow the next flag.
 * @param log_prefix Prepended to the keyword for the "Read input" log line, so
 * `--benchmark from` reports as "benchmark.from".
 */
bool matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, PHOENIX::Type::real& out, const std::string& log_prefix = "" );
bool matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, int& out, const std::string& log_prefix = "" );
bool matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, std::string& out, const std::string& log_prefix = "" );
bool matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, bool& out );

/**
 * @brief Takes the input vector of commandline arguments and returns parameters
 * at the passed index. The index is then increased by one, allowing for chains
 * of this function to parse multiple parameters.
 * @param arguments The vector of commandline arguments.
 * @param name The name of the parameter to find. This field is just for
 * logging purposes.
 * @param index The index to start searching from. This field is updated to the
 * index of the next parameter.
 */
PHOENIX::Type::real getNextInput( char** arguments, const int argc, const std::string name, int& index );
std::string getNextStringInput( char** arguments, const int argc, const std::string name, int& index );

/**
 * Automatically calculates the correct representation of a number
 * If the decimal point surpasses the numerical precision, use
 * scientific notation. Else, use fixed point notation.
*/
template <typename T>
std::string to_str( T t ) {
    auto numeric_precision = std::numeric_limits<T>::max_digits10;
    std::stringstream ss;
    if ( t < std::pow( 10, -numeric_precision ) or t > std::pow( 10, numeric_precision ) and t != 0.0 )
        ss << std::scientific;
    else
        ss << std::fixed;
    ss << t;
    return ss.str();
}

} // namespace PHOENIX::CLIO

namespace PHOENIX {

// The one way a backend reports an unrecoverable device/API failure: print the
// message (same pretty formatting every other error uses) and throw, so the run
// aborts instead of continuing with corrupted state.
//
// A distinct exception type so the top-level handler can tell "already reported"
// (a fatal()) from "reported for the first time here" (any other exception) and
// never print the same failure twice.
class FatalError : public std::runtime_error {
   public:
    explicit FatalError( const std::string& what ) : std::runtime_error( what ) {}
};

[[noreturn]] inline void fatal( const std::string& message ) {
    PHOENIX::print::error( message, PHOENIX::print::Style::ColorText );
    throw FatalError( message );
}

} // namespace PHOENIX
