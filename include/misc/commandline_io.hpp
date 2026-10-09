#pragma once
#include <string>
#include <vector>
#include <iostream>
#include <limits>
#include <stdexcept>
#include "core/types.hpp"
#include "misc/print.hpp"

/**
 * @file commandline_io.hpp
 * @brief argv parsing helpers and the fatal-error path.
 *
 * Console decoration and layout helpers live in PHOENIX::print
 * (include/misc/print.hpp); this header keeps the argv parsing helpers.
 */

/**
 * @brief Command-line parsing helpers: argv lookup, glob matching and keyword
 *        block scanning.
 */
namespace PHOENIX::CLIO {

/**
 * @brief Finds a string in the argv array and returns its index.
 * @param toFind The string to find.
 * @param argc The number of commandline arguments.
 * @param argv The commandline arguments.
 * @param start The index to start searching from.
 */
int findInArgv( const std::string& toFind, int argc, char** argv, int start = 0 );
/**
 * @brief Finds the first argv token matching any of @p toFind.
 * @param toFind The candidate strings to find.
 * @param argc The number of commandline arguments.
 * @param argv The commandline arguments.
 * @param start The index to start searching from.
 * @param prefix Optional prefix stripped from @p argv before comparison.
 */
int findInArgv( const std::vector<std::string>& toFind, int argc, char** argv, int start = 0, const std::string& prefix = "" );

/**
 * @brief Finds the LAST argv token equal to @p toFind (or matching any of
 *        @p toFind), or -1.
 *
 * Duplicate-aware resolution: a run's effective value is the one that appears
 * last, so a base configuration (e.g. an imported `.phoenix` runstring, which is
 * prepended) is overridden by the explicit CLI tokens that follow it. Accumulating
 * flags (`--output`, the trackers, `--envelope`) still iterate with the first-match
 * findInArgv from a moving @c search index and are unaffected.
 */
int findInArgvLast( const std::string& toFind, int argc, char** argv );
/** @brief Vector overload of findInArgvLast; see above. */
int findInArgvLast( const std::vector<std::string>& toFind, int argc, char** argv, const std::string& prefix = "" );

/**
 * @brief Quote @p value for a runstring/config line when it would otherwise be
 * split, commented out or empty. Values without whitespace, `#`, quotes or
 * backslashes are returned unchanged so ordinary runstrings stay terse.
 */
std::string quoteArg( const std::string& value );

/**
 * @brief Tokenize one config/runstring line: whitespace separated, with
 * double-quoted segments kept as a single token and `#` (outside quotes)
 * starting a comment. Backslash escapes `"` and `\` inside a quoted segment.
 */
std::vector<std::string> tokenizeConfigLine( const std::string& line );

/**
 * @brief Flatten a multi-line runstring into argv-style tokens, appending one
 * bare `" "` line-separator token per line (the keyword blocks `--jit` /
 * `--autotune` / `--output` rely on it). This is the single tokenizer shared by
 * `readConfigFromFile`, `--project import` and the GUI launch path.
 */
std::vector<std::string> tokenizeRunstring( const std::string& text );

/**
 * @brief Case-insensitive shell-style glob match supporting '*' and '?'.
 * Backs the CLI's name filters (`--benchmark filter <glob>`, `--jit debug kernels
 * <glob>`). Iterative backtracking, so a pathological pattern cannot blow the
 * stack.
 * @param pattern The glob pattern.
 * @param text The string to test against it.
 */
bool globMatch( const std::string& pattern, const std::string& text );

/**
 * @brief End index of a keyword block. Several flags take a trailing block of
 * keywords rather than a fixed argument list (`--benchmark from 10 filter K*
 * verbose`, `--harness spec reps 50`, `--jit debug kernels sum*`). The block runs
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
 * Advancing `index` here rather than at each call site is the point: a call site
 * cannot forget to continue from the value's index without skipping the
 * following keyword.
 *
 * @param argc Upper bound for reads. Pass the block end from keywordBlockEnd so
 * a keyword missing its value cannot swallow the next flag.
 * @param log_prefix Prepended to the keyword for the "Read input" log line, so
 * `--benchmark from` reports as "benchmark.from".
 */
bool matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, PHOENIX::Type::real& out, const std::string& log_prefix = "" );
/** @brief Integer-valued matchKeyword overload; see above. */
bool matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, int& out, const std::string& log_prefix = "" );
/** @brief String-valued matchKeyword overload; see above. */
bool matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, std::string& out, const std::string& log_prefix = "" );
/** @brief Bare toggle matchKeyword overload; see above. */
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
/** @brief String-returning variant of getNextInput; see above. */
std::string getNextStringInput( char** arguments, const int argc, const std::string name, int& index );

/**
 * @brief Formats a number using scientific notation when its magnitude is
 *        outside the type's precision, and fixed-point notation otherwise.
 * @param t  the value to format.
 * @return the formatted string.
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

/**
 * @brief Exception thrown by fatal() after the message has already been
 *        printed.
 *
 * A distinct type so the top-level handler can tell "already reported" (a
 * fatal()) from "reported for the first time here" (any other exception) and
 * never print the same failure twice.
 */
class FatalError : public std::runtime_error {
   public:
    /** @brief Construct with the already-printed failure description. */
    explicit FatalError( const std::string& what ) : std::runtime_error( what ) {}
};

/**
 * @brief Reports an unrecoverable device/API failure and aborts the run.
 *
 * Prints @p message with the standard error formatting and throws FatalError,
 * so the run stops instead of continuing with corrupted state.
 *
 * @param message  the failure description.
 */
[[noreturn]] inline void fatal( const std::string& message ) {
    PHOENIX::print::error( message, PHOENIX::print::Style::ColorText );
    throw FatalError( message );
}

} // namespace PHOENIX
