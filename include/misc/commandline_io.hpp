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
 */

/**
 * @brief Command-line parsing helpers: argv lookup, glob matching and keyword block scanning.
 */
namespace PHOENIX::CLIO {

/**
 * @brief Returns the index of the first exact match at or after @p start.
 * @param[in] toFind [const std::string&] TODO
 * @param[in] argc [int] TODO
 * @param[in,out] argv [char**] TODO
 * @param[in] start [int] Index to start searching from.
 * @return [int] The index, or -1 when absent.
 */
int findInArgv( const std::string& toFind, int argc, char** argv, int start = 0 );
/**
 * @brief Returns the first index whose token equals @p prefix followed by one of @p toFind.
 * @param[in] toFind [const std::vector<std::string>&] TODO
 * @param[in] argc [int] TODO
 * @param[in,out] argv [char**] TODO
 * @param[in] start [int] TODO
 * @param[in] prefix [const std::string&] TODO
 * @return [int] TODO
 */
int findInArgv( const std::vector<std::string>& toFind, int argc, char** argv, int start = 0, const std::string& prefix = "" );

/**
 * @brief Finds the last argv token equal to @p toFind, or matching any of @p toFind.
 * @param[in] toFind [const std::string&] TODO
 * @param[in] argc [int] TODO
 * @param[in,out] argv [char**] TODO
 * @return [int] The index, or -1.
 * @note An imported runstring is prepended to the CLI, so the last occurrence is the effective
 * value. Accumulating flags still iterate with the first-match findInArgv.
 */
int findInArgvLast( const std::string& toFind, int argc, char** argv );
/**
 * @brief Returns the last index matching @p prefix followed by one of @p toFind.
 * @param[in] toFind [const std::vector<std::string>&] TODO
 * @param[in] argc [int] TODO
 * @param[in,out] argv [char**] TODO
 * @param[in] prefix [const std::string&] TODO
 * @return [int] TODO
 */
int findInArgvLast( const std::vector<std::string>& toFind, int argc, char** argv, const std::string& prefix = "" );

/**
 * @brief Quotes @p value for a runstring line when it would otherwise split, comment out or vanish.
 * A lone backslash does not force quoting, so Windows paths stay terse; inside
 * quotes backslashes are doubled and quotes escaped, otherwise the tokeniser would
 * read `\"` as a closing quote or a trailing `\` as escaping the delimiter.
 * @param[in] value [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string quoteArg( const std::string& value );

/**
 * @brief Splits one line into tokens, honouring double quotes and `#` comments.
 * @param[in] line [const std::string&] TODO
 * @return [std::vector<std::string>] TODO
 * @note Whitespace separated, with double-quoted segments kept whole and `#` outside quotes
 * starting a comment.
 */
std::vector<std::string> tokenizeConfigLine( const std::string& line );

/**
 * @brief Flattens a multi-line runstring into argv-style tokens, one bare " " separator per line.
 * @param[in] text [const std::string&] TODO
 * @return [std::vector<std::string>] TODO
 * @note The --jit, --autotune and --output keyword blocks rely on the separator tokens.
 */
std::vector<std::string> tokenizeRunstring( const std::string& text );

/**
 * @brief Matches a case-insensitive pattern with `*` and `?` wildcards.
 * @param[in] pattern [const std::string&] TODO
 * @param[in] text [const std::string&] TODO
 * @return [bool] TODO
 * @note Iterative backtracking, so a pathological pattern cannot blow the stack.
 */
bool globMatch( const std::string& pattern, const std::string& text );

/**
 * @brief End index of a keyword block: the tokens after a flag up to the next dash-prefixed one.
 * A dash-prefixed token ends the block unless strtod consumes a complete number, so
 * values such as @c -4, @c -0.1 and bare @c - (stdin) stay inside the block; otherwise
 * a negative value would silently truncate it and drop the following keywords.
 * @param[in] argc [int] TODO
 * @param[in,out] argv [char**] TODO
 * @param[in] begin [int] First index of the block, usually flag index + 1.
 * @return [int] One past the last token belonging to the block.
 */
int keywordBlockEnd( int argc, char** argv, int begin );

/**
 * @brief Matches one keyword inside a keyword block and advances @p index past what it consumed.
 * @param[in,out] argv [char**] TODO
 * @param[in] argc [const int] Upper bound for reads; pass the block end from keywordBlockEnd so a keyword missing
 * its value cannot swallow the next flag.
 * @param[in,out] index [int&] TODO
 * @param[in] keyword [const std::string&] TODO
 * @param[in,out] out [PHOENIX::Type::real&] TODO
 * @param[in] log_prefix [const std::string&] Prepended to the keyword for the "Read input" log line.
 * @return [bool] false with @p index untouched when @p keyword does not match, so a caller can chain
 * matchers with else-if. The bool overload matches a bare toggle keyword.
 */
bool matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, PHOENIX::Type::real& out, const std::string& log_prefix = "" );
/**
 * @brief Reads an integer value through the real overload.
 * @param[in,out] argv [char**] TODO
 * @param[in] argc [const int] TODO
 * @param[in,out] index [int&] TODO
 * @param[in] keyword [const std::string&] TODO
 * @param[in,out] out [int&] TODO
 * @param[in] log_prefix [const std::string&] TODO
 * @return [bool] TODO
 */
bool matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, int& out, const std::string& log_prefix = "" );
/**
 * @brief Reads a string value for @p keyword and advances @p index past it.
 * @param[in,out] argv [char**] TODO
 * @param[in] argc [const int] TODO
 * @param[in,out] index [int&] TODO
 * @param[in] keyword [const std::string&] TODO
 * @param[in,out] out [std::string&] TODO
 * @param[in] log_prefix [const std::string&] TODO
 * @return [bool] TODO
 */
bool matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, std::string& out, const std::string& log_prefix = "" );
/**
 * @brief Bare toggle matchKeyword overload; see above.
 * @param[in,out] argv [char**] TODO
 * @param[in] argc [const int] TODO
 * @param[in,out] index [int&] TODO
 * @param[in] keyword [const std::string&] TODO
 * @param[in,out] out [bool&] TODO
 * @return [bool] TODO
 */
bool matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, bool& out );

/**
 * @brief Parses the token at @p index as a real, logging what was read.
 * @param[in,out] arguments [char**] TODO
 * @param[in] argc [const int] TODO
 * @param[in] name [const std::string] Only used for the log line.
 * @param[in,out] index [int&] TODO
 * @return [PHOENIX::Type::real] TODO
 * @note Exits the process with a message when the token is not a number.
 */
PHOENIX::Type::real getNextInput( char** arguments, const int argc, const std::string name, int& index );
/**
 * @brief Reads the token at @p index as a string, logging what was read.
 * @param[in,out] arguments [char**] TODO
 * @param[in] argc [const int] TODO
 * @param[in] name [const std::string] TODO
 * @param[in,out] index [int&] TODO
 * @return [std::string] TODO
 */
std::string getNextStringInput( char** arguments, const int argc, const std::string name, int& index );

template <typename T>
/**
 * @brief Formats @p t with scientific notation outside the type's precision, fixed otherwise.
 * @tparam T TODO
 * @param[in] t [T] TODO
 * @return [std::string] TODO
 */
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

}

namespace PHOENIX {

/**
 * @brief Thrown by fatal() after the message has already been printed.
 * @note A distinct type so the top-level handler prints each failure once.
 */
class FatalError : public std::runtime_error {
   public:
    /**
     * @brief Constructs from the already-printed failure description.
     * @param[in] what [const std::string&] TODO
     */
    explicit FatalError( const std::string& what ) : std::runtime_error( what ) {}
};

/**
 * @brief Reports an unrecoverable device or API failure and aborts the run.
 * @param[in] message [const std::string&] TODO
 * @throws FatalError TODO
 */
[[noreturn]] inline void fatal( const std::string& message ) {
    PHOENIX::print::error( message, PHOENIX::print::Style::ColorText );
    throw FatalError( message );
}

}
