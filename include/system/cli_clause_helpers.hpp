/**
 * @file cli_clause_helpers.hpp
 * @brief Token helpers shared by the command-line clause parsers.
 * Used by the clause parsers in source/system/cli/, which are members of SystemParameters
 * declared in system/system_parameters.hpp.
 */
#pragma once

#include <cstddef>
#include <string>
#include <vector>
#include "system/cadence.hpp"

namespace PHOENIX::cli {

/**
 * @brief True for the config file's bare `" "` line-separator token.
 * readConfigFromFile() appends one token per config line. It is not
 * dash-prefixed, so keyword loops must skip it instead of ending the block on
 * it, or a keyword written on its own config line would be reported as unknown.
 * @param[in] token [const char*] Argument token; a null pointer counts as empty.
 * @return [bool] true when the token is empty or only spaces and tabs.
 */
bool isBlockSeparator( const char* token );

/**
 * @brief Splits a comma- or space-separated selection token and appends the parts.
 * @param[in,out] dst [std::vector<std::string>&] Receives the non-empty parts, in order.
 * @param[in] tok [const std::string&] Token such as `mat,scalar`.
 */
void appendSelectionToken( std::vector<std::string>& dst, const std::string& tok );

/**
 * @brief Parses a byte size such as `512mb` or `1g`.
 * @param[in] s [const std::string&] Number with an optional `b`, `k[b]`, `m[b]` or `g[b]` suffix.
 * @return [size_t] Bytes, or 0 for an unknown suffix so the caller can fall back.
 */
size_t parseSizeBytes( const std::string& s );

/**
 * @brief Default host thread count, leaving one core for the solver and the OS.
 * @return [unsigned] 1 on a single-core or unknown machine, never 0.
 */
unsigned defaultOmpThreads();

/**
 * @brief Parses an `[every] <X>[unit] [unit] [walltime] [exactly] [once]` cadence clause.
 * The leading `every` keyword is optional when the clause starts with a number. Problems
 * are reported as warnings and leave @p found false (or the clause partly consumed), so an
 * unparseable cadence never aborts the run.
 * @param[in] argv [char**] Argument vector.
 * @param[in] i [int] Index of the first token of the clause.
 * @param[in] end [int] One past the last token of the enclosing keyword block.
 * @param[in] what [const char*] Flag name used in warnings, for example `--output`.
 * @param[out] found [bool&] true when a cadence was parsed into @p out.
 * @param[out] out [Cadence&] The parsed cadence; untouched unless @p found is set.
 * @return [int] Index of the first token after the clause.
 */
int parseCadenceClause( char** argv, int i, int end, const char* what, bool& found, Cadence& out );

}
