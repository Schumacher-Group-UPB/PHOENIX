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
 * @brief Canonical `--initRandom` distribution names, in the order `--help` lists them.
 * @note The parser also accepts `flat`, `gaussian` and `correlated` as synonyms.
 */
inline constexpr const char* kInitNoiseTypes[] = { "uniform", "gauss", "perlin" };

/**
 * @brief Components the analysis trackers accept after `comp`, in `--help` order.
 * @note `--trackMode` accepts only the first four.
 */
inline constexpr const char* kTrackComponents[] = { "abs", "abs2", "re", "im", "arg" };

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

/**
 * @brief Parses the times of an `at` clause: `<t>... [exactly]`, with `at` already consumed.
 * Each time is a number with a unit (`fs`, `ps`, `ns`, `us`, `ms`, `s`; a bare number is ps) or a
 * percentage of the run (`50%`). The list ends at the first token that does not start like a
 * number, so a following keyword (`every`, a channel, `exactly`) is left for the caller.
 * @param[in] argv [char**] Argument vector.
 * @param[in] i [int] Index of the first time token.
 * @param[in] end [int] One past the last token of the enclosing keyword block.
 * @param[in] what [const std::string&] Flag name used in error messages, for example `--process stability`.
 * @param[in,out] out [std::vector<AtTime>&] The parsed entries are appended; a trailing `exactly` marks the entries of this clause exact.
 * @return [int] Index of the first token after the clause.
 * @throws std::runtime_error on no time, a negative time, a percentage outside 0 to 100, or a wall-clock or iteration unit.
 */
int parseAtClause( char** argv, int i, int end, const std::string& what, std::vector<AtTime>& out );

/**
 * @brief Parses the text of an `at` field (GUI field, registry row): times and `exactly`, with optional `at` words between groups.
 * @param[in] text [const std::string&] Whitespace-separated text such as `5ps 50% exactly`; empty text is an empty list.
 * @param[out] out [std::vector<AtTime>&] The parsed list; untouched when the text is malformed.
 * @return [bool] false when the text is not a valid `at` list.
 */
bool parseAtText( const std::string& text, std::vector<AtTime>& out );

/**
 * @brief Closest candidate to @p word by edit distance, for "did you mean" hints.
 * @param[in] word [const std::string&] The mistyped word.
 * @param[in] candidates [const std::vector<std::string>&] Valid spellings.
 * @return [std::string] The nearest candidate, or an empty string when the word is shorter than 3 characters or none is within a third of its length (at least 1 edit).
 */
std::string closestMatch( const std::string& word, const std::vector<std::string>& candidates );

/**
 * @brief Rejects every dash-prefixed top-level token that no parser consumes.
 * Valid names are the registry keys and aliases (with one or two leading dashes) plus the
 * internal flags. Values (including negative numbers), system parameters after `--system <name>`
 * and keyword-block contents are not dash-prefixed and so never reach the check. The token after an
 * envelope `expr` keyword is the formula, which may start with a minus sign, and is never checked.
 * @param[in] argc [int] Argument count.
 * @param[in] argv [char**] Argument vector.
 * @throws UsageError Naming the first unknown flag, with a "did you mean" suggestion when one is close.
 */
void rejectUnknownFlags( int argc, char** argv );

}
