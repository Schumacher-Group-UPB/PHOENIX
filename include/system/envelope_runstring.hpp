#pragma once

/**
 * @file envelope_runstring.hpp
 * @brief The single text path between envelopes and `--envelope` runstring clauses.
 *
 * Every place that writes an envelope into a runstring (the full-run runstring, project saves, the
 * GUI's run-string staging, presets) goes through clause() / clauses(), and every place that reads
 * the clauses back goes through parseSlots() / parseClause(), so the grammar has one writer and one
 * reader.
 */

#include <string>
#include <vector>

#include "system/definition/envelope_registry.hpp"
#include "system/envelope.hpp"

namespace PHOENIX::EnvelopeText {

/**
 * @brief Writes one envelope as `--envelope <slots> ...` clause lines, one line per spatial term.
 * @param[in] envelope [const Envelope&] Finalized envelope to write.
 * @param[in] slots [const std::vector<std::string>&] Slots the envelope applies to. More than one slot is
 * written as a single joint clause `a+b`, which the parser reads back as the same envelope on every named slot.
 * @return [std::string] Newline-terminated clause lines; empty when the envelope has no terms or @p slots is empty.
 */
std::string clause( const Envelope& envelope, const std::vector<std::string>& slots );

/**
 * @brief Writes every non-empty slot of a registry as `--envelope` clauses.
 * Slots holding textually identical envelopes are merged into one joint `a+b` clause, in the position
 * of the first of them, so a shared TE/TM drive round-trips as one clause.
 * @param[in] registry [const System::EnvelopeRegistry&] Registry whose slots are written, in declaration order.
 * @return [std::string] Newline-terminated clause lines; empty when every slot is empty.
 */
std::string clauses( const System::EnvelopeRegistry& registry );

/**
 * @brief Reads every `--envelope <slot>[+<slot>...] ...` block of an argument vector into a registry.
 * Each named slot receives its own envelope built from the block; a slot given in several blocks stacks
 * the terms in order. Slots that are not named are left untouched.
 * @param[in] argc [int] Argument count.
 * @param[in] argv [char**] Argument vector.
 * @param[in,out] registry [System::EnvelopeRegistry&] Registry whose envelopes are replaced.
 * @param[in] system_name [const std::string&] Active system name, for the unknown-slot message.
 * @throws std::runtime_error When a slot name is missing or undeclared, or a block is malformed.
 */
void parseSlots( int argc, char** argv, System::EnvelopeRegistry& registry, const std::string& system_name );

/**
 * @brief Parses clause text into an envelope without touching any registry.
 * Never exits the process: every problem is returned as a message.
 * @param[in] text [const std::string&] One or more `--envelope <slots> ...` lines naming the same slots. Blank lines and `#` comments are skipped.
 * @param[out] slots [std::vector<std::string>&] Receives the slots named by the clause, in written order.
 * @param[out] out [Envelope&] Receives the finalized envelope.
 * @param[out] error [std::string&] Receives the reason on failure.
 * @return [bool] true when the text holds a valid, non-empty envelope.
 */
bool parseClause( const std::string& text, std::vector<std::string>& slots, Envelope& out, std::string& error );

/**
 * @brief Splits a slot specification `a+b+c` into its slot names.
 * @param[in] spec [const std::string&] Slot specification as written after `--envelope`.
 * @return [std::vector<std::string>] Non-empty slot names in written order.
 */
std::vector<std::string> splitSlots( const std::string& spec );

}
