#pragma once

/**
 * @file parser.hpp
 * @brief Hand-written parser for the DSL kernel metadata block.
 *
 * Turns the `-- Input --` / `-- Output --` / `-- Shared --` / `-- Kernel --`
 * sections into the metadata model; the body is stored verbatim (the parser
 * does NOT interpret math). Throws std::runtime_error with line-numbered
 * messages on malformed metadata.
 */

#include <map>
#include <string>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Parse a DSL kernel source text into the metadata model.
 * @param text     the DSL source.
 * @param name     used in error messages (typically the file or logical kernel name).
 * @param aliases  optional `EmitConfig::type_aliases` table: a declaration whose
 *                 type position is an alias token (`$T`) has the alias's
 *                 type-list text substituted before any validation. Passing
 *                 nullptr (or an alias-free source) skips alias resolution; an
 *                 unresolvable alias throws like any other metadata error.
 * @return the parsed metadata model.
 */
DslSource parseDslSource( const std::string& text, const std::string& name = {},
                          const std::map<std::string, std::string>* aliases = nullptr );

} // namespace PHOENIX::DSL
