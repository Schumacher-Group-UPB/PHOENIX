#pragma once

/**
 * @file parser.hpp
 * @brief Hand-written parser for the DSL kernel metadata block.
 *
 * Turns the `-- Input --` / `-- Output --` / `-- Shared --` / `-- Kernel --`
 * sections into the metadata model. The body is stored verbatim: the parser does
 * not interpret math. Malformed metadata throws std::runtime_error with a
 * line-numbered message.
 */

#include <map>
#include <string>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Parses a DSL kernel source text into the metadata model.
 * The body is stored verbatim: the parser never interprets math, and everything up to
 * the `-- Kernel --` marker is metadata. A matrix may appear in both Input and Output
 * (inout); every other name must be unique.
 * @param[in] text [const std::string&] DSL kernel source text.
 * @param[in] name [const std::string&] Used in error messages (typically the file or logical kernel name).
 * @param[in] aliases [const std::map<std::string, std::string>*] Optional `EmitConfig::type_aliases` table: a declaration whose
 *        type position is an alias token (`$T`) gets the alias's type-list text
 *        before any validation. nullptr or an alias-free source skips alias
 *        resolution; an unresolvable alias throws like any other metadata error.
 * @throws std::runtime_error On any malformed metadata; the message is prefixed with `name:line`.
 * @return [DslSource] Declarations and the verbatim body.
 */
DslSource parseDslSource( const std::string& text, const std::string& name = {},
                          const std::map<std::string, std::string>* aliases = nullptr );

}
