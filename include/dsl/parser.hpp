#pragma once

// B234 subplan 13: hand-written parser for the DSL kernel metadata block
// (D-17/D-24). Turns the `-- Input --` / `-- Output --` / `-- Kernel --`
// sections into the metadata model; the body is stored verbatim (the parser
// does NOT interpret math). Throws std::runtime_error with line-numbered
// messages on malformed metadata.

#include <string>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

// Parse a DSL kernel source text into the metadata model. `name` is used in
// error messages (typically the file or logical kernel name).
DslSource parseDslSource( const std::string& text, const std::string& name = {} );

} // namespace PHOENIX::DSL
