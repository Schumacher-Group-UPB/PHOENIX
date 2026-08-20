#pragma once

// B234 subplan 13: the name->index / name->immediate substitution pass (D-28,
// D-46). Single responsibility: resolve each declared name to a concrete type
// and binding, then rewrite the verbatim body so unbaked scalars read
// `arguments.<member>[index]` while baked scalars keep their name (a #define
// supplies the value at compile time). The body tokenizer skips comments,
// string literals and member accesses after `.` so substitution is textually
// safe.

#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

// Resolve a declared type list against the run's precision ceiling: the highest
// declared type the ceiling permits. Refuses (throws std::runtime_error) when
// even the lowest declared type exceeds the ceiling — a declared precision is
// never demoted. Ints ignore the fp ceiling.
VectorType resolveType( const std::vector<VectorType>& declared, PrecisionCeiling ceiling,
                        const std::string& name = {} );

// True when `s` is a safe numeric literal for textual injection (D-46): a
// signed/unsigned integer or decimal/hex-float literal, optionally with a C/C++
// suffix, and nothing else (no newlines, comments, quotes, `#`, parens, ...).
// A complex pair "re , im" (two numeric literals separated by one comma) is also
// accepted so complex scalars bake as `complex<T>(re, im)` (subplan 15).
bool isValidBakedLiteral( const std::string& s );

struct ResolvedBindings {
    std::vector<Binding> scalars;            // scalar declarations in order
    std::vector<Binding> matrices;           // matrix bindings (deduped inout)
    std::vector<Binding> shared;             // -- Shared -- groupshared storage
    std::vector<VectorType> used_vectors;    // canonical order, vectors referenced by unbaked scalars
};

// Build bindings for every declared name. Scalar indices are assigned per
// vector in declaration order; baked scalars carry the validated literal and
// no index. Matrices bind by name to the emitted buffer params (no index).
// Throws std::runtime_error on invalid baked literals or unresolvable
// precision.
ResolvedBindings resolveBindings( const DslSource& src, const EmitConfig& cfg );

// Rewrite the body: every unbaked scalar name becomes
// `arguments.<member>[index]`; baked scalars and matrix names are left as-is
// (baked names resolve via #define, matrices bind via the buffer params).
// Comments, string literals and `.`-member accesses are left untouched.
std::string substituteBody( const std::string& body, const ResolvedBindings& r );

} // namespace PHOENIX::DSL
