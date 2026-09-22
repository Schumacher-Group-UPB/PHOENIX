#pragma once

/**
 * @file substitution.hpp
 * @brief The name->index / name->immediate substitution pass.
 *
 * Resolves each declared name to a concrete type and binding, then rewrites the
 * verbatim body so unbaked scalars read `arguments.<member>[index]` while baked
 * scalars keep their name (a #define supplies the value at compile time). The
 * body tokenizer skips comments, string literals and member accesses after `.`
 * so substitution is textually safe.
 */

#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Resolve a declared type list against the run's precision ceiling.
 *
 * Picks the highest declared type the ceiling permits. Ints ignore the fp
 * ceiling. When every declared type sits above the ceiling the lowest declared
 * type is kept rather than refusing — the ceiling is a max, the declaration is a
 * floor.
 * @param declared  accepted types, highest first.
 * @param ceiling   the run's precision ceiling.
 * @param name      used in error messages.
 * @return the selected type.
 */
VectorType resolveType( const std::vector<VectorType>& declared, PrecisionCeiling ceiling,
                        const std::string& name = {} );

/**
 * @brief True when @p s is a safe numeric literal for textual injection.
 *
 * Accepts a signed or unsigned integer or decimal/hex-float literal, optionally
 * with a C/C++ suffix, and nothing else (no newlines, comments, quotes, `#`,
 * parens, ...). A complex pair "re , im" (two numeric literals separated by one
 * comma) is also accepted so complex scalars bake as `complex<T>(re, im)`.
 */
bool isValidBakedLiteral( const std::string& s );

/** @brief The resolved bindings for one kernel. */
struct ResolvedBindings {
    std::vector<Binding> scalars;            ///< scalar declarations in order
    std::vector<Binding> matrices;           ///< matrix bindings (deduped inout)
    std::vector<Binding> shared;             ///< -- Shared -- groupshared storage
    std::vector<VectorType> used_vectors;    ///< canonical order, vectors referenced by unbaked scalars
};

/**
 * @brief Build bindings for every declared name.
 *
 * Scalar indices are assigned per vector in declaration order; baked scalars
 * carry the validated literal and no index. Matrices bind by name to the emitted
 * buffer params (no index).
 * @throws std::runtime_error on invalid baked literals or unresolvable precision.
 */
ResolvedBindings resolveBindings( const DslSource& src, const EmitConfig& cfg );

/**
 * @brief Rewrite the body: unbaked scalar names -> `arguments.<member>[index]`.
 *
 * Baked scalars and matrix names are left as-is (baked names resolve via
 * #define, matrices bind via the buffer params). Comments, string literals and
 * `.`-member accesses are left untouched.
 */
std::string substituteBody( const std::string& body, const ResolvedBindings& r );

} // namespace PHOENIX::DSL
