#pragma once

/**
 * @file substitution.hpp
 * @brief The name->index and name->immediate substitution pass.
 *
 * Resolves each declared name to a concrete type and binding, then rewrites the
 * verbatim body so unbaked scalars read `arguments.<member>[index]` while baked
 * scalars keep their name and get the value from a `#define`. The body tokenizer
 * skips comments, string literals and member accesses after `.`, so substitution
 * is textually safe.
 */

#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Resolves a declared type list against the run's precision ceiling.
 *
 * Picks the highest declared type the ceiling permits; ints ignore the fp ceiling.
 * When every declared type sits above the ceiling the lowest declared type is kept
 * rather than refusing, since the ceiling is a max and the declaration is a floor.
 * The ceiling is a maximum and the declaration a floor. When every declared type sits
 * above the ceiling the binding keeps its lowest declared type instead of being refused:
 * an always-fp64 declaration must not be demoted, and an fp32-minimum declaration under
 * an fp16 ceiling runs at fp32. The binding cross-check in JitRuntime then requires the
 * real buffer type to match.
 * @param[in] declared [const std::vector<VectorType>&] Accepted types, highest first.
 * @param[in] ceiling [PrecisionCeiling] Run precision ceiling; fp types above it are skipped while integer types are always allowed.
 * @param[in] name [const std::string&] Unused by the selection; present for error reporting symmetry.
 * @return [VectorType] The selected type.
 */
VectorType resolveType( const std::vector<VectorType>& declared, PrecisionCeiling ceiling,
                        const std::string& name = {} );

/**
 * @brief True when @p s is a safe numeric literal for textual injection.
 *
 * Accepts a signed or unsigned integer or decimal/hex-float literal, optionally
 * with a C/C++ suffix, and nothing else: no newlines, comments, quotes, `#` or
 * parens. A complex pair "re , im" (two literals separated by one comma) is also
 * accepted, so complex scalars bake as `complex<T>(re, im)`.
 * @param[in] s [const std::string&] Candidate literal text.
 * @return [bool] True when @p s is one numeric literal or a pair of them separated by one comma.
 */
bool isValidBakedLiteral( const std::string& s );

/**
 * @brief The resolved bindings for one kernel.
 */
struct ResolvedBindings {
    std::vector<Binding> scalars;            ///< scalar declarations in order
    std::vector<Binding> matrices;           ///< matrix bindings (deduped inout)
    std::vector<Binding> shared;             ///< -- Shared -- groupshared storage
    std::vector<VectorType> used_vectors;    ///< canonical order, vectors referenced by unbaked scalars
};

/**
 * @brief Builds the bindings for every declared name.
 *
 * Scalar indices are assigned per vector in declaration order; baked scalars carry
 * the validated literal and no index. Matrices bind by name to the emitted buffer
 * params, with no index.
 * Scalar indices are assigned per vector in canonical order; a baked scalar carries the
 * validated literal and no index. Matrices bind by name to the emitted buffer params and
 * carry no index. A name declared in both Input and Output is emitted once as readwrite,
 * and a pointer-array matrix (`& matrix*`) is always readwrite.
 * @param[in] src [const DslSource&] Parsed declarations.
 * @param[in] cfg [const EmitConfig&] Emission configuration providing the precision ceiling and the bake set.
 * @throws std::runtime_error When a baked value is not a valid literal.
 * @return [ResolvedBindings] Scalar, matrix and shared bindings plus the Arguments vectors in use.
 */
ResolvedBindings resolveBindings( const DslSource& src, const EmitConfig& cfg );

/**
 * @brief Rewrites the body: unbaked scalar names -> `arguments.<member>[index]`.
 *
 * Baked scalars and matrix names are left as-is, the former resolving via
 * #define and the latter via the buffer params. Comments, string literals and
 * `.`-member accesses are left untouched.
 * @param[in] body [const std::string&] Kernel body possibly referencing declared scalar names.
 * @param[in] r [const ResolvedBindings&] Resolved bindings whose scalars are substituted.
 * @return [std::string] Body with each unbaked scalar replaced by its `arguments.<member>[index]` access.
 */
std::string substituteBody( const std::string& body, const ResolvedBindings& r );

/**
 * @brief Replaces every standalone use of the identifier @p name in @p body.
 * Uses the same scanner as substituteBody(): comments, string literals and `.`-member
 * accesses are left untouched, and only whole identifiers match.
 * @param[in] body [const std::string&] Kernel body text.
 * @param[in] name [const std::string&] Identifier to replace.
 * @param[in] replacement [const std::string&] Text written in place of each use.
 * @return [std::string] Body with every use of @p name replaced.
 */
std::string replaceIdentifier( const std::string& body, const std::string& name, const std::string& replacement );

}
