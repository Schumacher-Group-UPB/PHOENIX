#pragma once

/**
 * @file skeleton.hpp
 * @brief Per-backend fixed skeleton templates.
 *
 * The skeleton is the launch/indexing scaffolding (thread index, subgrid+halo
 * addressing, bounds check, row stride) the DSL body is injected into. The body
 * is verbatim Slang; only the metadata-derived pieces (matrix buffer params,
 * the per-kernel Arguments struct, baked defines) are generated.
 *
 * The skeleton exposes the reserved body-visible names `i` (padded-subgrid
 * index), `row_stride` (padded row width) and `stage_stride` (padded area,
 * subgrid_N2_with_halo).
 */

#include <map>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"
#include "dsl/substitution.hpp"

namespace PHOENIX::DSL {

/** @brief Codegen backend a skeleton is emitted for. */
enum class SkeletonBackend { CUDA };

/** @brief The assembled skeleton: source plus the params/defines it generated. */
struct SkeletonOutput {
    std::string source;                    ///< complete emitted Slang source
    std::vector<ParamSpec> params;         ///< ordered kernel params (matrices + Arguments)
    std::map<std::string, std::string> defines; ///< name -> replacement text (geometry + baked scalars)
};

/**
 * @brief Assemble the full Slang source for @p backend.
 *
 * Emits the prelude include, baked defines, Arguments struct, entry signature,
 * addressing prologue and the (already substituted) body.
 * @param backend      codegen backend.
 * @param kernel_name  the entry-point name.
 * @param bindings     resolved scalar/matrix/shared bindings.
 * @param cfg          emission configuration (geometry, block size, flags, ...).
 * @param body         the substituted kernel body.
 * @return the assembled skeleton.
 * @throws std::runtime_error for an unimplemented backend.
 */
SkeletonOutput emitSkeleton( SkeletonBackend backend, const std::string& kernel_name,
                             const ResolvedBindings& bindings, const EmitConfig& cfg,
                             const std::string& body );

} // namespace PHOENIX::DSL
