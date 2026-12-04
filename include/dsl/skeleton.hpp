#pragma once

/**
 * @file skeleton.hpp
 * @brief Per-backend fixed skeleton templates.
 *
 * The skeleton is the launch and addressing scaffolding — thread index, subgrid
 * plus halo addressing, bounds check, row stride — that the DSL body is injected
 * into. Only the metadata-derived pieces are generated: matrix buffer params, the
 * per-kernel Arguments struct and the baked defines.
 *
 * Reserved body-visible names: `i` (padded-subgrid index), `row_stride` (padded
 * row width) and `stage_stride` (padded area, `subgrid_N2_with_halo`).
 */

#include <map>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"
#include "dsl/substitution.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Codegen backend a skeleton is emitted for.
 */
enum class SkeletonBackend { CUDA };

/**
 * @brief The assembled skeleton: source plus the params/defines it generated.
 */
struct SkeletonOutput {
    std::string source;                    ///< complete emitted Slang source
    std::vector<ParamSpec> params;         ///< ordered kernel params (matrices + Arguments)
    std::map<std::string, std::string> defines; ///< name -> replacement text (geometry + baked scalars)
};

/**
 * @brief Assembles the full Slang source for @p backend.
 *
 * Emits the prelude include, baked defines, Arguments struct, entry signature,
 * addressing prologue and the already substituted body.
 * The prelude is baked in rather than `#include`d, so the source is self-contained and
 * needs no include path. Defines for geometry that is absent are skipped, keeping older
 * kernels byte-identical (the parser test pins their text). Parameter order is fixed:
 * input matrices, then output/inout, then the Arguments struct, then the thread id, and
 * groupshared storage must precede the entry point because Slang allows it only at file
 * scope. The Arguments parameter is spelled `uniform` to avoid the E38040 warning Slang
 * would otherwise emit for an implicitly-uniform non-resource parameter. A fused kernel
 * also gets `PHOENIX_FUSED_CPT`, the cells each thread owns in its tile
 * (`ceil(TW * TH / PHOENIX_BLOCK_SIZE)`), as an integer literal so it can size the
 * per-thread arrays of point-local state components.
 * @param[in] backend [SkeletonBackend] Codegen backend; only CUDA is implemented.
 * @param[in] kernel_name [const std::string&] Entry-point name.
 * @param[in] bindings [const ResolvedBindings&] The resolved scalar, matrix and shared bindings.
 * @param[in] cfg [const EmitConfig&] Emission configuration: geometry, block size, flags, ...
 * @param[in] body [const std::string&] Substituted kernel body.
 * @throws std::runtime_error When the backend is not implemented or a baked flag value is not a valid literal.
 * @return [SkeletonOutput] Emitted source, ordered params and the defines it contains.
 */
SkeletonOutput emitSkeleton( SkeletonBackend backend, const std::string& kernel_name,
                             const ResolvedBindings& bindings, const EmitConfig& cfg,
                             const std::string& body );

}
