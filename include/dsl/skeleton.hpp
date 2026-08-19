#pragma once

// B234 subplan 13: per-backend fixed skeleton templates (D-25). The skeleton
// is the launch/indexing scaffolding (thread index, subgrid+halo addressing,
// bounds check, row stride) the DSL body is injected into. The body is
// verbatim Slang; only the metadata-derived pieces (matrix buffer params, the
// per-kernel Arguments struct, baked defines) are generated.
//
// The skeleton exposes the reserved body-visible names `i` (padded-subgrid
// index), `row_stride` (padded row width) and `stage_stride` (padded area,
// subgrid_N2_with_halo).

#include <map>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"
#include "dsl/substitution.hpp"

namespace PHOENIX::DSL {

enum class SkeletonBackend { CUDA }; // Vulkan arrives in subplan 21

struct SkeletonOutput {
    std::string source;                    // complete emitted Slang source
    std::vector<ParamSpec> params;         // ordered kernel params (matrices + Arguments)
    std::map<std::string, std::string> defines; // name -> replacement text (geometry + baked scalars)
};

// Assemble the full Slang source for `backend`: prelude include, baked defines,
// Arguments struct, entry signature, addressing prologue and the (already
// substituted) body. Throws std::runtime_error for an unimplemented backend.
SkeletonOutput emitSkeleton( SkeletonBackend backend, const std::string& kernel_name,
                             const ResolvedBindings& bindings, const EmitConfig& cfg,
                             const std::string& body );

} // namespace PHOENIX::DSL
