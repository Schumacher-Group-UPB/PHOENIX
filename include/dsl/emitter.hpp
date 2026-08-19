#pragma once

// B234 subplan 13: kernel emitter. Single responsibility: orchestrate the
// pipeline parse -> resolve/substitute -> skeleton into a complete `DslKernel`
// (emitted Slang source + the introspectable binding/param records the JIT
// launcher and subplan 14 consume), and format the text debug report.

#include <string>

#include "dsl/kernel_format.hpp"
#include "dsl/skeleton.hpp"
#include "dsl/substitution.hpp"

namespace PHOENIX::DSL {

// Emit from an already-parsed metadata model.
DslKernel emitKernel( const DslSource& src, const EmitConfig& cfg,
                      SkeletonBackend backend = SkeletonBackend::CUDA );

// Emit from raw DSL source text (parses it first). `name` is used in error
// messages. The kernel name comes from `cfg.kernel_name`.
DslKernel emitKernel( const std::string& source_text, const std::string& name,
                      const EmitConfig& cfg, SkeletonBackend backend = SkeletonBackend::CUDA );

// Text debug report (subplan 13 requirement): precision profile, per-name
// declared -> selected -> vector/index or baked literal, bake set, and the
// full emitted kernel source before compilation.
std::string debugReport( const DslKernel& kernel );

} // namespace PHOENIX::DSL
