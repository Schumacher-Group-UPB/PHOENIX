#pragma once

#include <string>

namespace PHOENIX {

// --debug [kernels [<glob>]] [path <dir>] [stdout] [cuda]
//
// Developer inspection of the JIT pipeline. `kernels` dumps every DSL kernel
// exactly as it is handed to the JIT compiler — the emitted Slang source,
// with geometry, feature flags and baked scalars already substituted — so the
// thing you read is the thing that gets compiled. `cuda` additionally dumps
// slangc's CUDA translation of it. The optional glob filters by kernel family
// or entry name ("sum*", "gp_scalar*").
//
// Dumping happens once per distinct kernel (at compile time, on cache miss),
// not per launch, so it costs nothing after the first step.
struct DebugConfig {
    bool        dump_kernels = false;  // --debug kernels
    bool        dump_cuda    = false;  // also write slangc's CUDA output
    bool        to_stdout    = false;  // also print the source to the console
    std::string filter;                // glob on family/entry name ("" = all)
    std::string path;                  // output dir override ("" = <--path>/debug/kernels/)

    bool any() const {
        return dump_kernels;
    }
};

} // namespace PHOENIX
