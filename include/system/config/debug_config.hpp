#pragma once

#include <string>

namespace PHOENIX {

/**
 * @file debug_config.hpp
 * @brief `--jit debug` JIT-pipeline inspection configuration.
 */

/**
 * @brief `--jit debug [kernels [<glob>]] [path <dir>] [stdout] [cuda] [asm]`.
 *
 * Developer inspection of the JIT pipeline. `kernels` dumps every DSL kernel
 * exactly as it is handed to the JIT compiler — the emitted Slang source, with
 * geometry, feature flags and baked scalars already substituted — so what you
 * read is what gets compiled. `cuda` additionally dumps slangc's CUDA
 * translation of it. `asm` additionally dumps the backend's assembly: on CUDA
 * NVRTC's PTX plus the SASS disassembled from it, on Vulkan the disassembled
 * SPIR-V. The optional glob filters by kernel family or entry name ("sum*",
 * "gp_scalar*").
 *
 * Dumping happens once per distinct kernel (at compile time, on cache miss), not
 * per launch, so it costs nothing after the first step.
 */
struct DebugConfig {
    bool        dump_kernels = false;  ///< `--jit debug kernels`.
    bool        dump_cuda    = false;  ///< Also write slangc's CUDA output.
    bool        dump_asm     = false;  ///< Also write the backend assembly (PTX/SASS or SPIR-V asm).
    bool        to_stdout    = false;  ///< Also print the source to the console.
    std::string filter;                ///< Glob on family/entry name ("" = all).
    std::string path;                  ///< Output dir override ("" = <--path>/debug/kernels/).

    /** @brief True when kernel dumping was requested. */
    bool any() const {
        return dump_kernels;
    }
};

} // namespace PHOENIX
