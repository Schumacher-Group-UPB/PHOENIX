#pragma once

/**
 * @file debug_config.hpp
 * @brief `--jit debug` JIT-pipeline inspection configuration.
 */

#include <string>

namespace PHOENIX {

/**
 * @brief `--jit debug [kernels [<glob>]] [path <dir>] [stdout] [cuda] [asm]`.
 * @note Dumps the emitted Slang source once per distinct kernel, on compile, so it costs
 * nothing after the first step.
 */
struct DebugConfig {
    bool        dump_kernels = false;  ///< `--jit debug kernels`.
    bool        dump_cuda    = false;  ///< Also write slangc's CUDA output.
    bool        dump_asm     = false;  ///< Also write the backend assembly (PTX/SASS or SPIR-V asm).
    bool        to_stdout    = false;  ///< Also print the source to the console.
    std::string filter;                ///< Glob on family/entry name ("" = all).
    std::string path;                  ///< Output dir override ("" = <--path>/debug/kernels/).

    /**
     * @brief True when kernel dumping was requested.
     * @return [bool] true when a kernel dump was requested.
     */
    bool any() const {
        return dump_kernels;
    }
};
}
