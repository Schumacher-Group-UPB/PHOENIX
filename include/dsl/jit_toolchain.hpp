#pragma once

/**
 * @file jit_toolchain.hpp
 * @brief JIT toolchain identity: where the compilers live, what device they
 *        target and which cache generation they belong to.
 *
 * Backend-neutral and host-safe: a host-compiled translation unit can name a
 * JitToolchain without pulling in `<nvrtc.h>` / `<cuda.h>`.
 */

#include <string>

namespace PHOENIX::DSL {

/**
 * @brief Everything needed to invoke the JIT compiler for one device.
 *
 * Populated by the backend probe; empty device/driver fields mean "no caching"
 * (test toolchains).
 */
struct JitToolchain {
    std::string slangc;        ///< path to slangc (resolved at startup)
    std::string work_dir;      ///< scratch directory for slangc outputs
    std::string arch_flag;     ///< e.g. "-arch=sm_86" (matches the runtime device)
    std::string cuda_include;  ///< CUDA toolkit include dir (needed for the half path)
    /**
     * @brief Disassembler for `--jit debug asm`: nvdisasm on CUDA, spirv-dis on
     * Vulkan. Empty when the tool could not be resolved; the backend then warns
     * and dumps whatever assembly it can still produce without it.
     */
    std::string disassembler;
    /**
     * @brief Disk-cache identity: the running device + driver, filled by the
     * KernelRuntime backend probe. Empty in test toolchains (no caching there).
     */
    std::string device_name;
    std::string driver_version;
    bool quiet = true;         ///< suppress the slangc command echo
};

} // namespace PHOENIX::DSL
