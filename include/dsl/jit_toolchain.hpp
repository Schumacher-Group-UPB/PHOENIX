#pragma once

/**
 * @file jit_toolchain.hpp
 * @brief JIT toolchain identity: where the compilers live, what device they
 *        target and which cache generation they belong to.
 *
 * Backend-neutral and host-safe: a translation unit can name a JitToolchain
 * without pulling in `<nvrtc.h>` or `<cuda.h>`.
 */

#include <string>

namespace PHOENIX::DSL {

/**
 * @brief Everything needed to invoke the JIT compiler for one device.
 *
 * Populated by the backend probe; empty device and driver fields mean "no
 * caching", as in test toolchains.
 */
struct JitToolchain {
    std::string slangc;        ///< path to slangc (resolved at startup)
    std::string work_dir;      ///< scratch directory for slangc outputs
    std::string arch_flag;     ///< e.g. "-arch=sm_86" (matches the runtime device)
    std::string cuda_include;  ///< CUDA toolkit include dir (needed for the half path)
    std::string disassembler; ///< Disassembler for `--jit debug asm`: nvdisasm on CUDA, spirv-dis on Vulkan. Empty when it could not be resolved; the backend then warns and dumps whatever assembly it can still produce.
    std::string device_name; ///< Disk-cache identity: the running device and driver, filled by the backend probe; empty in test toolchains.
    std::string driver_version; ///< Disk-cache identity: driver version string reported by the backend probe; empty in test toolchains.
    bool quiet = true;         ///< suppress the slangc command echo
};

}
