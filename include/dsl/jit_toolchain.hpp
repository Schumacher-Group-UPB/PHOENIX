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
    std::string slangc;        ///< path to slangc (PHOENIX_SLANGC)
    std::string prelude_dir;   ///< -I include path to the complex prelude
    std::string work_dir;      ///< scratch directory for slangc outputs
    std::string arch_flag;     ///< e.g. "-arch=sm_86" (matches the runtime device)
    std::string cuda_include;  ///< CUDA toolkit include dir (needed for the half path)
    /**
     * @brief Disk-cache identity: the running device + driver, filled by the
     * KernelRuntime backend probe. Empty in test toolchains (no caching there).
     */
    std::string device_name;
    std::string driver_version;
    /**
     * @brief Hash of the Slang prelude files the emitted kernels `#include`
     * ("complex.slang", "philox.slang"). Part of the disk-cache identity: the
     * emitted source text does NOT embed the prelude, so without this a prelude
     * edit would be served stale PTX. Empty when the prelude dir is unreadable
     * (test toolchains / deployed binaries), which only costs one cache miss.
     */
    std::string prelude_hash;
    bool quiet = true;         ///< suppress the slangc command echo
};

} // namespace PHOENIX::DSL
