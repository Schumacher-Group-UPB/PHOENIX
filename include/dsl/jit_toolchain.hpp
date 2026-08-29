#pragma once

// The JIT toolchain identity: where the compilers live, what device they target
// and which cache generation they belong to.
//
// Split out of the CUDA JIT compiler (backend/cuda/jit_compiler.hpp) so a
// backend-neutral, host-compiled translation unit (KernelRuntime) can name a
// JitToolchain without pulling in <nvrtc.h> / <cuda.h> through that header.

#include <string>

namespace PHOENIX::DSL {

struct JitToolchain {
    std::string slangc;        // path to slangc (PHOENIX_SLANGC)
    std::string prelude_dir;   // -I include path to the complex prelude
    std::string work_dir;      // scratch directory for slangc outputs
    std::string arch_flag;     // e.g. "-arch=sm_86" (matches the runtime device)
    std::string cuda_include;  // CUDA toolkit include dir (needed for the half path)
    // Disk-cache identity: the running device + driver, filled by the
    // KernelRuntime backend probe. Empty in test toolchains (no caching there).
    std::string device_name;
    std::string driver_version;
    bool quiet = true;         // suppress the slangc command echo
};

} // namespace PHOENIX::DSL
