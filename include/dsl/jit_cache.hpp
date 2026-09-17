#pragma once

// The JIT disk cache (include/dsl/jit_cache.hpp + source/dsl/jit_cache.cpp).
//
// Persistent PTX store under ~/.cache/phoenix/ (override with PHOENIX_CACHE_DIR).
// A cache hit loads the PTX directly (cuModuleLoadData) and skips slangc +
// NVRTC entirely, so a second run of the same configuration starts fast and a
// baked-parameter edit that reverts to a previously-compiled value never
// recompiles. Host-only, no CUDA types, thread-safe (the async JIT worker and
// the solver thread share one instance).
//
// Failures are best-effort: an unwritable cache directory or a corrupt entry
// never breaks a run — load() reports a miss, store() stays silent.

#include <mutex>
#include <string>

#include "dsl/hash.hpp"

namespace PHOENIX::DSL {

// Bump when the DSL emitters, the Slang prelude or the slangc invocation change
// in a way that alters generated kernels. Part of the disk-cache identity — a
// stale PTX produced by an older generator must never be served.
inline constexpr const char* kDslGeneratorVersion = "2026-09-16.2";

// The toolchain half of the cache identity: backend + arch + device + driver +
// generator version. Centralized here so the compiler (JitCompiler) and the
// solver (KernelRuntime) build the exact same tag.
//
// `backend` must be the compiled artifact's kind ("cuda" for PTX, "spirv" for a
// SPIR-V module — see DSL::slangTargetName). It is the first field precisely so
// that two backends compiling the SAME emitted source on the same machine can
// never be served each other's artifact.
inline std::string jitToolchainTag( const std::string& backend, const std::string& arch_flag,
                                    const std::string& device_name, const std::string& driver_version ) {
    return backend + "|" + arch_flag + "|" + device_name + "|" + driver_version + "|" + kDslGeneratorVersion;
}

class JitCache {
   public:
    JitCache();
    explicit JitCache( std::string dir ); // explicit directory (tests)

    // Stable cache identity: hash of the emitted source — which embeds the
    // baked values, feature flags, geometry and precision — plus the toolchain
    // tag. Any codegen-affecting change yields a new key.
    static std::string keyFor( const std::string& source, const std::string& toolchain_tag );

    // `--jit alwaysrecompile`: make every load() report a miss, so the run
    // compiles its kernels from source instead of reusing stored PTX. store()
    // still runs, refreshing the entries this run rebuilt. Set once, before the
    // compile workers start. (`--jit nocache` is expressed by not creating a
    // JitCache at all.)
    void setBypassLoad( bool bypass ) { bypass_load_ = bypass; }

    // Load a previously stored PTX; false on miss / missing file / empty entry /
    // bypass (see setBypassLoad).
    bool load( const std::string& key, std::string& out_ptx ) const;

    // Store the PTX atomically (tmp file + rename). Best-effort, never throws.
    void store( const std::string& key, const std::string& ptx );

    // Generic text-blob store/load in the same cache directory (subplan 19's
    // autotuning result, A2 metadata, ...). Same atomic tmp+rename write and
    // best-effort semantics as store/load, but a distinct file extension so a
    // tuning record can never be mistaken for (or overwrite) a PTX entry. Not
    // affected by setBypassLoad (that flag is about recompiling kernels).
    bool loadText( const std::string& key, std::string& out ) const;
    void storeText( const std::string& key, const std::string& text );

    const std::string& dir() const { return dir_; }

   private:
    // Atomic write / read for the given file extension (".ptx" / ".tune").
    void storeFile( const std::string& key, const std::string& content, const char* ext );
    bool loadFile( const std::string& key, std::string& out, const char* ext ) const;

    std::string dir_;
    bool bypass_load_ = false;
    mutable std::mutex mutex_;
};

} // namespace PHOENIX::DSL
