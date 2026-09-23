#pragma once

/**
 * @file jit_cache.hpp
 * @brief Persistent on-disk JIT cache.
 *
 * Stores PTX (and small text blobs) under `~/.cache/phoenix/` (override with
 * `PHOENIX_CACHE_DIR`). A cache hit loads the PTX directly and skips slangc +
 * NVRTC entirely, so a second run of the same configuration starts fast and a
 * baked-parameter edit that reverts to a previously-compiled value never
 * recompiles. Host-only (no CUDA types); thread-safe because the async JIT
 * worker and the solver thread share one instance.
 *
 * Failures are best-effort: an unwritable cache directory or a corrupt entry
 * never breaks a run — load() reports a miss, store() stays silent.
 */

#include <mutex>
#include <string>

#include "dsl/hash.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Generator version, part of the disk-cache identity.
 *
 * Bump when the DSL emitters, the Slang prelude or the slangc invocation change
 * in a way that alters generated kernels, so a stale PTX produced by an older
 * generator is never served.
 */
inline constexpr const char* kDslGeneratorVersion = "2026-09-23.1";

/**
 * @brief Build the toolchain half of the cache identity.
 *
 * backend + arch + device + driver + generator version, centralized here so the
 * compiler and the solver build the exact same tag.
 *
 * @param backend         the compiled artifact's kind ("cuda" for PTX, "spirv"
 *                        for a SPIR-V module). First field so two backends
 *                        compiling the same emitted source on the same machine
 *                        can never be served each other's artifact.
 * @param arch_flag       the target architecture flag, e.g. "-arch=sm_86".
 * @param device_name     the running device name.
 * @param driver_version  the running driver version.
 */
inline std::string jitToolchainTag( const std::string& backend, const std::string& arch_flag,
                                    const std::string& device_name, const std::string& driver_version,
                                    const std::string& prelude_hash = {} ) {
    return backend + "|" + arch_flag + "|" + device_name + "|" + driver_version + "|" + kDslGeneratorVersion
           + "|" + prelude_hash;
}

/**
 * @brief Content hash of the Slang prelude files slangc `-I`s (complex.slang,
 *        philox.slang), for the disk-cache identity.
 *
 * The emitted kernel source text contains `#include "complex.slang"` but not the
 * prelude body, so the source hash alone cannot invalidate a cached PTX when the
 * prelude changes. Folded into jitToolchainTag() instead. Reads through
 * @p prelude_dir; returns an empty string when the directory/files are missing
 * (the cache key then simply omits the field — one guaranteed miss, never a
 * stale hit).
 *
 * @param prelude_dir  the `-I` directory handed to slangc (JitToolchain::prelude_dir).
 */
std::string jitPreludeHash( const std::string& prelude_dir );

/**
 * @brief Thread-safe persistent cache of compiled artifacts and small text blobs.
 *
 * Cache identity is the hash of the emitted source (which embeds baked values,
 * feature flags, geometry and precision) plus the toolchain tag, so any
 * codegen-affecting change yields a new key.
 */
class JitCache {
   public:
    /** @brief Construct a cache rooted at the default directory. */
    JitCache();
    /**
     * @brief Construct a cache rooted at an explicit directory.
     * @param dir  directory to use (tests).
     */
    explicit JitCache( std::string dir );

    /**
     * @brief Compute the stable cache key for an emitted source + toolchain.
     * @param source         emitted Slang source text.
     * @param toolchain_tag  the tag from jitToolchainTag().
     */
    static std::string keyFor( const std::string& source, const std::string& toolchain_tag );

    /**
     * @brief `--jit alwaysrecompile`: make every load() report a miss.
     *
     * store() still runs, refreshing the entries this run rebuilt. Set once,
     * before the compile workers start. (`--jit nocache` is expressed by not
     * creating a JitCache at all.)
     * @param bypass  true to ignore stored entries on load.
     */
    void setBypassLoad( bool bypass ) { bypass_load_ = bypass; }

    /**
     * @brief Load a previously stored PTX.
     * @param key      cache key from keyFor().
     * @param out_ptx  receives the PTX on a hit.
     * @return false on miss, missing file, empty entry or bypass (see setBypassLoad).
     */
    bool load( const std::string& key, std::string& out_ptx ) const;

    /**
     * @brief Store PTX atomically (tmp file + rename). Best-effort, never throws.
     * @param key  cache key.
     * @param ptx  the PTX text to store.
     */
    void store( const std::string& key, const std::string& ptx );

    /**
     * @brief Load a generic text blob from the same cache directory.
     *
     * Uses a distinct file extension from PTX so a tuning record can never be
     * mistaken for (or overwrite) a PTX entry. Not affected by setBypassLoad
     * (that flag is about recompiling kernels).
     * @param key  cache key.
     * @param out  receives the text on a hit.
     * @return false on miss.
     */
    bool loadText( const std::string& key, std::string& out ) const;

    /**
     * @brief Store a generic text blob (same atomic, best-effort semantics as store()).
     * @param key   cache key.
     * @param text  the text to store.
     */
    void storeText( const std::string& key, const std::string& text );

    /** @brief The cache directory this instance is rooted at. */
    const std::string& dir() const { return dir_; }

   private:
    /** @brief Atomic write of @p content for @p key under file extension @p ext. */
    void storeFile( const std::string& key, const std::string& content, const char* ext );
    /** @brief Read the entry for @p key with file extension @p ext into @p out. */
    bool loadFile( const std::string& key, std::string& out, const char* ext ) const;

    std::string dir_;                    ///< cache directory this instance is rooted at.
    bool bypass_load_ = false;           ///< --jit alwaysrecompile: ignore stored entries on load.
    mutable std::mutex mutex_;           ///< guards the cache directory operations.
};

} // namespace PHOENIX::DSL
