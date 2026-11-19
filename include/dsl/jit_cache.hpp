#pragma once

/**
 * @file jit_cache.hpp
 * @brief Persistent on-disk JIT cache of compiled artifacts and small text blobs.
 *
 * Entries live under `~/.cache/phoenix/` (override with `PHOENIX_CACHE_DIR`); a hit
 * loads the PTX directly and skips slangc and NVRTC entirely. Host-only and
 * best-effort: an unwritable directory or corrupt entry never breaks a run —
 * load() reports a miss, store() stays silent. One instance is shared by the
 * async JIT worker and the solver thread, so every access is mutex-guarded.
 */

#include <mutex>
#include <string>

#include "dsl/hash.hpp"

namespace PHOENIX::DSL {

inline constexpr const char* kDslGeneratorVersion = "2026-09-23.2"; ///< Generator version, part of the disk-cache identity. Bump whenever the emitters, the Slang prelude or the slangc invocation change generated output, so stale PTX from an older generator is never served.

/**
 * @brief Builds the toolchain half of the cache identity.
 *
 * backend + arch + device + driver + generator version, centralized here so the
 * compiler and the solver build the exact same tag.
 * The backend comes first so two backends compiling the same emitted source on
 * the same machine can never be served each other's artifact.
 * @param[in] backend [const std::string&] The artifact kind ("cuda" for PTX, "spirv" for a SPIR-V module).
 * @param[in] arch_flag [const std::string&] The target architecture flag, e.g. "-arch=sm_86".
 * @param[in] device_name [const std::string&] Device name part of the tag.
 * @param[in] driver_version [const std::string&] Driver version part of the tag.
 * @return [std::string] Fields joined by '|' in the order backend, arch, device, driver, generator version.
 */
inline std::string jitToolchainTag( const std::string& backend, const std::string& arch_flag,
                                    const std::string& device_name, const std::string& driver_version ) {
    return backend + "|" + arch_flag + "|" + device_name + "|" + driver_version + "|" + kDslGeneratorVersion;
}

/**
 * @brief Thread-safe persistent cache of compiled artifacts and small text blobs.
 *
 * The identity is the hash of the emitted source — which embeds baked values,
 * feature flags, geometry and precision — plus the toolchain tag, so any
 * codegen-affecting change yields a new key.
 */
class JitCache {
   public:
    /**
     * @brief Construct a cache rooted at the default directory.
     */
    JitCache();
    /**
     * @brief Construct a cache rooted at an explicit directory.
     * @param[in] dir [std::string] Directory to use; the tests point this at a scratch path.
     */
    explicit JitCache( std::string dir );

    /**
     * @brief The stable cache key for an emitted source and its toolchain tag.
     * @param[in] source [const std::string&] Emitted kernel source text.
     * @param[in] toolchain_tag [const std::string&] Tag from jitToolchainTag().
     * @return [std::string] 16-digit hex FNV-1a hash of "source|tag".
     */
    static std::string keyFor( const std::string& source, const std::string& toolchain_tag );

    /**
     * @brief `--jit alwaysrecompile`: makes every load() report a miss.
     *
     * store() still runs, refreshing the entries this run rebuilt. Set once, before
     * the compile workers start. `--jit nocache` is expressed by not creating a
     * JitCache at all.
     * @param[in] bypass [bool] True to make load() always miss.
     */
    void setBypassLoad( bool bypass ) { bypass_load_ = bypass; }

    /**
     * @brief Loads a previously stored PTX; false on miss, empty entry or bypass.
     * @param[in] key [const std::string&] Cache key from keyFor().
     * @param[out] out_ptx [std::string&] Receives the PTX on a hit.
     * @return [bool] false on miss, missing file, empty entry or bypass (see setBypassLoad).
     */
    bool load( const std::string& key, std::string& out_ptx ) const;

    /**
     * @brief Stores PTX atomically (tmp file + rename); best-effort, never throws.
     * @param[in] key [const std::string&] Cache key from keyFor().
     * @param[in] ptx [const std::string&] PTX text written to `<key>.ptx`.
     */
    void store( const std::string& key, const std::string& ptx );

    /**
     * @brief Loads a generic text blob from the same cache directory.
     *
     * Uses a distinct file extension so a tuning record can never be mistaken for
     * or overwrite a PTX entry. Not affected by setBypassLoad, which is about
     * recompiling kernels.
     * @param[in] key [const std::string&] Cache key.
     * @param[in,out] out [std::string&] Receives the blob on a hit; left unchanged on a miss.
     * @return [bool] false on miss.
     */
    bool loadText( const std::string& key, std::string& out ) const;

    /**
     * @brief Stores a generic text blob; same atomic, best-effort semantics as store().
     * @param[in] key [const std::string&] Cache key.
     * @param[in] text [const std::string&] Blob written to `<key>.tune`.
     */
    void storeText( const std::string& key, const std::string& text );

    /**
     * @brief The cache directory this instance is rooted at.
     * @return [const std::string&] Directory path.
     */
    const std::string& dir() const { return dir_; }

   private:
    /**
     * @brief Atomic write of @p content for @p key under file extension @p ext.
     * The bytes go to a `.tmp` sibling and are renamed into place, which is atomic on the
     * same volume, so a reader never observes a partial entry.
     * @param[in] key [const std::string&] Cache key.
     * @param[in] content [const std::string&] Bytes to store.
     * @param[in] ext [const char*] File extension including the dot, e.g. ".ptx".
     */
    void storeFile( const std::string& key, const std::string& content, const char* ext );
    /**
     * @brief Reads the entry for @p key into @p out; false when it is absent or empty.
     * @param[in] key [const std::string&] Cache key.
     * @param[in,out] out [std::string&] Receives the file contents on a hit; left unchanged on a miss.
     * @param[in] ext [const char*] File extension including the dot, e.g. ".ptx".
     * @return [bool] True when the entry exists and is non-empty.
     * @note An empty entry counts as a miss, so a half-written file never surfaces as a
     *       corrupt artifact.
     */
    bool loadFile( const std::string& key, std::string& out, const char* ext ) const;

    std::string dir_;                    ///< cache directory this instance is rooted at.
    bool bypass_load_ = false;           ///< --jit alwaysrecompile: ignore stored entries on load.
    mutable std::mutex mutex_;           ///< guards the cache directory operations.
};

}
