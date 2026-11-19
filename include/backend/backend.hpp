#pragma once

/**
 * @file backend.hpp
 * @brief Compile-time registry of the available compute backends and their capabilities.
 *
 * Host-safe and backend-neutral: the CLI, `--help`, the GUI and the solver all read the
 * same table. Backends are compiled in conditionally and selected at runtime.
 */

#include <cstring>
#include <string>
#include <vector>

#include "misc/escape_sequences.hpp"

namespace PHOENIX {

/**
 * @brief Capabilities of one compile-time-activated compute backend.
 * @note The flags describe what the backend can express, not what the running device
 * supports; a per-device refusal happens where the real answer is known.
 */
struct BackendCapabilities {
    const char* name = nullptr;         ///< CLI key, e.g. "cuda"; what `--backend` matches against
    const char* display_name = nullptr; ///< human label, e.g. "CUDA"
    bool supports_fp32 = true;          ///< whether the backend can express fp32 kernels

    bool supports_fp64 = true; ///< Whether the backend can express fp64 kernels. @note Selecting fp64 on a backend without it is refused with a hint to rerun with `--precision fp32`.

    std::vector<const char*> rng_engines; ///< Noise engines this backend can construct, in preference order; front() is the default. @note Philox is pure DSL and universal, curand is CUDA-only. Three consumers read this list, so it is declared here rather than hardcoded at each.

    const std::string* accent_color = &EscapeSequence::GREEN; ///< Console colour for this backend in the run summary. @note A pointer because the escape sequences are `static inline std::string`, and PHOENIX_NO_ANSI_COLORS empties them at compile time.

    bool supports_live_instrumentation = true; ///< Whether the backend can be instrumented mid-run: plan re-record plus the bandwidth probe. The GUI gates the live-benchmark UI behind it. @note `--benchmark kernels` does not depend on it.

    unsigned subgrid_target_cells = 750u * 750u; ///< Auto-subgrid sizing hints for find_auto_subgridsize() when the layout is 0. @note `subgrid_target_cells` is the preferred interior cell count; `subgrid_max_per_axis` caps the split per axis, beyond which halo overhead dominates. Both are per-backend because the sweet spot depends on launch and occupancy behaviour.
    unsigned subgrid_max_per_axis = 5; ///< Upper bound on subgrid count per axis for auto sizing; beyond it halo overhead dominates.

    bool supports_fp16 = true; ///< Whether the backend can express fp16 kernels (the DSL FP16 ceiling). @note Like @ref supports_fp64 this describes the backend; a device without shaderFloat16 is refused at context creation. Declared last so the positional initialisers in all() stay valid.
};

/**
 * @brief The compile-time table of activated backends plus the lookups every consumer shares.
 * @note The list is non-empty whenever any backend is compiled in (so defaultBackend() and
 * `rng_engines.front()` are always safe), names are unique, and the returned references
 * point at function-local statics that live for the whole program.
 */
namespace BackendRegistry {

/**
 * @brief All compile-time-activated backends, in declaration order.
 * Entries are positional aggregates in struct declaration order: name, display_name, fp32,
 * fp64, rng_engines, accent_color, live instrumentation, subgrid target cells, subgrid max
 * per axis, fp16. Every entry needs a matching branch in makeDispatcher().
 * @return [const std::vector<BackendCapabilities>&] A stable reference; the order also defines the default backend.
 */
inline const std::vector<BackendCapabilities>& all() {
    static const std::vector<BackendCapabilities> registry = {
#ifdef PHOENIX_BACKEND_CUDA
        { "cuda", "CUDA", true, true,
          { "philox", "curand" }, &EscapeSequence::GREEN,
          true,
          750u * 750u, 5u },
#endif
#ifdef PHOENIX_BACKEND_VULKAN
        { "vulkan", "Vulkan", true, true,
          { "philox" }, &EscapeSequence::RED,
          true,
          750u * 750u, 8u },
#endif
    };
    return registry;
}

/**
 * @brief Resolves a backend by its CLI key.
 * @param[in] name [const std::string&] The `--backend` value; empty means "no selection".
 * @return [const BackendCapabilities*] The entry, or nullptr when the name is unknown or not compiled in — the caller
 * cannot and need not tell those apart.
 */
inline const BackendCapabilities* find( const std::string& name ) {
    if ( name.empty() ) return nullptr;
    for ( const auto& b : all() )
        if ( std::strcmp( b.name, name.c_str() ) == 0 ) return &b;
    return nullptr;
}

/**
 * @brief Whether @p name selects a backend this binary can actually run.
 * @param[in] name [const std::string&] Backend CLI name, e.g. "cuda"; empty is not available.
 * @return [bool] true when the name is registered in this build.
 */
inline bool isAvailable( const std::string& name ) {
    return find( name ) != nullptr;
}

/**
 * @brief The selection used when `--backend` is omitted: the first compiled-in backend.
 * @return [const BackendCapabilities&] A valid entry whenever any backend is compiled in.
 */
inline const BackendCapabilities& defaultBackend() {
    return all().front();
}

/**
 * @brief Comma-separated list of available backend names, for the validator and `--help`.
 * @return [std::string] Names joined with ", ".
 */
inline std::string availableNames() {
    std::string s;
    for ( const auto& b : all() ) {
        if ( !s.empty() ) s += ", ";
        s += b.name;
    }
    return s;
}

/**
 * @brief The RNG engines available under @p backend_name.
 * @param[in] backend_name [const std::string&] Backend CLI name; empty or unknown selects the default backend.
 * @return [const std::vector<const char*>&] A non-empty list as long as a backend is compiled in, which is what makes
 * `.front()` a safe default everywhere. Empty or unknown names fall back to the default
 * backend.
 */
inline const std::vector<const char*>& rngEnginesFor( const std::string& backend_name ) {
    const BackendCapabilities* b = find( backend_name );
    return ( b ? *b : defaultBackend() ).rng_engines;
}

/**
 * @brief Comma-separated engine list for error messages and the capability report.
 * @param[in] backend_name [const std::string&] Backend CLI name; empty or unknown selects the default backend.
 * @return [std::string] Engine names joined with ", ".
 * @note Resolved through rngEnginesFor(), so empty or unknown names describe the default backend.
 */
inline std::string rngEngineNames( const std::string& backend_name ) {
    std::string s;
    for ( const char* e : rngEnginesFor( backend_name ) ) {
        if ( !s.empty() ) s += ", ";
        s += e;
    }
    return s;
}

/**
 * @brief Human-readable summary of the precisions @p b can run at.
 * @param[in] b [const BackendCapabilities&] Backend registry entry to describe.
 * @return [std::string] "fp32", "fp64", "fp32 + fp64", … or "none" when the entry claims none.
 */
inline std::string precisionString( const BackendCapabilities& b ) {
    std::string s;
    if ( b.supports_fp16 ) s += "fp16";
    if ( b.supports_fp32 ) s += s.empty() ? "fp32" : " + fp32";
    if ( b.supports_fp64 ) s += s.empty() ? "fp64" : " + fp64";
    return s.empty() ? "none" : s;
}

}

}
