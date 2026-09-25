#pragma once

/**
 * @file backend.hpp
 * @brief Compile-time registry of the available compute backends and what each
 *        of them can express.
 *
 * Backend-neutral and host-safe (no CUDA, no Vulkan headers), deliberately: the
 * CLI parser, `--help`, the GUI dropdown and the solver all consult the same
 * table. Backends are COMPILE-TIME ACTIVATED (`PHOENIX_BACKEND_CUDA`,
 * `PHOENIX_BACKEND_VULKAN`) and RUNTIME SELECTED (`--backend`); the compiled-in
 * set is the only valid selection set.
 */

#include <cstring>
#include <string>
#include <vector>

#include "misc/escape_sequences.hpp"

namespace PHOENIX {

/**
 * @brief Capabilities of one compile-time-activated compute backend.
 *
 * The runtime selection (`--backend` / GUI dropdown) only ever picks among
 * these. The flags describe what the BACKEND can express, not what the running
 * device supports — see BackendRegistry::all() for why that distinction matters.
 */
struct BackendCapabilities {
    const char* name = nullptr;         ///< CLI key, e.g. "cuda". What `--backend` matches against.
    const char* display_name = nullptr; ///< Human label, e.g. "CUDA", for the summary and the GUI.
    bool supports_fp32 = true;          ///< Whether the backend can express fp32 kernels.

    /**
     * Whether the backend can express fp64 kernels. Drives the fp64-refusal
     * policy: selecting fp64 on a backend without fp64 support is refused with a
     * clear error and a hint to rerun with `--precision fp32`. Precision is a
     * runtime choice only.
     */
    bool supports_fp64 = true;

    /**
     * Stochastic-noise engines this backend can actually construct, in
     * preference order — front() is the default.
     *
     * Declared here rather than hardcoded at each consumer because three of them
     * ask the same question (the `--rngEngine` validator, the GUI dropdown, the
     * capability report), and a backend that cannot build an engine must not be
     * able to be asked for it. Philox is pure DSL and therefore universal;
     * curand is CUDA-native.
     */
    std::vector<const char*> rng_engines;

    /**
     * Console colour for this backend in the run summary, so "Vulkan is red" is
     * stated once, next to the backend it describes, instead of being switched on
     * at the print site.
     *
     * A POINTER because the escape sequences are `static inline std::string`, not
     * string literals — copying one here would duplicate it, and
     * PHOENIX_NO_ANSI_COLORS makes them empty at compile time.
     */
    const std::string* accent_color = &EscapeSequence::GREEN;

    /**
     * Whether the backend can be instrumented while a simulation is running:
     * re-recording the execution plan with timestamp nodes (Dispatcher::invalidate)
     * and running the bandwidth probe. Both backends support it: CUDA through
     * graph re-capture, Vulkan through plan re-record + timestamp queries. The
     * GUI gates live-benchmarking / bandwidth-probe UI behind this.
     * Headless --benchmark kernels does NOT depend on this.
     */
    bool supports_live_instrumentation = true;

    /**
     * @brief Auto-subgrid sizing hints, consulted by find_auto_subgridsize()
     *        when the user leaves the layout at 0 ("choose for me"). Per-backend because the
     * sweet spot depends on the backend's launch/occupancy behaviour, and both
     * backends must state their own rather than share one hardcoded 750^2.
     *
     * `subgrid_target_cells` is the preferred interior cell count per subgrid;
     * `subgrid_max_per_axis` caps how many subgrids the heuristic may split each
     * axis into (beyond that the halo overhead dominates).
     */
    unsigned subgrid_target_cells = 750u * 750u;
    unsigned subgrid_max_per_axis = 5;

    /**
     * @brief Whether the backend can express fp16 kernels (the DSL FP16 ceiling).
     *
     * Declared LAST, and defaulted true, deliberately: the positional aggregate
     * initialisers in all() below predate this field and must stay valid, and
     * both shipped backends can express fp16. Like supports_fp64 this describes
     * the BACKEND, not the running device — a Vulkan device without
     * shaderFloat16 is refused at context creation, where the real answer is
     * known. Consumed by the --capabilities-json report and precisionString().
     */
    bool supports_fp16 = true;
};

/**
 * @brief The compile-time table of activated backends, plus the lookups every
 *        consumer shares.
 *
 * Guarantees callers may rely on: the list is non-empty whenever any backend is
 * compiled in (so defaultBackend() and `rng_engines.front()` are always safe),
 * every entry's `name` is unique, and the returned references are to
 * function-local statics that live for the whole program.
 */
namespace BackendRegistry {

/**
 * @brief All compile-time-activated backends, in declaration order.
 *
 * Every entry here needs a matching branch in makeDispatcher()
 * (include/backend/dispatcher_factory.hpp) — that factory is the single place
 * where a backend NAME becomes an object, and it reports a clear error if the
 * two lists drift apart. Adding a backend means editing both.
 *
 * The flags are what the BACKEND can express, not what the running device
 * supports: `supports_fp64` is true for Vulkan because the Slang -> SPIR-V path
 * emits fp64 fine, while an individual device may still lack `shaderFloat64`.
 * That per-device refusal happens when the Vulkan context is created, where the
 * real answer is known.
 *
 * @return a stable reference to the registry; order defines the default (see
 *         defaultBackend()).
 */
inline const std::vector<BackendCapabilities>& all() {
    static const std::vector<BackendCapabilities> registry = {
#ifdef PHOENIX_BACKEND_CUDA
        { "cuda", "CUDA", /*fp32*/ true, /*fp64*/ true,
          /*rng*/ { "philox", "curand" }, &EscapeSequence::GREEN,
          /*live instrumentation*/ true,
          /*subgrid target cells*/ 750u * 750u, /*max per axis*/ 5u },
#endif
#ifdef PHOENIX_BACKEND_VULKAN
        // Philox only: cuRAND is a CUDA library, and there is no Vulkan
        // equivalent to fall back on. Philox is a DSL kernel, so it costs the
        // Vulkan backend nothing and produces the same stream for a given seed.
        // The larger per-axis cap reflects Vulkan's lower per-launch overhead.
        { "vulkan", "Vulkan", /*fp32*/ true, /*fp64*/ true,
          /*rng*/ { "philox" }, &EscapeSequence::RED,
          /*live instrumentation*/ true,
          /*subgrid target cells*/ 750u * 750u, /*max per axis*/ 8u },
#endif
    };
    return registry;
}

/**
 * @brief Resolve a backend by its CLI key.
 * @param name  the `--backend` value; empty is treated as "no selection".
 * @return the entry, or nullptr when the name is unknown OR known but not
 *         compiled into this binary — the caller cannot and need not tell those
 *         apart, since both mean "you cannot run on it".
 */
inline const BackendCapabilities* find( const std::string& name ) {
    if ( name.empty() ) return nullptr;
    for ( const auto& b : all() )
        if ( std::strcmp( b.name, name.c_str() ) == 0 ) return &b;
    return nullptr;
}

/**
 * @brief Whether @p name selects a backend this binary can actually run.
 * @param name  the `--backend` value.
 */
inline bool isAvailable( const std::string& name ) {
    return find( name ) != nullptr;
}

/**
 * @brief The selection used when `--backend` is omitted: the first compiled-in
 *        backend, i.e. the order of all() is the preference order.
 * @return a valid entry whenever any backend is compiled in.
 */
inline const BackendCapabilities& defaultBackend() {
    return all().front();
}

/**
 * @brief Comma-separated list of available backend names.
 *
 * The canonical way to tell the user what they could have typed, used by the
 * `--backend` validator's error message and by `--help`.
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
 * @brief The RNG engines available under a given backend.
 *
 * Falls back to the default backend's list when @p backend_name is empty or
 * unknown — so a caller never has to decide what an unresolvable backend
 * offers.
 *
 * @param backend_name  a CLI key; empty/unknown yields the default backend's list.
 * @return a non-empty list as long as a backend is compiled in, which is what
 *         makes `.front()` a safe default everywhere.
 */
inline const std::vector<const char*>& rngEnginesFor( const std::string& backend_name ) {
    const BackendCapabilities* b = find( backend_name );
    return ( b ? *b : defaultBackend() ).rng_engines;
}

/**
 * @brief Comma-separated engine list for error messages and the capability report.
 * @param backend_name  a CLI key; resolved through rngEnginesFor(), so empty or
 *                      unknown names describe the default backend.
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
 * @brief Human-readable summary of the precisions a backend can run at.
 * @param b  the backend to describe.
 * @return "fp32", "fp64", "fp32 + fp64", or "none" when the entry claims
 *         neither.
 */
inline std::string precisionString( const BackendCapabilities& b ) {
    std::string s;
    if ( b.supports_fp16 ) s += "fp16";
    if ( b.supports_fp32 ) s += s.empty() ? "fp32" : " + fp32";
    if ( b.supports_fp64 ) s += s.empty() ? "fp64" : " + fp64";
    return s.empty() ? "none" : s;
}

} // namespace BackendRegistry

} // namespace PHOENIX
