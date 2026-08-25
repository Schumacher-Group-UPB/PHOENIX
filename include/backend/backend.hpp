#pragma once

#include <cstring>
#include <string>
#include <vector>

#include "misc/escape_sequences.hpp"

namespace PHOENIX {

// Capabilities of one compile-time-activated compute backend. The runtime
// selection (--backend / GUI dropdown) only ever picks among these.
// `supports_fp64` drives the fp64-refusal policy: an fp64 build on a backend
// without fp64 support is refused with a clear error and a hint to rebuild with
// -DPRECISION=fp32.
struct BackendCapabilities {
    const char* name = nullptr;         // CLI key, e.g. "cuda"
    const char* display_name = nullptr; // human label, e.g. "CUDA"
    bool supports_fp32 = true;
    bool supports_fp64 = true;

    // Stochastic-noise engines this backend can actually construct, in
    // preference order — front() is the default. Declared here rather than
    // hardcoded at each consumer because three of them ask the same question
    // (the --rngEngine validator, the GUI dropdown, the capability report), and
    // a backend that cannot build an engine must not be able to be asked for it.
    // Philox is pure DSL and therefore universal; curand is CUDA-native (D-15).
    std::vector<const char*> rng_engines;

    // Console colour for this backend in the run summary, so "Vulkan is red" is
    // stated once, next to the backend it describes, instead of being switched
    // on at the print site. A POINTER because the escape sequences are
    // `static inline std::string`, not string literals — copying one here would
    // duplicate it, and PHOENIX_NO_ANSI_COLORS makes them empty at compile time.
    const std::string* accent_color = &EscapeSequence::GREEN;
};

namespace BackendRegistry {

// Compile-time-activated backends. Every entry here needs a matching branch in
// makeDispatcher() (include/backend/dispatcher_factory.hpp) — the factory
// reports a clear error if the two lists drift apart.
//
// The flags are what the BACKEND can express, not what the running device
// supports: `supports_fp64` is true for Vulkan because the Slang -> SPIR-V path
// emits fp64 fine, while an individual device may still lack `shaderFloat64`.
// That per-device refusal (D-5/D-39) happens when the Vulkan context is created,
// where the real answer is known.
inline const std::vector<BackendCapabilities>& all() {
    static const std::vector<BackendCapabilities> registry = {
#ifdef PHOENIX_BACKEND_CUDA
        { "cuda", "CUDA", /*fp32*/ true, /*fp64*/ true,
          /*rng*/ { "philox", "curand" }, &EscapeSequence::GREEN },
#endif
#ifdef PHOENIX_BACKEND_VULKAN
        // Philox only: cuRAND is a CUDA library, and there is no Vulkan
        // equivalent to fall back on. Philox is a DSL kernel, so it costs the
        // Vulkan backend nothing and produces the same stream for a given seed.
        { "vulkan", "Vulkan", /*fp32*/ true, /*fp64*/ true,
          /*rng*/ { "philox" }, &EscapeSequence::RED },
#endif
    };
    return registry;
}

// Resolve a backend by its CLI key; nullptr when unknown or not compiled in.
inline const BackendCapabilities* find( const std::string& name ) {
    if ( name.empty() ) return nullptr;
    for ( const auto& b : all() )
        if ( std::strcmp( b.name, name.c_str() ) == 0 ) return &b;
    return nullptr;
}

inline bool isAvailable( const std::string& name ) {
    return find( name ) != nullptr;
}

// The selection used when --backend is omitted (first compiled-in backend).
inline const BackendCapabilities& defaultBackend() {
    return all().front();
}

// Comma-separated list of available backend names (error messages / help).
inline std::string availableNames() {
    std::string s;
    for ( const auto& b : all() ) {
        if ( !s.empty() ) s += ", ";
        s += b.name;
    }
    return s;
}

// The RNG engines available under `backend_name`, falling back to the default
// backend's list when the name is empty or unknown — so a caller never has to
// decide what an unresolvable backend offers. Guaranteed non-empty as long as a
// backend is compiled in, which makes `.front()` a safe default everywhere.
inline const std::vector<const char*>& rngEnginesFor( const std::string& backend_name ) {
    const BackendCapabilities* b = find( backend_name );
    return ( b ? *b : defaultBackend() ).rng_engines;
}

// Comma-separated engine list for error messages and the capability report.
inline std::string rngEngineNames( const std::string& backend_name ) {
    std::string s;
    for ( const char* e : rngEnginesFor( backend_name ) ) {
        if ( !s.empty() ) s += ", ";
        s += e;
    }
    return s;
}

// "fp32", "fp64", or "fp32 + fp64" — the precisions a backend can run at.
inline std::string precisionString( const BackendCapabilities& b ) {
    std::string s;
    if ( b.supports_fp32 ) s += "fp32";
    if ( b.supports_fp64 ) s += s.empty() ? "fp64" : " + fp64";
    return s.empty() ? "none" : s;
}

} // namespace BackendRegistry

} // namespace PHOENIX
