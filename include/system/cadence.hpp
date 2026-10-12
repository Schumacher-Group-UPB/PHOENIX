#pragma once

/**
 * @file cadence.hpp
 * @brief Unit-aware cadence for the output cycle and the FFT filter
 *        (`--output every <X> [it|ps|s]`, `--fft [every <X> [it|ps|s]]`).
 *
 * Three units are supported:
 *   - `it` (default): integrator iterations (`SystemParameters::iteration`),
 *   - `ps`: simulation time (`SystemParameters::p.t`),
 *   - `s`: wall-clock time.
 *
 * Host-only and backend-neutral; it must stay free of CUDA and solver types.
 */

#include <sstream>
#include <string>
#include "core/types.hpp"

namespace PHOENIX {

/** @brief Unit a cadence is measured in. */
enum class CadenceUnit { Iterations, Picoseconds, Seconds };

/** @brief Canonical lowercase CLI spelling of a cadence unit ("it" | "ps" | "s"). */
inline const char* cadenceUnitName( CadenceUnit u ) {
    switch ( u ) {
        case CadenceUnit::Picoseconds: return "ps";
        case CadenceUnit::Seconds:     return "s";
        case CadenceUnit::Iterations:  break;
    }
    return "it";
}

/**
 * @brief Parse a unit token. Accepts the canonical spellings plus a few long
 *        forms; returns false (leaving @p out untouched) for anything else.
 */
inline bool parseCadenceUnit( const std::string& s, CadenceUnit& out ) {
    if ( s == "it" || s == "iter" || s == "iters" || s == "iteration" || s == "iterations" ) {
        out = CadenceUnit::Iterations;
        return true;
    }
    if ( s == "ps" || s == "picosecond" || s == "picoseconds" ) {
        out = CadenceUnit::Picoseconds;
        return true;
    }
    if ( s == "s" || s == "sec" || s == "second" || s == "seconds" ) {
        out = CadenceUnit::Seconds;
        return true;
    }
    return false;
}

/** @brief True when @p s is a recognized cadence-unit token. */
inline bool isCadenceUnitToken( const std::string& s ) {
    CadenceUnit u;
    return parseCadenceUnit( s, u );
}

/**
 * @brief A cadence: a positive magnitude, a unit, an on/off switch, and an
 *        optional "land exactly" flag.
 *
 * `enabled == false` is the "off" state (used by `--fft` by default).
 *
 * `exact` only affects a `ps` cadence: when set (`--output every <X> ps
 * exactly`) the integrator shortens one step so the state lands exactly on each
 * output time. Off by default — the output then fires at the first step at or
 * after the boundary, i.e. "around" the requested interval. `it` cadences are
 * always landed exactly by construction and `s` cadences are wall-clock bound,
 * so `exact` is a no-op for both.
 */
struct Cadence {
    Type::real value = 1.0;                          ///< magnitude in `unit`
    CadenceUnit unit = CadenceUnit::Iterations;      ///< default unit is iterations
    bool enabled = true;                             ///< off when false
    bool exact = false;                              ///< ps only: snap dt to hit times exactly
};

/** @brief Human-readable cadence ("0.5 s", "10 ps", "1 it"). */
inline std::string formatCadence( const Cadence& c ) {
    std::ostringstream os;
    os << c.value << " " << cadenceUnitName( c.unit );
    return os.str();
}

} // namespace PHOENIX
