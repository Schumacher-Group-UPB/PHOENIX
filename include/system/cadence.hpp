#pragma once

/**
 * @file cadence.hpp
 * @brief Unit-aware cadence for the output cycle and the FFT filter
 *        (`--output every <X[unit]>`, `--fft [every <X[unit]>]`).
 *
 * The magnitude and unit are ONE token (`100ps`, `10it`, `0.1ns`). Time units
 * (`fs`/`ps`/`ns`/`us`/`ms`/`s`) are **simulation** time — `every 1s` fires every
 * one second of simulated time, `every 10ps` every 10 ps of simulation time.
 * Wall-clock cadence is requested explicitly with the `walltime` unit/keyword
 * (`every 0.5walltime`, `every 0.5s walltime`, `every 1 walltime`). `it` is
 * integrator iterations.
 *
 * Host-only and backend-neutral; it must stay free of CUDA and solver types.
 */

#include <sstream>
#include <string>
#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief Unit a cadence is measured in.
 *
 * `Picoseconds` is the internal unit for every simulation-time cadence (a
 * `ns`/`ms`/`s` magnitude is scaled to ps at parse time). `Seconds` is the
 * wall-clock cadence, spelled `walltime` on both the CLI and in display.
 */
enum class CadenceUnit { Iterations, Picoseconds, Seconds };

/** @brief Canonical lowercase CLI spelling of a cadence unit ("it" | "ps" | "walltime"). */
inline const char* cadenceUnitName( CadenceUnit u ) {
    switch ( u ) {
        case CadenceUnit::Picoseconds: return "ps";
        case CadenceUnit::Seconds:     return "walltime";
        case CadenceUnit::Iterations:  break;
    }
    return "it";
}

/**
 * @brief Parse a canonical unit token ("it" | "ps" | "walltime"), plus a few long
 *        forms. Returns false (leaving @p out untouched) for anything else.
 *
 * This is the unit-NAME parser (the GUI combos and the `--outputCadenceUnit`
 * setter). The CLI cadence clause (`--output every <X><unit>`) does its own,
 * richer parse so that `s`/`ms`/... mean simulation time and `walltime` means
 * wall-clock; see system_initialization.cpp.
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
    if ( s == "walltime" || s == "wall" || s == "wallclock" || s == "s" || s == "sec"
         || s == "second" || s == "seconds" ) {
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
 * `exact` only affects a simulation-time cadence: when set (`--output every 1ps
 * exactly`) the integrator shortens one step so the state lands exactly on each
 * output time. Off by default — the output then fires at the first step at or
 * after the boundary, i.e. "around" the requested interval. `it` cadences are
 * always landed exactly by construction and `walltime` cadences are wall-clock
 * bound, so `exact` is a no-op for both.
 */
struct Cadence {
    Type::real value = 1.0;                          ///< magnitude in `unit`
    CadenceUnit unit = CadenceUnit::Iterations;      ///< default unit is iterations
    bool enabled = true;                             ///< off when false
    bool exact = false;                              ///< sim-time only: snap dt to hit times exactly
    bool once = false;                               ///< apply at the first due step, then disable
};

/** @brief Human-readable cadence ("0.5walltime", "10ps", "1it"). Unit is glued to the number. */
inline std::string formatCadence( const Cadence& c ) {
    std::ostringstream os;
    os << c.value << cadenceUnitName( c.unit );
    return os.str();
}

} // namespace PHOENIX
