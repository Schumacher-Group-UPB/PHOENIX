#pragma once

/**
 * @file cadence.hpp
 * @brief Unit-aware cadence for the output cycle and the FFT filter.
 *
 * The magnitude and unit are one token (`100ps`, `10it`). `fs`/`ps`/`ns`/`us`/`ms`/`s`
 * are simulation time; wall-clock cadence is spelled `walltime`.
 */

#include <sstream>
#include <string>
#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief Unit a cadence is measured in.
 * @note Every simulation-time cadence is stored in `Picoseconds`, scaled at parse time.
 */
enum class CadenceUnit { Iterations, Picoseconds, Seconds };

/**
 * @brief Canonical lowercase CLI spelling of a cadence unit ("it" | "ps" | "walltime").
 * @param[in] u [CadenceUnit] Cadence unit to name.
 * @return [const char*] Lowercase CLI spelling of the unit.
 */
inline const char* cadenceUnitName( CadenceUnit u ) {
    switch ( u ) {
        case CadenceUnit::Picoseconds: return "ps";
        case CadenceUnit::Seconds:     return "walltime";
        case CadenceUnit::Iterations:  break;
    }
    return "it";
}

/**
 * @brief Parse a canonical unit name ("it" | "ps" | "walltime"), plus a few long forms.
 * @param[in] s [const std::string&] Candidate unit token.
 * @param[in,out] out [CadenceUnit&] Left untouched when @p s is not recognised.
 * @return [bool] false for an unrecognised token.
 * @note The CLI cadence clause does its own richer parse, where `s`/`ms`/... mean
 * simulation time.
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

/**
 * @brief True when @p s is a recognized cadence-unit token.
 * @param[in] s [const std::string&] Candidate token.
 * @return [bool] true when parseCadenceUnit accepts the token.
 */
inline bool isCadenceUnitToken( const std::string& s ) {
    CadenceUnit u;
    return parseCadenceUnit( s, u );
}

/**
 * @brief A cadence: a positive magnitude, a unit, an on/off switch, and an optional
 *        "land exactly" flag.
 * @note `exact` only affects a simulation-time cadence, shortening one step so the state
 * lands on each output time; `it` and `walltime` cadences already land exactly.
 */
struct Cadence {
    Type::real value = 1.0;                          ///< magnitude in `unit`
    CadenceUnit unit = CadenceUnit::Iterations;      ///< default unit is iterations
    bool enabled = true;                             ///< off when false
    bool exact = false;                              ///< sim-time only: snap dt to hit times exactly
    bool once = false;                               ///< apply at the first due step, then disable
};

/**
 * @brief Human-readable cadence ("0.5walltime", "10ps", "1it"). Unit is glued to the number.
 * @param[in] c [const Cadence&] Cadence to format.
 * @return [std::string] Magnitude immediately followed by the unit name.
 */
inline std::string formatCadence( const Cadence& c ) {
    std::ostringstream os;
    os << c.value << cadenceUnitName( c.unit );
    return os.str();
}

/**
 * @brief The cadence as a `--output ... every` clause body: magnitude and unit, then `exactly` when set.
 * @param[in] c [const Cadence&] Cadence to format.
 * @return [std::string] Text such as "10ps exactly" that the cadence parser reads back.
 */
inline std::string formatCadenceClause( const Cadence& c ) {
    return formatCadence( c ) + ( c.exact ? " exactly" : "" );
}

}

