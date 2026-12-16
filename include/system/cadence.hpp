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
#include <vector>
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
 * @note `exact` only affects a simulation-time cadence. Without it the cadence fires at the
 * first step at or past each tick and never changes the timestep; with it the run takes one
 * smaller step so the state lands on each tick. `it` and `walltime` cadences already land exactly.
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
 * @brief One entry of an `at` list: a simulation time or a share of the run.
 * @note A percentage is a share of the run (0 to `t_max`) and is resolved with resolveAtTime()
 * once `t_max` is known. `exact` is set by a trailing `exactly` on the clause that listed it.
 */
struct AtTime {
    Type::real value = 0.0;   ///< Time in ps, or percent of the run when `percent` is set
    bool       percent = false; ///< `value` is a percentage of the run
    bool       exact = false;   ///< land on the time with one shortened step
    /**
     * @brief Member-wise comparison.
     * @param[in] o [const AtTime&] Entry to compare with.
     * @return [bool] true when value, percent and exact all match.
     */
    bool operator==( const AtTime& o ) const { return value == o.value && percent == o.percent && exact == o.exact; }
};

/**
 * @brief The simulation time an `at` entry denotes.
 * @param[in] a [const AtTime&] Entry to resolve.
 * @param[in] t_max [Type::real] End time of the run in ps.
 * @return [Type::real] `value` ps, or `value / 100 * t_max` for a percentage.
 */
inline Type::real resolveAtTime( const AtTime& a, Type::real t_max ) {
    return a.percent ? a.value / Type::real( 100 ) * t_max : a.value;
}

/**
 * @brief An `at` list as a clause body: `5ps 10% 12.3ps exactly`.
 * @param[in] times [const std::vector<AtTime>&] Entries to format; may mix exact and approximate ones.
 * @return [std::string] Space-separated entries; consecutive entries of the same mode share one trailing `exactly`, and the text is empty for an empty list.
 * @note Entries of different modes come out as separate `at` groups separated by ` at `, so
 * the text always parses back to the same list.
 */
inline std::string formatAtTimes( const std::vector<AtTime>& times ) {
    std::ostringstream os;
    os.precision( 12 );
    for ( std::size_t k = 0; k < times.size(); ++k ) {
        os << times[k].value << ( times[k].percent ? "%" : "ps" );
        const bool group_end = k + 1 == times.size() || times[k + 1].exact != times[k].exact;
        if ( group_end && times[k].exact ) os << " exactly";
        if ( k + 1 < times.size() ) os << ( group_end ? " at " : " " );
    }
    return os.str();
}

/**
 * @brief The cadence as a `--process <channel> every` clause body: magnitude and unit, then `exactly` when set.
 * @param[in] c [const Cadence&] Cadence to format.
 * @return [std::string] Text such as "10ps exactly" that the cadence parser reads back.
 */
inline std::string formatCadenceClause( const Cadence& c ) {
    return formatCadence( c ) + ( c.exact ? " exactly" : "" );
}

}

