#pragma once

/**
 * @file output_schedule.hpp
 * @brief Per-channel output/measurement cadences.
 *
 * A leading `--output every <X>` clause sets the global default; a clause naming a channel
 * overrides that one channel and leaves the rest inheriting the global cadence. The
 * `stability` channel is the exception: it does not inherit the global cadence but runs
 * ten times per run (`t_max / 10` ps) until it is set.
 */

#include <array>
#include <string>

#include "core/types.hpp"
#include "system/cadence.hpp"

namespace PHOENIX {

/**
 * @brief The independent output/measurement channels.
 */
enum class OutputChannel { Gui, Points, Cuts, Stats, History, Series, Stability, Count };

inline constexpr int kOutputChannelCount = static_cast<int>( OutputChannel::Count ); ///< Number of OutputChannel values.

/**
 * @brief Canonical lowercase CLI spelling of a channel.
 * @param[in] c [OutputChannel] Output channel to name.
 * @return [const char*] Lowercase CLI spelling of the channel.
 */
inline const char* outputChannelName( OutputChannel c ) {
    switch ( c ) {
        case OutputChannel::Gui:     return "gui";
        case OutputChannel::Points:  return "points";
        case OutputChannel::Cuts:    return "cuts";
        case OutputChannel::Stats:   return "stats";
        case OutputChannel::History: return "history";
        case OutputChannel::Series:  return "series";
        case OutputChannel::Stability: return "stability";
        case OutputChannel::Count:   break;
    }
    return "all";
}

/**
 * @brief Parse a channel token, accepting the canonical spelling plus a few aliases.
 * @param[in] s [const std::string&] Candidate channel token.
 * @param[in,out] out [OutputChannel&] Left untouched when @p s is not recognised.
 * @return [bool] false for an unrecognised token.
 */
inline bool parseOutputChannel( const std::string& s, OutputChannel& out ) {
    if ( s == "gui" || s == "display" || s == "download" ) { out = OutputChannel::Gui; return true; }
    if ( s == "points" || s == "point" ) { out = OutputChannel::Points; return true; }
    if ( s == "cuts" || s == "cut" ) { out = OutputChannel::Cuts; return true; }
    if ( s == "stats" || s == "matrixstats" || s == "minmax" ) { out = OutputChannel::Stats; return true; }
    if ( s == "history" || s == "hist" ) { out = OutputChannel::History; return true; }
    if ( s == "series" || s == "matrix" ) { out = OutputChannel::Series; return true; }
    if ( s == "stability" ) { out = OutputChannel::Stability; return true; }
    return false;
}

/**
 * @brief True when @p s is a recognized channel token.
 * @param[in] s [const std::string&] Candidate token.
 * @return [bool] true when parseOutputChannel accepts the token.
 */
inline bool isOutputChannelToken( const std::string& s ) {
    OutputChannel c;
    return parseOutputChannel( s, c );
}

/**
 * @brief The global cadence plus per-channel overrides.
 * @note A channel is inherited until an edit sets its `overridden` flag and stores an
 * explicit cadence.
 */
struct OutputSchedule {
    Cadence global{ 0.5, CadenceUnit::Seconds, true };            ///< `--output every X UNIT` default
    std::array<Cadence, kOutputChannelCount> channel{};           ///< per-channel override cadences
    std::array<bool, kOutputChannelCount> overridden{};           ///< whether channel[i] is used
    Cadence stability_default{ 0.0, CadenceUnit::Picoseconds, false }; ///< Cadence of the `stability` channel while it is not overridden: `t_max / 10` ps, set by SystemParameters::resolveTimestep(); disabled until then.

    /**
     * @brief The cadence a channel actually runs at (override or default).
     * @param[in] c [OutputChannel] Channel to query.
     * @return [const Cadence&] Override cadence when set, otherwise the global cadence, or
     * `stability_default` for the `stability` channel.
     */
    const Cadence& effective( OutputChannel c ) const {
        const int i = static_cast<int>( c );
        if ( overridden[static_cast<std::size_t>( i )] ) return channel[static_cast<std::size_t>( i )];
        return c == OutputChannel::Stability ? stability_default : global;
    }
    /**
     * @brief Whether a channel has an explicit override.
     * @param[in] c [OutputChannel] Channel to query.
     * @return [bool] true when an explicit cadence was set for the channel.
     */
    bool isOverridden( OutputChannel c ) const {
        return overridden[static_cast<std::size_t>( static_cast<int>( c ) )];
    }
    /**
     * @brief Set a channel's explicit cadence.
     * @param[in] c [OutputChannel] Channel to override.
     * @param[in] cad [const Cadence&] Cadence the channel runs at from now on.
     */
    void set( OutputChannel c, const Cadence& cad ) {
        const auto i = static_cast<std::size_t>( static_cast<int>( c ) );
        channel[i] = cad;
        overridden[i] = true;
    }
    /**
     * @brief Drop a channel's override so it inherits the global cadence.
     * @param[in] c [OutputChannel] Channel whose override is removed.
     */
    void clear( OutputChannel c ) {
        overridden[static_cast<std::size_t>( static_cast<int>( c ) )] = false;
    }
};

}

