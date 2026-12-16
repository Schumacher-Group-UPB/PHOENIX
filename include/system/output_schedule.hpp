#pragma once

/**
 * @file output_schedule.hpp
 * @brief Per-channel output/measurement cadences.
 *
 * A `--process output ... every <X>` clause sets the global default; a `--process <channel>`
 * clause overrides that one channel and leaves the rest inheriting the global cadence. A
 * channel can also fire at explicit times (`at` list), alone or together with a cadence. The
 * `stability` channel is the exception: it does not inherit the global cadence but fires at
 * 5, 10, 50 and 100 percent of the run until it is set. The `snapshot` channel does not inherit
 * it either and never fires until it is given a cadence or an `at` list.
 */

#include <array>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "system/cadence.hpp"

namespace PHOENIX {

/**
 * @brief The independent output/measurement channels.
 */
enum class OutputChannel { Gui, Points, Cuts, Stats, History, Series, Stability, Snapshot, Count };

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
        case OutputChannel::Snapshot: return "snapshot";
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
    if ( s == "snapshot" || s == "snap" ) { out = OutputChannel::Snapshot; return true; }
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
 * @brief The global cadence plus per-channel overrides and `at` lists.
 * @note A channel is inherited until an edit sets its `overridden` flag and stores an
 * explicit cadence. An explicit clause on a channel replaces its default: a channel that is
 * given only an `at` list has its cadence disabled, and giving `stability` any clause drops
 * its default `at` list.
 */
struct OutputSchedule {
    Cadence global{ 0.5, CadenceUnit::Seconds, true };            ///< `--process output ... every X UNIT` default
    Cadence gui_default{ 0.033, CadenceUnit::Seconds, true };     ///< Cadence of the `gui` channel until it is overridden: about 30 display refreshes per wall-clock second instead of the global cadence.
    std::array<Cadence, kOutputChannelCount> channel{};           ///< per-channel override cadences
    std::array<bool, kOutputChannelCount> overridden{};           ///< whether channel[i] is used
    std::array<std::vector<AtTime>, kOutputChannelCount> at{};    ///< per-channel `at` times, in the order given; `stability` starts with 5 10 50 100 percent

    /**
     * @brief Seeds the `stability` channel with its default `at` list.
     */
    OutputSchedule() { at[static_cast<std::size_t>( OutputChannel::Stability )] = defaultStabilityAt(); }

    /**
     * @brief The default `at` list of the `stability` channel.
     * @return [std::vector<AtTime>] 5, 10, 50 and 100 percent of the run, approximate.
     */
    static std::vector<AtTime> defaultStabilityAt() {
        return { { 5.0, true, false }, { 10.0, true, false }, { 50.0, true, false }, { 100.0, true, false } };
    }

    /**
     * @brief The cadence a channel actually runs at (override or default).
     * @param[in] c [OutputChannel] Channel to query.
     * @return [const Cadence&] Override cadence when set, otherwise `gui_default` for the `gui` channel and the
     * global cadence for the others, or a disabled cadence for the `stability` and `snapshot` channels, which
     * fire from their `at` lists instead.
     */
    const Cadence& effective( OutputChannel c ) const {
        static const Cadence off{ 0.0, CadenceUnit::Seconds, false };
        const int i = static_cast<int>( c );
        if ( overridden[static_cast<std::size_t>( i )] ) return channel[static_cast<std::size_t>( i )];
        if ( c == OutputChannel::Gui ) return gui_default;
        return c == OutputChannel::Stability || c == OutputChannel::Snapshot ? off : global;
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
     * @note The `at` list is kept; `stability` returns to its default list when it has none.
     */
    void clear( OutputChannel c ) {
        const auto i = static_cast<std::size_t>( static_cast<int>( c ) );
        overridden[i] = false;
        if ( c == OutputChannel::Stability && at[i].empty() ) at[i] = defaultStabilityAt();
    }
    /**
     * @brief Replace a channel's default by an explicit clause: disable the inherited cadence and drop the `at` list.
     * @param[in] c [OutputChannel] Channel an explicit clause names.
     * @note A cadence already set explicitly is kept; call set() afterwards to give it a new one.
     */
    void takeOver( OutputChannel c ) {
        const auto i = static_cast<std::size_t>( static_cast<int>( c ) );
        if ( !overridden[i] ) set( c, Cadence{ 0.0, CadenceUnit::Seconds, false } );
        at[i].clear();
    }
    /**
     * @brief Switch a channel off: no cadence and no `at` times.
     * @param[in] c [OutputChannel] Channel to silence.
     */
    void disable( OutputChannel c ) {
        set( c, Cadence{ 0.0, CadenceUnit::Seconds, false } );
        at[static_cast<std::size_t>( static_cast<int>( c ) )].clear();
    }
    /**
     * @brief Replace a channel's `at` list, keeping an explicit cadence if one is set.
     * @param[in] c [OutputChannel] Channel to edit.
     * @param[in] times [const std::vector<AtTime>&] New list.
     * @note A channel that inherited the global cadence gets its cadence disabled, as an explicit `at` clause replaces the default.
     */
    void setAt( OutputChannel c, const std::vector<AtTime>& times ) {
        const auto i = static_cast<std::size_t>( static_cast<int>( c ) );
        if ( !overridden[i] ) set( c, Cadence{ 0.0, CadenceUnit::Seconds, false } );
        at[i] = times;
    }
};

}

