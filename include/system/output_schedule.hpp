#pragma once

/**
 * @file output_schedule.hpp
 * @brief Per-channel output/measurement cadences.
 *
 * The single `--output every <X[unit]>` cycle used to drive the GUI matrix
 * download, the scalar cache, history matrices and every analysis sample. This
 * splits that one clock into independent channels:
 *
 *    gui      full display-set device->host download (matrix panels)
 *    points   point tracks
 *    cuts     line cuts / kymographs
 *    stats    min/max reductions + the `scalar` time series
 *    history  history-matrix snapshots
 *    series   periodic full-matrix series (`--output interval`)
 *
 * A leading cadence clause (`--output every 5 ps`) is the global default; a
 * channel clause (`--output points every 1 ps`) overrides that one channel.
 * `effective()` resolves an unset channel to the global cadence.
 *
 * A `ps` cadence lands only *around* its interval by default; appending the
 * `exactly` keyword (`--output every 1 ps exactly`) makes the integrator shorten
 * one step so the run hits every output time exactly (Cadence::exact).
 *
 * Host-only and backend-neutral; it must stay free of CUDA and solver types.
 */

#include <array>
#include <string>

#include "core/types.hpp"
#include "system/cadence.hpp"

namespace PHOENIX {

/** @brief The independent output/measurement channels. */
enum class OutputChannel { Gui, Points, Cuts, Stats, History, Series, Count };

/** @brief Number of OutputChannel values. */
inline constexpr int kOutputChannelCount = static_cast<int>( OutputChannel::Count );

/** @brief Canonical lowercase CLI spelling of a channel. */
inline const char* outputChannelName( OutputChannel c ) {
    switch ( c ) {
        case OutputChannel::Gui:     return "gui";
        case OutputChannel::Points:  return "points";
        case OutputChannel::Cuts:    return "cuts";
        case OutputChannel::Stats:   return "stats";
        case OutputChannel::History: return "history";
        case OutputChannel::Series:  return "series";
        case OutputChannel::Count:   break;
    }
    return "all";
}

/**
 * @brief Parse a channel token. Accepts the canonical spelling plus a few
 *        aliases; returns false (leaving @p out untouched) for anything else.
 */
inline bool parseOutputChannel( const std::string& s, OutputChannel& out ) {
    if ( s == "gui" || s == "display" || s == "download" ) { out = OutputChannel::Gui; return true; }
    if ( s == "points" || s == "point" ) { out = OutputChannel::Points; return true; }
    if ( s == "cuts" || s == "cut" ) { out = OutputChannel::Cuts; return true; }
    if ( s == "stats" || s == "matrixstats" || s == "minmax" ) { out = OutputChannel::Stats; return true; }
    if ( s == "history" || s == "hist" ) { out = OutputChannel::History; return true; }
    if ( s == "series" || s == "matrix" ) { out = OutputChannel::Series; return true; }
    return false;
}

/** @brief True when @p s is a recognized channel token. */
inline bool isOutputChannelToken( const std::string& s ) {
    OutputChannel c;
    return parseOutputChannel( s, c );
}

/**
 * @brief The global cadence plus per-channel overrides.
 *
 * A channel is "inherited" while its `overridden` flag is false; editing a
 * channel sets its flag and stores an explicit cadence.
 */
struct OutputSchedule {
    Cadence global{ 0.5, CadenceUnit::Seconds, true };            ///< `--output every X UNIT` default
    std::array<Cadence, kOutputChannelCount> channel{};           ///< per-channel override cadences
    std::array<bool, kOutputChannelCount> overridden{};           ///< whether channel[i] is used

    /** @brief The cadence a channel actually runs at (override or global). */
    const Cadence& effective( OutputChannel c ) const {
        const int i = static_cast<int>( c );
        return overridden[static_cast<std::size_t>( i )] ? channel[static_cast<std::size_t>( i )]
                                                          : global;
    }
    /** @brief Whether a channel has an explicit override. */
    bool isOverridden( OutputChannel c ) const {
        return overridden[static_cast<std::size_t>( static_cast<int>( c ) )];
    }
    /** @brief Set a channel's explicit cadence. */
    void set( OutputChannel c, const Cadence& cad ) {
        const auto i = static_cast<std::size_t>( static_cast<int>( c ) );
        channel[i] = cad;
        overridden[i] = true;
    }
    /** @brief Drop a channel's override so it inherits the global cadence. */
    void clear( OutputChannel c ) {
        overridden[static_cast<std::size_t>( static_cast<int>( c ) )] = false;
    }
};

} // namespace PHOENIX
