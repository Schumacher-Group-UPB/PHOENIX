#pragma once

/**
 * @file event_timeline.hpp
 * @brief The single place where time-based output, processing and dt-change events are resolved.
 *
 * The timeline holds, for one run, every event that is tied to simulation time:
 * - the `at` lists of the processing channels and of the file-output `at` dumps (percentages
 *   resolved against `t_max`),
 * - the ticks of every channel whose cadence is in simulation time, generated lazily on a grid
 *   anchored at the start of the run (or at the last cadence edit),
 * - the dt-schedule changes.
 *
 * Each event carries `{t, exact, consumers}`. An approximate event never changes the timestep: it
 * fires at the first step at or past its time, and the solver plans a batch to end on that step
 * (nextApproximateTime()). An exact event is reported by nextExactTime(), and the session shortens
 * one step to land on it. Walltime and
 * iteration cadences and adaptive timesteps stay dynamic and are not part of the timeline.
 */

#include <array>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "system/cadence.hpp"
#include "system/output_schedule.hpp"

namespace PHOENIX {

/**
 * @brief Consumer bit of a processing channel.
 * @param[in] c [OutputChannel] Channel to name.
 * @return [std::uint32_t] The bit of @p c in a consumer mask.
 */
constexpr std::uint32_t channelConsumer( OutputChannel c ) {
    return std::uint32_t{ 1 } << static_cast<int>( c );
}

inline constexpr std::uint32_t kDumpConsumer     = std::uint32_t{ 1 } << kOutputChannelCount;       ///< Consumer bit of the file-output `at` dumps.
inline constexpr std::uint32_t kDtChangeConsumer = std::uint32_t{ 1 } << ( kOutputChannelCount + 1 ); ///< Consumer bit of a dt-schedule change.

/**
 * @brief One time-based event.
 */
struct TimelineEntry {
    double        t = 0.0;         ///< Simulation time in ps
    bool          exact = false;   ///< land on `t` with one shortened step
    std::uint32_t consumers = 0;   ///< consumer bits that are served at `t`
};

/**
 * @brief Time-ordered events of one run with a cursor, plus the lazy tick grid of the simulation-time cadences.
 * @note The class is a plain value type: sync() rebuilds the entries from the parameters whenever
 * they differ from the ones it was last built from, so live edits of the schedule are picked up.
 */
class EventTimeline {
public:
    /**
     * @brief Starts a run at @p t_start: every cadence grid is anchored there and earlier events are dropped.
     * @param[in] t_start [double] Simulation time the run starts at, in ps.
     */
    void reset( double t_start );

    /**
     * @brief Rebuilds the entries when the schedule, the `at` dump list, the dt schedule or `t_max` changed.
     * @param[in] schedule [const OutputSchedule&] Channel cadences and `at` lists.
     * @param[in] dump_at [const std::vector<AtTime>&] Times of the file-output `at` dumps.
     * @param[in] dt_schedule [const std::vector<std::pair<Type::real, Type::real>>&] Sorted (trigger time, new dt) pairs.
     * @param[in] t_max [double] End time of the run in ps; a percentage resolves against it.
     * @param[in] dt [double] Current timestep in ps; exact events closer than a hundredth of it are merged, with a warning.
     * @param[in] t_now [double] Current simulation time; a changed cadence restarts its grid here and events at or before the last advance() are dropped.
     */
    void sync( const OutputSchedule& schedule, const std::vector<AtTime>& dump_at,
               const std::vector<std::pair<Type::real, Type::real>>& dt_schedule,
               double t_max, double dt, double t_now );

    /**
     * @brief Time of the earliest pending exact event.
     * @return [double] Simulation time in ps, or infinity when no exact event is pending.
     */
    double nextExactTime() const;

    /**
     * @brief Passes every event whose time is at or before @p t and moves the tick grids past @p t.
     * @details A tick fires once @p t is within landingTolerance() of it, and its next grid point is the first one beyond @p t plus that same tolerance, so a step that lands just short of a tick can never fire it twice.
     * @param[in] t [double] Current simulation time in ps.
     * @return [std::uint32_t] Consumer bits of the events and ticks that fired; an event fires once.
     */
    std::uint32_t advance( double t );

    /**
     * @brief The resolved entries, in time order.
     * @return [const std::vector<TimelineEntry>&] Entries including the ones already passed.
     */
    const std::vector<TimelineEntry>& entries() const { return entries_; }

    /**
     * @brief Time of the earliest pending approximate event.
     * The solver ends a batch on the first step at or past it, so the event fires at most one dt late
     * without any step being shortened. Events only the `stability` channel waits for are left out:
     * their lateness does not matter and they must not cut a batch.
     * @return [double] Simulation time in ps, or infinity when no approximate event is pending.
     */
    double nextApproximateTime() const;

    /**
     * @brief Number of distinct exact events the last rebuild merged because they were closer than a hundredth of the timestep.
     * @return [std::size_t] Merge count of the current entries; 0 after reset().
     */
    std::size_t mergedCount() const { return merged_; }

    /**
     * @brief Tolerance within which a step counts as having landed on an event time.
     * @param[in] t [double] Event time in ps.
     * @return [double] `1e-9 * max(1, |t|)` ps.
     */
    static double landingTolerance( double t );

private:
    /**
     * @brief Lazy tick grid of one channel with a simulation-time cadence.
     */
    struct Tick {
        bool   active = false;   ///< the channel has an enabled ps cadence
        bool   exact = false;    ///< ticks are exact events
        double value = 0.0;      ///< cadence in ps
        double anchor = 0.0;     ///< grid origin
        double next = 0.0;       ///< next tick time
    };

    std::vector<TimelineEntry>                 entries_;      ///< `at` and dt-change events in time order
    std::size_t                                cursor_ = 0;   ///< first entry not yet passed
    std::array<Tick, kOutputChannelCount>      ticks_{};      ///< per-channel cadence ticks
    double                                     last_t_ = -std::numeric_limits<double>::infinity(); ///< time of the last advance()
    double                                     t_start_ = 0.0; ///< start of the run
    bool                                       built_ = false; ///< sync() ran at least once
    std::size_t                                merged_ = 0;   ///< exact events merged by the last rebuild
    double                                     built_t_max_ = 0.0; ///< `t_max` the entries were built for
    std::vector<AtTime>                        built_dump_;   ///< dump list the entries were built from
    std::vector<std::pair<Type::real, Type::real>> built_dt_; ///< dt schedule the entries were built from
    std::array<std::vector<AtTime>, kOutputChannelCount> built_at_{}; ///< channel `at` lists the entries were built from
};

}
