/**
 * @file event_timeline.cpp
 * @brief EventTimeline: resolution of `at` lists, cadence ticks and dt changes into one ordered event stream.
 */

#include "system/event_timeline.hpp"

#include <algorithm>
#include <cmath>

namespace PHOENIX {

namespace {

/**
 * @brief Fraction of the timestep below which two distinct exact events merge into one.
 */
constexpr double kMergeFractionOfDt = 0.01;

}

double EventTimeline::landingTolerance( double t ) {
    return 1e-9 * std::max( 1.0, std::fabs( t ) );
}

void EventTimeline::reset( double t_start ) {
    entries_.clear();
    cursor_ = 0;
    ticks_ = {};
    last_t_ = -std::numeric_limits<double>::infinity();
    t_start_ = t_start;
    built_ = false;
    merged_ = 0;
    built_dump_.clear();
    built_dt_.clear();
    for ( auto& list : built_at_ ) list.clear();
}

void EventTimeline::sync( const OutputSchedule& schedule, const std::vector<AtTime>& dump_at,
                          const std::vector<std::pair<Type::real, Type::real>>& dt_schedule,
                          double t_max, double dt, double t_now ) {
    for ( int c = 0; c < kOutputChannelCount; ++c ) {
        const Cadence& cad = schedule.effective( static_cast<OutputChannel>( c ) );
        Tick&          tk = ticks_[static_cast<std::size_t>( c )];
        const bool     active = cad.enabled && cad.unit == CadenceUnit::Picoseconds && cad.value > 0;
        if ( active == tk.active && ( !active || ( cad.value == tk.value && cad.exact == tk.exact ) ) ) continue;
        tk.active = active;
        tk.exact = cad.exact;
        tk.value = cad.value;
        tk.anchor = built_ ? t_now : t_start_;
        tk.next = tk.anchor + tk.value;
    }

    bool changed = !built_ || t_max != built_t_max_ || dump_at != built_dump_ || dt_schedule != built_dt_;
    for ( int c = 0; c < kOutputChannelCount && !changed; ++c )
        changed = schedule.at[static_cast<std::size_t>( c )] != built_at_[static_cast<std::size_t>( c )];
    if ( !changed ) return;

    std::vector<TimelineEntry> raw;
    const auto add = [&]( double t, bool exact, std::uint32_t consumers ) {
        if ( t < t_start_ - landingTolerance( t_start_ ) ) return;
        if ( t <= last_t_ ) return;
        raw.push_back( { t, exact, consumers } );
    };
    for ( int c = 0; c < kOutputChannelCount; ++c )
        for ( const AtTime& a : schedule.at[static_cast<std::size_t>( c )] )
            add( resolveAtTime( a, t_max ), a.exact, channelConsumer( static_cast<OutputChannel>( c ) ) );
    for ( const AtTime& a : dump_at )
        add( resolveAtTime( a, t_max ), a.exact, kDumpConsumer );
    for ( const auto& change : dt_schedule )
        if ( change.first > t_start_ ) add( change.first, true, kDtChangeConsumer );
    std::stable_sort( raw.begin(), raw.end(), []( const TimelineEntry& a, const TimelineEntry& b ) { return a.t < b.t; } );

    entries_.clear();
    merged_ = 0;
    for ( const TimelineEntry& e : raw ) {
        if ( !entries_.empty() ) {
            TimelineEntry& prev = entries_.back();
            const double   gap = e.t - prev.t;
            const bool     same = gap <= landingTolerance( prev.t );
            const bool     close = e.exact && prev.exact && gap < kMergeFractionOfDt * dt;
            if ( same || close ) {
                prev.consumers |= e.consumers;
                prev.exact = prev.exact || e.exact;
                if ( !same ) ++merged_;
                continue;
            }
        }
        entries_.push_back( e );
    }
    cursor_ = 0;
    built_ = true;
    built_t_max_ = t_max;
    built_dump_ = dump_at;
    built_dt_ = dt_schedule;
    for ( int c = 0; c < kOutputChannelCount; ++c )
        built_at_[static_cast<std::size_t>( c )] = schedule.at[static_cast<std::size_t>( c )];
}

double EventTimeline::nextApproximateTime() const {
    constexpr std::uint32_t kStabilityOnly = channelConsumer( OutputChannel::Stability );
    double best = std::numeric_limits<double>::infinity();
    for ( std::size_t k = cursor_; k < entries_.size(); ++k ) {
        if ( entries_[k].exact || entries_[k].consumers == kStabilityOnly ) continue;
        best = entries_[k].t;
        break;
    }
    for ( int c = 0; c < kOutputChannelCount; ++c ) {
        const Tick& tk = ticks_[static_cast<std::size_t>( c )];
        if ( tk.active && !tk.exact && c != static_cast<int>( OutputChannel::Stability ) ) best = std::min( best, tk.next );
    }
    return best;
}

double EventTimeline::nextExactTime() const {
    double best = std::numeric_limits<double>::infinity();
    for ( std::size_t k = cursor_; k < entries_.size(); ++k ) {
        if ( !entries_[k].exact ) continue;
        best = entries_[k].t;
        break;
    }
    for ( const Tick& tk : ticks_ )
        if ( tk.active && tk.exact ) best = std::min( best, tk.next );
    return best;
}

std::uint32_t EventTimeline::advance( double t ) {
    std::uint32_t fired = 0;
    for ( int c = 0; c < kOutputChannelCount; ++c ) {
        Tick& tk = ticks_[static_cast<std::size_t>( c )];
        if ( !tk.active || t < tk.next - landingTolerance( tk.next ) ) continue;
        fired |= channelConsumer( static_cast<OutputChannel>( c ) );
        const double k = std::floor( ( t + landingTolerance( t ) - tk.anchor ) / tk.value ) + 1.0;
        tk.next = tk.anchor + k * tk.value;
    }
    while ( cursor_ < entries_.size() && t >= entries_[cursor_].t - landingTolerance( entries_[cursor_].t ) ) {
        if ( entries_[cursor_].t >= built_t_max_ - landingTolerance( built_t_max_ ) && t < built_t_max_ ) break;
        fired |= entries_[cursor_].consumers;
        ++cursor_;
    }
    last_t_ = t;
    return fired;
}

}
