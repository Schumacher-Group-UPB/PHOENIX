// timeline_recorder_test.cpp — host-only test for the GUI TimelineRecorder's
// gesture coalescing (one event per slider drag) and the ChangeTimeline replay
// cursor. No SFML window: the recorder is a plain header over ChangeTimeline.

#define SFML_RENDER

#include <cstdio>
#include <string>

#include "gui/core/timeline_recorder.hpp"

using namespace PHOENIX;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK( cond, msg )                                              \
    do {                                                                \
        ++g_checks;                                                     \
        if ( !( cond ) ) {                                              \
            ++g_failures;                                               \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                               \
    } while ( 0 )

static void testDragCoalescesToOneEvent() {
    std::printf( "-- unit: drag coalescing --\n" );
    ChangeTimeline tl;
    Gui::TimelineRecorder rec( tl );
    rec.recording = true;

    // A drag: the first frame appends, the rest update the same event in place.
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.1", 10, 5.0 );
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.2", 11, 5.0 );
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.3", 12, 5.0 );
    rec.endGesture( "--tstep" );

    CHECK( tl.eventCount() == 1, "a whole drag is one event" );
    CHECK( tl.events[0].value == "0.3", "the event holds the final value" );
    CHECK( tl.events[0].applied, "a live-recorded event is marked applied" );

    // A second, separate drag of the same key is a new event.
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.4", 20, 6.0 );
    rec.endGesture( "--tstep" );
    CHECK( tl.eventCount() == 2, "a second gesture is a second event" );

    // Interleaving a different key does not merge into the wrong event.
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tmax", "9", 21, 6.0 );
    rec.endGesture( "--tmax" );
    CHECK( tl.eventCount() == 3, "a different key appends" );
    CHECK( tl.events.back().key == "--tmax", "the new event is the other key" );
}

static void testDiscreteRecordAndReplay() {
    std::printf( "-- unit: discrete record + replay --\n" );
    ChangeTimeline tl;
    Gui::TimelineRecorder rec( tl );
    rec.recording = true;

    // Discrete edits (Apply Now, envelope apply, snapshot) always append.
    rec.record( EventCategory::Parameter, "--tmax", "100", 0, 0.0 );
    rec.record( EventCategory::Parameter, "--tmax", "200", 0, 0.0 );
    CHECK( tl.eventCount() == 2, "discrete records append" );

    // A discrete record ends any open gesture.
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.1", 1, 0.0 );
    rec.record( EventCategory::Envelope, "pump", "load", 1, 0.0 );
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.9", 2, 0.0 );
    CHECK( tl.eventCount() == 5, "record() closes the coalescing gesture" );

    // Replay cursor + applied flags.
    tl.resetReplay();
    CHECK( tl.peek().has_value() && !tl.peek()->applied, "resetReplay re-arms events" );
    const auto first = tl.peek();
    CHECK( first && first->key == "--tmax", "events stay in insertion order" );
    tl.markCurrentApplied();
    CHECK( tl.events[0].applied, "markCurrentApplied flags the cursor" );
    tl.advanceEvent();
    CHECK( tl.nextEventIndex() == 1, "cursor advances" );
}

int main() {
    testDragCoalescesToOneEvent();
    testDiscreteRecordAndReplay();
    std::printf( "\n%d/%d checks passed.\n", g_checks - g_failures, g_checks );
    return g_failures == 0 ? 0 : 1;
}
