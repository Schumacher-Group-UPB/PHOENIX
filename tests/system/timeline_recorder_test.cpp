/**
 * @file timeline_recorder_test.cpp
 * @brief Pins gesture coalescing in the timeline recorder and the change-timeline replay cursor.
 */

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

/**
 * @brief Pins that a whole slider drag collapses into one event holding its final value.
 */
static void testDragCoalescesToOneEvent() {
    std::printf( "-- unit: drag coalescing --\n" );
    ChangeTimeline tl;
    Gui::TimelineRecorder rec( tl );
    rec.recording = true;

    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.1", 10, 5.0 );
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.2", 11, 5.0 );
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.3", 12, 5.0 );
    rec.endGesture( "--tstep" );

    CHECK( tl.eventCount() == 1, "a whole drag is one event" );
    CHECK( tl.events[0].value == "0.3", "the event holds the final value" );
    CHECK( tl.events[0].applied, "a live-recorded event is marked applied" );

    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.4", 20, 6.0 );
    rec.endGesture( "--tstep" );
    CHECK( tl.eventCount() == 2, "a second gesture is a second event" );

    rec.beginOrContinueGesture( EventCategory::Parameter, "--tmax", "9", 21, 6.0 );
    rec.endGesture( "--tmax" );
    CHECK( tl.eventCount() == 3, "a different key appends" );
    CHECK( tl.events.back().key == "--tmax", "the new event is the other key" );
}

/**
 * @brief Pins that discrete records append, close any open gesture, and stay replayable in order.
 */
static void testDiscreteRecordAndReplay() {
    std::printf( "-- unit: discrete record + replay --\n" );
    ChangeTimeline tl;
    Gui::TimelineRecorder rec( tl );
    rec.recording = true;

    rec.record( EventCategory::Parameter, "--tmax", "100", 0, 0.0 );
    rec.record( EventCategory::Parameter, "--tmax", "200", 0, 0.0 );
    CHECK( tl.eventCount() == 2, "discrete records append" );

    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.1", 1, 0.0 );
    rec.record( EventCategory::Envelope, "pump", "load", 1, 0.0 );
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.9", 2, 0.0 );
    CHECK( tl.eventCount() == 5, "record() closes the coalescing gesture" );

    tl.resetReplay();
    CHECK( tl.peek().has_value() && !tl.peek()->applied, "resetReplay re-arms events" );
    const auto first = tl.peek();
    CHECK( first && first->key == "--tmax", "events stay in insertion order" );
    tl.markCurrentApplied();
    CHECK( tl.events[0].applied, "markCurrentApplied flags the cursor" );
    tl.advanceEvent();
    CHECK( tl.nextEventIndex() == 1, "cursor advances" );
}

/**
 * @brief Pins that a cancelled drag leaves no event, and that cancelling only touches its own active gesture.
 */
static void testCancelledDragLeavesNoEvent() {
    std::printf( "-- unit: cancelled drag --\n" );
    ChangeTimeline tl;
    Gui::TimelineRecorder rec( tl );
    rec.recording = true;

    rec.record( EventCategory::Parameter, "--tmax", "100", 0, 0.0 );
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.2", 1, 0.0 );
    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.1", 2, 0.0 );
    rec.cancelGesture( "--tstep" );
    rec.endGesture( "--tstep" );
    CHECK( tl.eventCount() == 1 && tl.events[0].key == "--tmax", "a cancelled drag drops its event and keeps the earlier one" );

    rec.cancelGesture( "--tmax" );
    CHECK( tl.eventCount() == 1, "cancelling without an active gesture removes nothing" );

    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.3", 3, 0.0 );
    rec.cancelGesture( "--tmax" );
    CHECK( tl.eventCount() == 2, "cancelling another key keeps the active gesture's event" );
    rec.endGesture( "--tstep" );
    rec.cancelGesture( "--tstep" );
    CHECK( tl.eventCount() == 2, "an ended gesture cannot be cancelled" );

    rec.beginOrContinueGesture( EventCategory::Parameter, "--tstep", "0.5", 4, 0.0 );
    tl.record( EventCategory::Parameter, "--tstep", "0.6", 5, 0.0 );
    rec.cancelGesture( "--tstep" );
    CHECK( tl.eventCount() == 4 && tl.events.back().value == "0.6", "cancelling never pops an event the gesture did not append" );
}

/**
 * @brief Runs the recorder cases and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testDragCoalescesToOneEvent();
    testDiscreteRecordAndReplay();
    testCancelledDragLeavesNoEvent();
    std::printf( "\n%d/%d checks passed.\n", g_checks - g_failures, g_checks );
    return g_failures == 0 ? 0 : 1;
}
