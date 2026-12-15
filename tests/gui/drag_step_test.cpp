/**
 * @file drag_step_test.cpp
 * @brief Pins the drag and arrow-step value rules of the number fields (gui/widgets/drag_step.hpp).
 */

#include <cmath>
#include <cstdio>
#include <limits>

#include "gui/widgets/drag_step.hpp"

using namespace PHOENIX::Gui;

static int g_failures = 0;
static int g_checks   = 0;

#define CHECK( cond, msg )                                               \
    do {                                                                 \
        ++g_checks;                                                      \
        if ( !( cond ) ) {                                               \
            ++g_failures;                                                \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                                \
    } while ( 0 )

static constexpr double kLo   = -std::numeric_limits<double>::max(); ///< Unbounded lower bound.
static constexpr double kHi   = std::numeric_limits<double>::max();  ///< Unbounded upper bound.
static constexpr double kSnap = 40.0;                                ///< Pixels per snap step.

/**
 * @brief Relative closeness for floating-point results.
 * @param[in] a [double] Value.
 * @param[in] b [double] Expected value.
 * @return [bool] True when they agree to 1e-12 relative (absolute near zero).
 */
static bool near( double a, double b ) {
    return std::fabs( a - b ) <= 1e-12 * std::max( 1.0, std::fabs( b ) );
}

/**
 * @brief Pins the plain drag: 1 % of the press value per pixel, constant, linear in the travel, Shift a tenth.
 */
static void testPlain() {
    std::printf( "-- unit: plain drag --\n" );
    const DragModifiers none{};
    CHECK( near( dragValue( 0.1, 0.0, 0.0, false, none, kSnap, kLo, kHi ), 0.1 ), "no travel keeps the press value" );
    CHECK( near( dragValue( 0.1, 100.0, 0.0, false, none, kSnap, kLo, kHi ), 0.2 ), "100 px adds 100 % of v0" );
    CHECK( near( dragValue( 0.1, 1000.0, 0.0, false, none, kSnap, kLo, kHi ), 1.1 ), "the step stays constant: linear, no exponential growth" );
    CHECK( near( dragValue( 0.1, -50.0, 0.0, false, none, kSnap, kLo, kHi ), 0.05 ), "dragging left decreases" );
    CHECK( near( dragValue( -2.0, 50.0, 0.0, false, none, kSnap, kLo, kHi ), -1.0 ), "the step uses |v0|, so right still increases" );
    const DragModifiers fine{ true, false, false };
    CHECK( near( dragValue( 0.1, 100.0, 0.0, false, fine, kSnap, kLo, kHi ), 0.11 ), "Shift is a tenth of the step" );
}

/**
 * @brief Pins the zero press value: the caller step, else 0.01; Alt keeps zero.
 */
static void testZero() {
    std::printf( "-- unit: zero press value --\n" );
    const DragModifiers none{};
    CHECK( near( dragValue( 0.0, 10.0, 0.0, false, none, kSnap, kLo, kHi ), 0.1 ), "zero without a caller step moves 0.01 per pixel" );
    CHECK( near( dragValue( 0.0, 10.0, 0.5, false, none, kSnap, kLo, kHi ), 5.0 ), "zero uses the caller step" );
    CHECK( near( dragValue( 0.0, 10.0, -0.5, false, none, kSnap, kLo, kHi ), 5.0 ), "the caller step is taken by magnitude" );
    CHECK( near( dragValue( 3.0, 10.0, 0.5, false, none, kSnap, kLo, kHi ), 3.3 ), "the caller step is ignored when v0 is not zero" );
    const DragModifiers alt{ false, false, true };
    CHECK( dragValue( 0.0, 400.0, 0.0, false, alt, kSnap, kLo, kHi ) == 0.0, "Alt on zero is a no-op" );
    const DragModifiers ctrl{ false, true, false };
    CHECK( near( dragValue( 0.0, 80.0, 0.0, false, ctrl, kSnap, kLo, kHi ), 0.02 ), "Ctrl on zero snaps to multiples of the fallback step" );
    CHECK( near( dragValue( 0.0, 80.0, 0.25, false, ctrl, kSnap, kLo, kHi ), 0.5 ), "Ctrl on zero uses the caller step as the unit" );
}

/**
 * @brief Pins Ctrl multiples of v0 and Alt decades, one step per snap distance, rounding to the nearest step.
 */
static void testSnaps() {
    std::printf( "-- unit: Ctrl and Alt snaps --\n" );
    const DragModifiers ctrl{ false, true, false };
    CHECK( near( dragValue( 0.3, 10.0, 0.0, false, ctrl, kSnap, kLo, kHi ), 0.3 ), "under half a snap stays at v0" );
    CHECK( near( dragValue( 0.3, 40.0, 0.0, false, ctrl, kSnap, kLo, kHi ), 0.6 ), "one snap right is 2 v0" );
    CHECK( near( dragValue( 0.3, 85.0, 0.0, false, ctrl, kSnap, kLo, kHi ), 0.9 ), "two snaps right is 3 v0" );
    CHECK( dragValue( 0.3, -40.0, 0.0, false, ctrl, kSnap, kLo, kHi ) == 0.0, "one snap left is 0" );
    CHECK( near( dragValue( 0.3, -80.0, 0.0, false, ctrl, kSnap, kLo, kHi ), -0.3 ), "two snaps left is -v0" );
    const DragModifiers alt{ false, false, true };
    CHECK( near( dragValue( 0.3, 40.0, 0.0, false, alt, kSnap, kLo, kHi ), 3.0 ), "one snap right is v0 x 10" );
    CHECK( near( dragValue( 0.3, -80.0, 0.0, false, alt, kSnap, kLo, kHi ), 0.003 ), "two snaps left is v0 / 100" );
    CHECK( near( dragValue( -2.0, 40.0, 0.0, false, alt, kSnap, kLo, kHi ), -20.0 ), "Alt keeps the sign of v0" );
    const DragModifiers both{ true, true, true };
    CHECK( near( dragValue( 0.3, 40.0, 0.0, false, both, kSnap, kLo, kHi ), 0.6 ), "Ctrl wins over Alt and Shift" );
    const DragModifiers alt_shift{ true, false, true };
    CHECK( near( dragValue( 0.3, 40.0, 0.0, false, alt_shift, kSnap, kLo, kHi ), 3.0 ), "Alt wins over Shift" );
    CHECK( near( dragValue( 0.3, 60.0, 0.0, false, ctrl, 30.0, kLo, kHi ), 0.9 ), "the snap distance is a parameter (UI scale)" );
}

/**
 * @brief Pins integer fields: rounding, the 0.05 minimum step, and a unit of at least 1 for Ctrl on zero.
 */
static void testInteger() {
    std::printf( "-- unit: integer fields --\n" );
    const DragModifiers none{};
    CHECK( dragValue( 1.0, 10.0, 0.0, true, none, kSnap, kLo, kHi ) == 2.0, "a small int moves at least 0.05 per pixel" );
    CHECK( dragValue( 1.0, 9.0, 0.0, true, none, kSnap, kLo, kHi ) == 1.0, "an int rounds to the nearest value" );
    CHECK( dragValue( 1000.0, 7.0, 0.0, true, none, kSnap, kLo, kHi ) == 1070.0, "a large int moves 1 % per pixel" );
    CHECK( dragValue( 0.0, 20.0, 0.0, true, none, kSnap, kLo, kHi ) == 1.0, "zero int uses the 0.05 floor" );
    const DragModifiers ctrl{ false, true, false };
    CHECK( dragValue( 0.0, 80.0, 0.0, true, ctrl, kSnap, kLo, kHi ) == 2.0, "Ctrl on a zero int steps by 1" );
    CHECK( dragValue( 5.0, 40.0, 0.0, true, ctrl, kSnap, kLo, kHi ) == 10.0, "Ctrl on an int is multiples of v0" );
    const DragModifiers alt{ false, false, true };
    CHECK( dragValue( 5.0, -40.0, 0.0, true, alt, kSnap, kLo, kHi ) == 1.0, "Alt on an int rounds 0.5 away from zero" );
}

/**
 * @brief Pins clamping of drags and arrow steps.
 */
static void testClamp() {
    std::printf( "-- unit: clamping --\n" );
    const DragModifiers none{};
    CHECK( dragValue( 0.5, 1000.0, 0.0, false, none, kSnap, 0.0, 1.0 ) == 1.0, "a drag clamps at the upper bound" );
    CHECK( dragValue( 0.5, -1000.0, 0.0, false, none, kSnap, 0.0, 1.0 ) == 0.0, "a drag clamps at the lower bound" );
    const DragModifiers alt{ false, false, true };
    CHECK( dragValue( 1.0, 40.0 * 400.0, 0.0, false, alt, kSnap, kLo, kHi ) == kHi, "an overflowing decade clamps to the bound" );
    CHECK( dragValue( 5.0, 1000.0, 0.0, true, none, kSnap, 0.0, 7.0 ) == 7.0, "an int drag clamps" );
    CHECK( nudgeValue( 1.0, 1, 0.0, false, 0.0, 1.0 ) == 1.0, "an arrow step clamps at the upper bound" );
    CHECK( nudgeValue( 0, -1, 0.0, true, 0.0, 10.0 ) == 0.0, "an int arrow step clamps at the lower bound" );

    const double imin = (double)std::numeric_limits<int>::min(), imax = (double)std::numeric_limits<int>::max();
    CHECK( dragValue( 4.0, 100.0, 0.0, true, none, kSnap, 1.0, imax ) == 9.0, "a min-only int range lets a drag grow (0.05 per pixel)" );
    CHECK( dragValue( 4.0, -1000.0, 0.0, true, none, kSnap, 1.0, imax ) == 1.0, "a min-only int range clamps at the minimum" );
    CHECK( nudgeValue( 4.0, 1, 0.0, true, 1.0, imax ) == 5.0, "a min-only int arrow steps up" );
    CHECK( nudgeValue( 1.0, -1, 0.0, true, 1.0, imax ) == 1.0, "a min-only int arrow stops at the minimum" );
    CHECK( dragValue( 4.0, -1000.0, 0.0, true, none, kSnap, imin, 10.0 ) == -46.0, "a max-only range leaves the low side open" );
    CHECK( dragValue( 4.0, 100.0, 0.0, true, none, kSnap, 1.0, 0.0 ) == 9.0, "a reversed range (lo > hi) is unbounded, not 0" );
    CHECK( nudgeValue( 4.0, -1, 0.0, true, 1.0, 0.0 ) == 3.0, "a reversed range leaves the arrow step unclamped" );
    CHECK( clampToBounds( 5.0, 1.0, 0.0 ) == 5.0, "clampToBounds ignores a reversed range" );
    CHECK( clampToBounds( 5.0, 0.0, 2.0 ) == 2.0, "clampToBounds clamps an ordered range" );
}

/**
 * @brief Pins the arrow step: ints by 1, floats by 1 % of the current value with the zero fallback.
 */
static void testNudge() {
    std::printf( "-- unit: arrow steps --\n" );
    CHECK( nudgeValue( 7.0, 1, 0.0, true, kLo, kHi ) == 8.0, "int right arrow adds 1" );
    CHECK( nudgeValue( 7.0, -1, 0.0, true, kLo, kHi ) == 6.0, "int left arrow subtracts 1" );
    CHECK( near( nudgeValue( 2.0, 1, 0.0, false, kLo, kHi ), 2.02 ), "float right arrow adds 1 %" );
    CHECK( near( nudgeValue( -2.0, -1, 0.0, false, kLo, kHi ), -2.02 ), "float left arrow subtracts 1 % of |v|" );
    CHECK( near( nudgeValue( 0.0, 1, 0.0, false, kLo, kHi ), 0.01 ), "float zero steps by 0.01" );
    CHECK( near( nudgeValue( 0.0, -1, 0.5, false, kLo, kHi ), -0.5 ), "float zero steps by the caller step" );
}

/**
 * @brief Entry point.
 * @return [int] 0 when every check passed.
 */
int main() {
    testPlain();
    testZero();
    testSnaps();
    testInteger();
    testClamp();
    testNudge();
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
