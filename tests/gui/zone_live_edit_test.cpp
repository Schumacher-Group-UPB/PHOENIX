/**
 * @file zone_live_edit_test.cpp
 * @brief Pins the pure part of the live zone edit of the GUI: planZoneMove() (the list after a drag of one zone, finer zones inside it moving along,
 * an impossible move reported as text instead of thrown) and the zone selection that follows a zone through an edit.
 */

#include <cstdio>
#include <string>
#include <vector>

#include "gui/core/zone_staging.hpp"

using namespace PHOENIX;
using namespace PHOENIX::Zones;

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

/**
 * @brief A zone.
 * @param[in] level [int] Refinement level.
 * @param[in] x0 [int] First column.
 * @param[in] y0 [int] First row.
 * @param[in] x1 [int] End column.
 * @param[in] y1 [int] End row.
 * @return [Zone] The zone.
 */
static Zone Z( int level, int x0, int y0, int x1, int y1 ) { return Zone{ level, x0, y0, x1, y1 }; }

/**
 * @brief Tests the move plan on a nested stack: the children move along, a collision with the wall is rejected, a zero displacement keeps the list.
 */
static void testMovePlan() {
    const GridSpec grid{ 200, 200, 199.0, 199.0, false, false };
    const ZoneRules rules;
    const std::vector<Zone> stack = { Z( 1, 40, 40, 140, 140 ), Z( 2, 60, 60, 100, 100 ), Z( 1, 150, 40, 185, 90 ) };

    const Gui::ZoneMovePlan moved = Gui::planZoneMove( stack, 0, 5, -3, grid, rules );
    CHECK( moved.ok() && moved.zones.size() == 3, "a possible move yields the list" );
    CHECK( moved.zones[0] == Z( 1, 45, 37, 145, 137 ) && moved.zones[1] == Z( 2, 65, 57, 105, 97 ), "the dragged zone and the zone inside it move together" );
    CHECK( moved.zones[2] == stack[2], "an unrelated zone stays" );

    const Gui::ZoneMovePlan alone = Gui::planZoneMove( stack, 1, 4, 4, grid, rules );
    CHECK( alone.ok() && alone.zones[0] == stack[0] && alone.zones[1] == Z( 2, 64, 64, 104, 104 ), "a child moves without its parent" );

    const std::vector<Zone> pair = { Z( 1, 40, 40, 100, 100 ), Z( 1, 110, 40, 140, 100 ) };
    const Gui::ZoneMovePlan absorbed = Gui::planZoneMove( pair, 1, -40, 0, grid, rules );
    CHECK( absorbed.ok() && absorbed.zones.size() == 1 && absorbed.zones[0] == pair[0], "a zone dragged into a zone of its level is absorbed" );

    CHECK( Gui::findZoneHolding( absorbed.zones, Z( 1, 70, 40, 100, 100 ), grid ) == 0, "the absorbing zone holds the zone dragged into it" );
    CHECK( Gui::findZoneHolding( moved.zones, Z( 1, 45, 37, 145, 137 ), grid ) == 0, "a moved zone that stays is found at its own index" );
    CHECK( Gui::findZoneHolding( moved.zones, Z( 1, 150, 40, 185, 90 ), grid ) == 2, "a zone of the list is found at its index" );
    CHECK( Gui::findZoneHolding( moved.zones, Z( 3, 45, 37, 145, 137 ), grid ) == -1, "no zone of another level holds it" );

    const Gui::ZoneMovePlan wall = Gui::planZoneMove( stack, 2, 20, 0, grid, rules );
    CHECK( !wall.ok() && wall.zones.empty(), "a move into the wall is rejected with an empty list" );
    CHECK( wall.error.rfind( "Cannot move zone", 0 ) == 0, "the rejection carries the library message" );

    const Gui::ZoneMovePlan leave = Gui::planZoneMove( stack, 1, 45, 0, grid, rules );
    CHECK( !leave.ok() && leave.error.find( "Nesting violated" ) != std::string::npos, "a child cannot leave its parent" );

    const Gui::ZoneMovePlan none = Gui::planZoneMove( stack, 0, 0, 0, grid, rules );
    CHECK( none.ok() && none.zones == stack, "a zero displacement keeps the list" );

    const Gui::ZoneMovePlan bad = Gui::planZoneMove( stack, 7, 1, 0, grid, rules );
    CHECK( !bad.ok() && !bad.error.empty(), "a missing zone is an error text, not an exception" );
}

/**
 * @brief Tests that the selection follows the moved zone and drops when the zone is gone.
 */
static void testSelection() {
    const std::vector<Zone> before = { Z( 1, 10, 10, 50, 50 ), Z( 1, 60, 10, 90, 50 ) };
    const std::vector<Zone> after  = { Z( 1, 60, 10, 90, 50 ), Z( 1, 12, 10, 52, 50 ) };
    CHECK( Gui::resolveZoneSelection( after, 1, after[1] ) == 1, "the index holds while the zone is still there" );
    CHECK( Gui::resolveZoneSelection( after, 0, before[1] ) == 0, "the selection finds a zone that moved in the list" );
    CHECK( Gui::resolveZoneSelection( after, 0, before[0] ) == -1, "the selection drops when the zone changed" );
}

/**
 * @brief Runs the checks.
 * @return [int] 0 when every check passed.
 */
int main() {
    testMovePlan();
    testSelection();
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
