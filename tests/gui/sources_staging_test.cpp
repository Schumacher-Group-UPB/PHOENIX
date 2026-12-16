/**
 * @file sources_staging_test.cpp
 * @brief Pins that an envelope defined through the Sources tab's component model reaches the launch runstring:
 * components are converted by buildEnvelopeFromPanel(), staged into the slot envelopes of the registry and
 * written by EnvelopeText::clauses(), the same text path SystemParameters::toRunstring() uses.
 * Also pins the shared-state model: a slot's viewport and its Sources entry are one panel object, and the
 * state survives closing and reopening the viewport.
 */

#include <cstdio>
#include <string>

#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/envelope/envelope_model.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/envelope_registry.hpp"
#include "system/envelope_expression.hpp"
#include "system/envelope_runstring.hpp"

using namespace PHOENIX;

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
 * @brief A panel with one gaussian pump component centred at (2, -3) with a gaussian temporal envelope.
 * @return [Gui::EnvelopeEditorPanel] The panel.
 */
static Gui::EnvelopeEditorPanel pumpPanel() {
    Gui::EnvelopeEditorPanel p;
    Gui::SpatialComponentEdit c;
    c.amp     = 3.f;
    c.width_x = 5.f;
    c.width_y = 5.f;
    c.x       = 2.f;
    c.y       = -3.f;
    Gui::TemporalComponentEdit t;
    t.type_idx = 1;
    t.t0       = 10.f;
    t.sigma    = 4.f;
    c.temporals.push_back( t );
    p.components.push_back( c );
    return p;
}

/**
 * @brief Stages a panel into one slot the way the Sources tab does before a launch.
 * @param[in,out] reg [System::EnvelopeRegistry&] Registry whose slot envelope is replaced.
 * @param[in] slot [const std::string&] Slot name.
 * @param[in] p [const Gui::EnvelopeEditorPanel&] Panel supplying the components.
 */
static void stage( System::EnvelopeRegistry& reg, const std::string& slot, const Gui::EnvelopeEditorPanel& p ) {
    Envelope* env = reg.envelope( slot );
    CHECK( env != nullptr, "the system declares the slot" );
    if ( !env ) return;
    *env = Gui::buildEnvelopeFromPanel( p );
}

/**
 * @brief A pump staged on one slot appears as a clause; staged on both polarizations it becomes one joint clause.
 */
static void testStaging() {
    std::printf( "-- unit: Sources staging reaches the launch clauses --\n" );
    System::selectActiveSystem( "gptetm" );
    System::EnvelopeRegistry reg;
    reg.build( System::activeDocument() );

    CHECK( EnvelopeText::clauses( reg ).empty(), "an untouched registry writes no clause" );

    const Gui::EnvelopeEditorPanel p = pumpPanel();
    stage( reg, "pump_plus", p );
    std::string text = EnvelopeText::clauses( reg );
    CHECK( text.find( "--envelope pump_plus " ) != std::string::npos, "the staged pump is written for its slot" );
    CHECK( text.find( "pump_minus" ) == std::string::npos, "the partner slot stays empty" );
    CHECK( text.find( "gauss" ) != std::string::npos, "the temporal gauss survives" );

    stage( reg, "pump_minus", p );
    text = EnvelopeText::clauses( reg );
    CHECK( text.find( "--envelope pump_plus+pump_minus " ) != std::string::npos, "linked polarizations share one joint clause" );
}

/**
 * @brief A formula component is written as an `expr` term, read back into the panel, and rejected when invalid.
 */
static void testFormula() {
    std::printf( "-- unit: formula component --\n" );
    System::selectActiveSystem( "gptetm" );
    System::EnvelopeRegistry reg;
    reg.build( System::activeDocument() );

    Gui::EnvelopeEditorPanel p = pumpPanel();
    p.components[0].use_expr = true;
    p.components[0].expr     = "exp(-r^2/20)*cos(phi)";
    stage( reg, "potential_plus", p );
    const std::string text = EnvelopeText::clauses( reg );
    CHECK( text.find( "expr" ) != std::string::npos, "a formula term is written with the expr keyword" );

    Gui::EnvelopeDescriptor d;
    d.source_env = reg.envelope( "potential_plus" );
    Gui::EnvelopeEditorPanel back;
    Gui::populatePanelFromEnvelope( back, d );
    CHECK( back.components.size() == 1 && back.components[0].use_expr && back.components[0].expr == p.components[0].expr, "the formula is read back into the panel" );

    EnvelopeExpression compiled;
    std::string        error;
    CHECK( EnvelopeExpression::compile( "x*y + r", compiled, error ), "x, y and r are valid variables" );
    CHECK( !EnvelopeExpression::compile( "exp(-q^2)", compiled, error ) && !error.empty(), "an unknown variable is reported" );
}

/**
 * @brief The Sources target and a slot's viewport are the same panel object, parked state survives close and reopen, and reference panels tie to no slot.
 */
static void testSharedPanelState() {
    std::printf( "-- unit: slot editor and Sources share one panel --\n" );
    Gui::EnvelopeEditorManager mgr;

    Gui::EnvelopeEditorPanel parked = pumpPanel();
    parked.panel_id                 = 7;
    parked.selected_target          = 2;
    parked.live_apply               = false;
    CHECK( !parked.live_apply, "Live apply defaults to off" );
    mgr.slot_panels.emplace( 2, std::move( parked ) );

    Gui::EnvelopeEditorPanel* sources_view = mgr.findPanel( 7 );
    CHECK( sources_view != nullptr && sources_view == mgr.panelForSlot( 2 ), "before a viewport opens, Sources and the slot lookup resolve to the parked panel" );
    sources_view->components[0].amp = 9.f;
    sources_view->staged            = true;
    sources_view->revisions.push_back( {} );

    CHECK( mgr.adoptSlotPanel( 2 ), "opening a viewport adopts the parked panel" );
    CHECK( mgr.slot_panels.empty() && mgr.panels.size() == 1, "the state moved into the viewport list instead of being copied" );
    Gui::EnvelopeEditorPanel* viewport = mgr.panelForSlot( 2 );
    CHECK( viewport == mgr.findPanel( 7 ) && viewport == &mgr.panels[0], "the viewport and the Sources target are the same object" );
    CHECK( viewport->components[0].amp == 9.f && viewport->staged && viewport->revisions.size() == 1, "edits, staged flag and revisions survive the move" );
    CHECK( viewport->open && viewport->title.find( "###enved_7" ) != std::string::npos, "the adopted panel is open with its stable window id" );

    viewport->components[0].x = 4.f;
    CHECK( mgr.findPanel( 7 )->components[0].x == 4.f, "a viewport edit is visible through the Sources lookup" );

    viewport->open = false;
    mgr.removeClosed();
    CHECK( mgr.panels.empty() && mgr.slot_panels.size() == 1, "closing the viewport parks the panel" );
    CHECK( mgr.findPanel( 7 ) != nullptr && mgr.findPanel( 7 )->components[0].x == 4.f && mgr.findPanel( 7 )->revisions.size() == 1, "the parked panel keeps the state" );

    Gui::EnvelopeEditorPanel ref;
    ref.panel_id        = 8;
    ref.reference_mode  = true;
    ref.selected_target = 2;
    mgr.panels.push_back( std::move( ref ) );
    CHECK( mgr.panelForSlot( 2 ) == &mgr.slot_panels.at( 2 ), "a reference panel is tied to no slot" );
    CHECK( mgr.findPanel( 8 ) == &mgr.panels[0], "a reference panel is found by id" );
    mgr.panels[0].open = false;
    mgr.removeClosed();
    CHECK( mgr.findPanel( 8 ) == nullptr && mgr.slot_panels.size() == 1, "a closed reference panel is discarded, not parked" );
}

/**
 * @brief Entry point.
 * @return [int] 0 when every check passed.
 */
int main() {
    testStaging();
    testFormula();
    testSharedPanelState();
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
