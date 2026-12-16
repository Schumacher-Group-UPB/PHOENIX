/**
 * @file envelope_panels.cpp
 * @brief Ownership of the envelope editor panels: lookup by id and by slot, parking of closed viewports and re-adoption.
 * Pure container logic with no GUI context, so it is linkable into tests.
 */

#ifdef SFML_RENDER

#include "gui/envelope/envelope_editor_window.hpp"

#include <algorithm>
#include <utility>

namespace PHOENIX::Gui {

EnvelopeEditorPanel* EnvelopeEditorManager::findPanel( int panel_id ) {
    for ( auto& p : panels )
        if ( p.panel_id == panel_id ) return &p;
    for ( auto& [slot, p] : slot_panels )
        if ( p.panel_id == panel_id ) return &p;
    return nullptr;
}

EnvelopeEditorPanel* EnvelopeEditorManager::panelForSlot( int slot ) {
    for ( auto& p : panels )
        if ( !p.reference_mode && p.selected_target == slot ) return &p;
    const auto it = slot_panels.find( slot );
    return it == slot_panels.end() ? nullptr : &it->second;
}

bool EnvelopeEditorManager::adoptSlotPanel( int slot ) {
    const auto it = slot_panels.find( slot );
    if ( it == slot_panels.end() ) return false;
    EnvelopeEditorPanel p = std::move( it->second );
    slot_panels.erase( it );
    p.open  = true;
    p.title = "Envelope Editor###enved_" + std::to_string( p.panel_id );
    panels.push_back( std::move( p ) );
    return true;
}

void EnvelopeEditorManager::removeClosed() {
    for ( auto& p : panels )
        if ( !p.open && !p.reference_mode ) slot_panels.insert_or_assign( p.selected_target, std::move( p ) );
    panels.erase(
        std::remove_if( panels.begin(), panels.end(),
                        []( const EnvelopeEditorPanel& p ) { return !p.open; } ),
        panels.end() );
}

}

#endif
