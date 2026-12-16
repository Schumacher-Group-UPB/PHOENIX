/**
 * @file sidebar_rows.cpp
 * @brief Property rows for editor settings sidebars.
 */

#ifdef SFML_RENDER

#include "gui/widgets/sidebar_rows.hpp"

#include "gui/widgets/controls.hpp"

namespace PHOENIX::Gui {

bool switchRow( const char* label, bool& v, const char* desc ) {
    RowOpts o;
    o.desc = desc;
    return propertyRow( label, o, [&]( float ) { return switchControl( "##sw", v ); } );
}

bool choiceRow( const char* label, const char* const* options, int count, int& index, const char* desc ) {
    RowOpts o;
    o.desc = desc;
    o.span = count > 3;
    return propertyRow( label, o, [&]( float w ) { return choice( "##ch", options, count, index, w ); } );
}

bool numberRow( const char* label, double& v, const char* unit, const NumberOpts& opts, const char* desc ) {
    RowOpts o;
    o.unit = unit;
    o.desc = desc;
    return propertyRow( label, o, [&]( float w ) { return numberField( "##nf", v, w, opts ); } );
}

bool floatRow( const char* label, float& v, const char* unit, const NumberOpts& opts, const char* desc ) {
    double d = static_cast<double>( v );
    if ( !numberRow( label, d, unit, opts, desc ) ) return false;
    v = static_cast<float>( d );
    return true;
}

bool intRow( const char* label, int& v, int min, int max, const char* unit, const char* desc ) {
    RowOpts o;
    o.unit = unit;
    o.desc = desc;
    return propertyRow( label, o, [&]( float w ) { return intField( "##if", v, w, min, max ); } );
}

bool autoscaleRow( const char* label, AxisFollow& f ) {
    RowOpts o;
    o.span = true;
    const std::string id = std::string( "##as_" ) + label;
    return propertyRow( label, o, [&]( float ) { return autoscaleButtons( id.c_str(), f ); } );
}

bool actionButton( const char* label, const char* tooltip, bool danger ) {
    const ImVec2 size( ImGui::GetContentRegionAvail().x, 0.f );
    const bool   clicked = danger ? buttonDanger( label, size ) : buttonSecondary( label, size );
    if ( tooltip && ImGui::IsItemHovered() ) tooltipRich( tooltip );
    return clicked;
}

}

#endif
