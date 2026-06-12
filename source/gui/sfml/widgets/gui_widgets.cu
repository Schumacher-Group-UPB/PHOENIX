#ifdef SFML_RENDER

#include "source/gui/sfml/widgets/gui_widgets.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <iomanip>
#include <sstream>

namespace PHOENIX::Gui {

void attachTooltip( const char* fmt, ... ) {
    if ( !ImGui::IsItemHovered() ) return;
    char buf[512];
    va_list args;
    va_start( args, fmt );
    vsnprintf( buf, sizeof( buf ), fmt, args );
    va_end( args );
    ImGui::SetTooltip( "%s", buf );
}

bool radioRow( const char* const* names, int count, int& idx, unsigned disabled_mask ) {
    bool changed = false;
    for ( int i = 0; i < count; i++ ) {
        if ( i > 0 ) ImGui::SameLine();
        const bool disabled = ( disabled_mask >> i ) & 1u;
        if ( disabled ) ImGui::BeginDisabled();
        if ( ImGui::RadioButton( names[i], idx == i ) ) {
            idx     = i;
            changed = true;
        }
        if ( disabled ) ImGui::EndDisabled();
    }
    return changed;
}

bool labeledFloat( const char* label, const char* id, float& v, const char* format ) {
    ImGui::TextUnformatted( label );
    ImGui::SetNextItemWidth( -1.f );
    return ImGui::InputFloat( id, &v, 0.f, 0.f, format );
}

bool labeledInt( const char* label, const char* id, int& v ) {
    ImGui::TextUnformatted( label );
    ImGui::SetNextItemWidth( -1.f );
    return ImGui::InputInt( id, &v );
}

bool inputReal( const char* label, Type::real& v ) {
    double d = static_cast<double>( v );
    if ( ImGui::InputDouble( label, &d, 0.0, 0.0, "%.6g" ) ) {
        v = static_cast<Type::real>( d );
        return true;
    }
    return false;
}

bool toggleButton( const char* label_off, const char* label_on, bool& state, ImVec4 base_color ) {
    if ( state ) {
        ImGui::PushStyleColor( ImGuiCol_Button,        ImVec4( base_color.x, base_color.y, base_color.z, 0.85f ) );
        ImGui::PushStyleColor( ImGuiCol_ButtonHovered, ImVec4( base_color.x * 1.1f, base_color.y * 1.1f, base_color.z * 1.1f, 0.95f ) );
        ImGui::PushStyleColor( ImGuiCol_ButtonActive,  ImVec4( base_color.x * 0.85f, base_color.y * 0.85f, base_color.z * 0.85f, 1.0f ) );
    }
    const bool clicked = ImGui::SmallButton( state && label_on ? label_on : label_off );
    if ( state ) ImGui::PopStyleColor( 3 );
    if ( clicked ) state = !state;
    return clicked;
}

bool histWindowSlider( const char* id, int& value, int min_value, int max_value ) {
    value = std::clamp( value, min_value, max_value );
    char wlabel[32];
    if ( value >= max_value ) std::snprintf( wlabel, sizeof( wlabel ), "Window: All" );
    else                      std::snprintf( wlabel, sizeof( wlabel ), "Window: %d", value );
    ImGui::SetNextItemWidth( -1.f );
    return ImGui::SliderInt( id, &value, min_value, max_value, wlabel );
}

bool displayModeCombo( const char* id, int& mode_int ) {
    static const char* s_mode_names[] = { "|.|^2", "|.|", "Re", "Im", "arg" };
    bool changed = false;
    if ( ImGui::BeginCombo( id, s_mode_names[std::clamp( mode_int, 0, 4 )] ) ) {
        for ( int m = 0; m < 5; m++ ) {
            bool sel = ( mode_int == m );
            if ( ImGui::Selectable( s_mode_names[m], sel ) ) { mode_int = m; changed = true; }
            if ( sel ) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    attachTooltip( "How to visualize the complex matrix" );
    return changed;
}

std::string stripImGuiId( const std::string& title ) {
    auto pos = title.find( "##" );
    return ( pos != std::string::npos ) ? title.substr( 0, pos ) : title;
}

std::string formatScientific( Type::real in ) {
    std::stringstream ss;
    ss << std::scientific << std::setprecision( 2 ) << in;
    return ss.str();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
