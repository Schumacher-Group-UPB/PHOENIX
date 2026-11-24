/**
 * @file gui_widgets.cpp
 * @brief Shared ImGui building blocks: buttons, parameter editors and modal boxes.
 */

#ifdef SFML_RENDER

#include "gui/widgets/gui_widgets.hpp"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iterator>
#include <limits>
#include <sstream>
#include <unordered_map>
#include "system/cli_clause_helpers.hpp"
#include "system/system_parameters.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/widgets/controls.hpp"

namespace PHOENIX::Gui {

namespace {

std::unordered_map<std::string, PHOENIX::ParamValue> g_param_edits; ///< Per-descriptor edit buffers. Holds an out-of-range value the user typed so the red validation border persists until the input is corrected: an ImGui editor otherwise snaps back to the last committed value on the next frame.

/**
 * @brief Validation tint for an out-of-range edit, translucent so the field text stays readable.
 * @return [ImVec4] Danger colour at 55% alpha.
 */
ImVec4 invalidColor() { return Theme::withAlpha( Theme::danger(), 0.55f ); }

/**
 * @brief Whether @p v lies inside the descriptor's declared bounds.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor supplying the optional `min` and `max`.
 * @param[in] v [Type::real] Value to test.
 * @return [bool] true when `v` respects every bound the descriptor declares (both inclusive).
 */
bool inRealRange( const PHOENIX::ParameterDescriptor& d, Type::real v ) {
    if ( d.min && v < *d.min ) return false;
    if ( d.max && v > *d.max ) return false;
    return true;
}

/**
 * @brief Renders the descriptor's bounds for the invalid-edit tooltip.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor supplying the optional `min` and `max`.
 * @return [std::string] `[min, max]`, a lower bound with a leading `>=` sign, an upper bound with `<=`, or an empty string when unbounded.
 */
std::string rangeString( const PHOENIX::ParameterDescriptor& d ) {
    if ( d.min && d.max ) {
        char buf[96];
        std::snprintf( buf, sizeof( buf ), "[%g, %g]", (double)*d.min, (double)*d.max );
        return buf;
    }
    if ( d.min ) return std::string( "\xE2\x89\xA5 " ) + std::to_string( (double)*d.min );
    if ( d.max ) return std::string( "\xE2\x89\xA4 " ) + std::to_string( (double)*d.max );
    return "";
}

/**
 * @brief Whether a parameter keeps a plain typed input instead of drag-or-edit.
 * Dragging is meaningless or dangerous for exact structural values, restart directives, enum-like
 * integers (rendered as combos anyway) and the RNG seed.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor to classify.
 * @return [bool] true for structural, restart-requiring, choice-list and `--seed` parameters.
 */
bool keepsPlainInput( const PHOENIX::ParameterDescriptor& d ) {
    if ( d.structural || d.requires_restart ) return true;
    if ( d.choices && d.choices[0] != '\0' ) return true;
    if ( d.cli_key && std::strcmp( d.cli_key, "--seed" ) == 0 ) return true;
    return false;
}

/**
 * @brief Starting drag speed for a value: 1% of its leading digit per pixel.
 * @param[in] v [double] Current parameter value.
 * @return [float] Drag speed in value units per pixel; a floor of 1e-12 stands in for a zero value.
 */
float magnitudeDragSpeed( double v ) {
    const double m = std::fabs( v ) > 1e-12 ? std::fabs( v ) : 1e-12;
    return (float)( std::pow( 10.0, std::floor( std::log10( m ) ) ) * 0.01 );
}

/**
 * @brief Per-parameter starting drag speed, before the shared acceleration ramp.
 * Explicit descriptor step first, then a finite declared span, then the live value's order of
 * magnitude, so sub-unit parameters do not jump.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Parameter descriptor supplying `step`, `min` and `max`.
 * @param[in] v [double] Current parameter value.
 * @return [float] Drag speed in value units per pixel.
 */
float paramDragSpeed( const PHOENIX::ParameterDescriptor& d, double v ) {
    if ( d.step > 0 ) return (float)d.step;
    if ( d.min && d.max ) {
        const double span = (double)*d.max - (double)*d.min;
        if ( std::isfinite( span ) && span > 0.0 ) return (float)( span * 0.002 );
    }
    return magnitudeDragSpeed( v );
}

/**
 * @brief Splits a "v1 v2 ..." choices string into a cached C-string array.
 * @param[in] choices [const char*] Space-separated choice tokens, or null for none.
 * @return [const std::vector<const char*>&] Pointers to the cached tokens; invalidated by the next call.
 */
const std::vector<const char*>& choicesList( const char* choices ) {
    static std::unordered_map<std::string, std::vector<std::string>> storage;
    static std::vector<const char*> out;
    auto& strings = storage[choices ? choices : ""];
    if ( strings.empty() && choices ) {
        std::istringstream iss( choices );
        std::string tok;
        while ( iss >> tok ) strings.push_back( tok );
    }
    out.clear();
    for ( auto& s : strings ) out.push_back( s.c_str() );
    return out;
}
}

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
        ScopedDisabled lock( ( disabled_mask >> i ) & 1u );
        if ( ImGui::RadioButton( names[i], idx == i ) ) {
            idx     = i;
            changed = true;
        }
    }
    return changed;
}

bool trackComponentCombo( const char* id, std::string& comp, int count ) {
    bool changed = false;
    ImGui::SetNextItemWidth( 90.f );
    if ( ImGui::BeginCombo( id, comp.c_str() ) ) {
        for ( int i = 0; i < count && i < (int)std::size( PHOENIX::cli::kTrackComponents ); ++i )
            if ( ImGui::Selectable( PHOENIX::cli::kTrackComponents[i], comp == PHOENIX::cli::kTrackComponents[i] ) ) {
                comp    = PHOENIX::cli::kTrackComponents[i];
                changed = true;
            }
        ImGui::EndCombo();
    }
    return changed;
}

CadenceEdit cadenceEditor( const char* id, const PHOENIX::Cadence& cur, bool active,
                           PHOENIX::Type::real dt_ps, bool show_exact ) {
    const std::string base( id ? id : "cad" );
    CadenceEdit       out;
    out.value = cur;

    if ( active ) {
        ImGui::PushStyleColor( ImGuiCol_Border, Theme::withAlpha( Theme::accent(), 0.95f ) );
        ImGui::PushStyleVar( ImGuiStyleVar_FrameBorderSize, 1.5f );
    }

    ImGui::SetNextItemWidth( 110.f );
    if ( out.value.unit == PHOENIX::CadenceUnit::Iterations ) {
        int iv = (int)std::lround( (double)out.value.value );
        if ( iv < 1 ) iv = 1;
        if ( dragOrEditInt( ( "##val" + base ).c_str(), &iv, 1.0f, 1,
                            std::numeric_limits<int>::max() ) ) {
            out.value.value = (Type::real)iv;
            out.changed     = true;
        }
    } else {
        double v = (double)out.value.value;
        const double minv = (double)dt_ps > 0.0 ? (double)dt_ps : 0.0;
        if ( dragOrEditDouble( ( "##val" + base ).c_str(), &v, magnitudeDragSpeed( v ),
                               minv, std::numeric_limits<double>::max(), "%.6g" ) ) {
            out.value.value = (Type::real)v;
            out.changed     = true;
        }
    }
    out.activated |= ImGui::IsItemActivated();

    if ( active ) { ImGui::PopStyleVar(); ImGui::PopStyleColor(); }

    ImGui::SameLine();
    ImGui::SetNextItemWidth( 70.f );
    static const char* kUnits[] = { "it", "ps", "walltime" };
    int u = out.value.unit == PHOENIX::CadenceUnit::Picoseconds ? 1
          : out.value.unit == PHOENIX::CadenceUnit::Seconds     ? 2 : 0;
    if ( ImGui::Combo( ( "##unit" + base ).c_str(), &u, kUnits, 3 ) ) {
        out.value.unit = u == 1 ? PHOENIX::CadenceUnit::Picoseconds
                       : u == 2 ? PHOENIX::CadenceUnit::Seconds
                                : PHOENIX::CadenceUnit::Iterations;
        if ( out.value.unit == PHOENIX::CadenceUnit::Iterations )
            out.value.value = (Type::real)std::max( 1.0, std::round( (double)out.value.value ) );
        out.changed = true;
    }
    out.activated |= ImGui::IsItemActivated();

    if ( show_exact && out.value.unit == PHOENIX::CadenceUnit::Picoseconds ) {
        ImGui::SameLine();
        bool exact = out.value.exact;
        if ( ImGui::Checkbox( ( "exactly##exact" + base ).c_str(), &exact ) ) {
            out.value.exact = exact;
            out.changed     = true;
        }
        out.activated |= ImGui::IsItemActivated();
        attachTooltip( "Land exactly on each tick with one shorter step. Off: a tick fires at the first step at or past\n"
                       "its time and the timestep is not changed. For exact times without the\n"
                       "extra step, relaunch with a dt that divides them." );
    }
    return out;
}

bool labeledFloat( const char* label, const char* id, float& v, const char* format ) {
    ImGui::TextUnformatted( label );
    ImGui::SetNextItemWidth( -1.f );
    return dragOrEditFloat( id, &v, 0.f, 0.f, 0.f, format );
}

bool labeledInt( const char* label, const char* id, int& v ) {
    ImGui::TextUnformatted( label );
    ImGui::SetNextItemWidth( -1.f );
    return dragOrEditInt( id, &v, 0.f, 0, 0 );
}

bool toggleButton( const char* label_off, const char* label_on, bool& state, ImVec4 base_color ) {
    if ( state ) {
        ImGui::PushStyleColor( ImGuiCol_Button,        ImVec4( base_color.x, base_color.y, base_color.z, 0.85f ) );
        ImGui::PushStyleColor( ImGuiCol_ButtonHovered, ImVec4( base_color.x * 1.1f, base_color.y * 1.1f, base_color.z * 1.1f, 0.95f ) );
        ImGui::PushStyleColor( ImGuiCol_ButtonActive,  ImVec4( base_color.x * 0.85f, base_color.y * 0.85f, base_color.z * 0.85f, 1.0f ) );
    }
    const bool clicked = ImGui::Button( state && label_on ? label_on : label_off );
    if ( state ) ImGui::PopStyleColor( 3 );
    if ( clicked ) state = !state;
    return clicked;
}

namespace {

/**
 * @brief Shared tinted-button body for accentButton() and dangerButton().
 * @param[in] label [const char*] Button label, including any `##id` suffix.
 * @param[in] size [const ImVec2&] Button size in pixels; zero components auto-size.
 * @param[in] base [ImVec4] Base colour; the hovered and active states scale its RGB.
 * @return [bool] true when the button was clicked this frame.
 */
bool tintedButton( const char* label, const ImVec2& size, ImVec4 base ) {
    ImGui::PushStyleColor( ImGuiCol_Button,        ImVec4( base.x, base.y, base.z, 0.85f ) );
    ImGui::PushStyleColor( ImGuiCol_ButtonHovered, ImVec4( base.x * 1.20f, base.y * 1.20f, base.z * 1.20f, 0.95f ) );
    ImGui::PushStyleColor( ImGuiCol_ButtonActive,  ImVec4( base.x * 0.80f, base.y * 0.80f, base.z * 0.80f, 1.00f ) );
    const bool clicked = ImGui::Button( label, size );
    ImGui::PopStyleColor( 3 );
    return clicked;
}
}

bool accentButton( const char* label, const ImVec2& size ) {
    return tintedButton( label, size, Theme::accent() );
}

bool dangerButton( const char* label, const ImVec2& size ) {
    return tintedButton( label, size, Theme::danger() );
}

bool toggleSwitch( const char* id, bool& v ) {
    return switchControl( id, v );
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

std::optional<PHOENIX::ParamValue> editParameterValue( const PHOENIX::ParameterDescriptor& d,
                                                       PHOENIX::SystemParameters& sys,
                                                       bool& invalid,
                                                       const PHOENIX::ParamValue* staged,
                                                       bool* active,
                                                       bool* deactivated ) {
    if ( active ) *active = false;
    if ( deactivated ) *deactivated = false;
    if ( !d.get ) return std::nullopt;

    bool item_active = false;
    bool item_deactivated = false;

    const std::string id = std::string( "##" ) + ( d.display_name ? d.display_name : "" );
    const auto buffer_it = g_param_edits.find( id );

    switch ( d.type ) {
        case ParamType::Real: {
            const ParamValue cur  = staged ? *staged : d.get( sys );
            const Type::real live = std::get<Type::real>( cur );
            double v = buffer_it != g_param_edits.end() ? (double)std::get<Type::real>( buffer_it->second )
                                                        : (double)live;
            const bool was_invalid = buffer_it != g_param_edits.end();
            if ( was_invalid ) ImGui::PushStyleColor( ImGuiCol_FrameBg, invalidColor() );

            bool edited;
            if ( keepsPlainInput( d ) ) {
                ImGui::SetNextItemWidth( -1.f );
                edited = ImGui::InputDouble( id.c_str(), &v, 0.0, 0.0, "%.6g" );
            } else {
                const bool bounded = d.min && d.max;
                ImGui::SetNextItemWidth( -1.f );
                edited = dragOrEditDouble( id.c_str(), &v, paramDragSpeed( d, v ),
                                           bounded ? (double)*d.min : 0.0,
                                           bounded ? (double)*d.max : 0.0, "%.6g" );
            }
            item_active      = ImGui::IsItemActive();
            item_deactivated = ImGui::IsItemDeactivatedAfterEdit();

            if ( was_invalid ) ImGui::PopStyleColor();
            if ( was_invalid && ImGui::IsItemHovered() )
                ImGui::SetTooltip( "Valid range: %s", rangeString( d ).c_str() );

            if ( edited ) {
                const Type::real nv = (Type::real)v;
                if ( !inRealRange( d, nv ) ) {
                    g_param_edits[id] = ParamValue{ nv };
                    invalid = true;
                } else {
                    g_param_edits.erase( id );
                    if ( active ) *active = item_active;
                    if ( deactivated ) *deactivated = item_deactivated;
                    return ParamValue{ nv };
                }
            }
            break;
        }
        case ParamType::Int: {
            const ParamValue cur = staged ? *staged : d.get( sys );
            const int live = std::get<int>( cur );
            int v = buffer_it != g_param_edits.end() ? std::get<int>( buffer_it->second ) : live;
            const bool was_invalid = buffer_it != g_param_edits.end();
            if ( was_invalid ) ImGui::PushStyleColor( ImGuiCol_FrameBg, invalidColor() );

            bool edited = false;
            if ( d.choices && d.choices[0] != '\0' ) {
                const auto& opts = choicesList( d.choices );
                int sel = -1;
                for ( int i = 0; i < (int)opts.size(); ++i )
                    if ( (int)std::strtol( opts[i], nullptr, 10 ) == v ) { sel = i; break; }
                ImGui::SetNextItemWidth( -1.f );
                edited = ImGui::Combo( id.c_str(), &sel, opts.data(), (int)opts.size() );
                if ( edited && sel >= 0 && sel < (int)opts.size() )
                    v = (int)std::strtol( opts[sel], nullptr, 10 );
            } else {
                ImGui::SetNextItemWidth( -1.f );
                if ( keepsPlainInput( d ) ) {
                    edited = ImGui::InputInt( id.c_str(), &v );
                } else {
                    const bool bounded = d.min && d.max;
                    edited = dragOrEditInt( id.c_str(), &v, 0.f,
                                            bounded ? (int)*d.min : 0,
                                            bounded ? (int)*d.max : 0 );
                }
                item_active      = ImGui::IsItemActive();
                item_deactivated = ImGui::IsItemDeactivatedAfterEdit();
            }

            if ( was_invalid ) ImGui::PopStyleColor();
            if ( was_invalid && ImGui::IsItemHovered() )
                ImGui::SetTooltip( "Valid range: %s", rangeString( d ).c_str() );

            if ( edited ) {
                if ( !inRealRange( d, (Type::real)v ) ) {
                    g_param_edits[id] = ParamValue{ v };
                    invalid = true;
                } else {
                    g_param_edits.erase( id );
                    if ( active ) *active = item_active;
                    if ( deactivated ) *deactivated = item_deactivated;
                    return ParamValue{ v };
                }
            }
            break;
        }
        case ParamType::Bool: {
            bool v = std::get<bool>( staged ? *staged : d.get( sys ) );
            const bool changed = toggleSwitch( id.c_str(), v );
            if ( changed ) return ParamValue{ v };
            break;
        }
        case ParamType::String: {
            const std::string cur = std::get<std::string>( staged ? *staged : d.get( sys ) );

            if ( d.choices && d.choices[0] != '\0' ) {
                const auto& opts = choicesList( d.choices );
                int sel = -1;
                for ( int i = 0; i < (int)opts.size(); ++i )
                    if ( cur == opts[i] ) { sel = i; break; }
                ImGui::SetNextItemWidth( -1.f );
                if ( ImGui::Combo( id.c_str(), &sel, opts.data(), (int)opts.size() ) &&
                     sel >= 0 && sel < (int)opts.size() )
                    return ParamValue{ std::string{ opts[sel] } };
                break;
            }

            char buf[512];
            std::strncpy( buf, cur.c_str(), sizeof( buf ) - 1 );
            buf[sizeof( buf ) - 1] = '\0';
            ImGui::SetNextItemWidth( -1.f );
            item_deactivated = false;
            if ( ImGui::InputText( id.c_str(), buf, sizeof( buf ) ) )
                return ParamValue{ std::string{ buf } };
            break;
        }
    }
    return std::nullopt;
}

bool renderMessageBox( const char* id, const char* message, const char* ok_label ) {
    ImGui::SetNextWindowContentSize( ImVec2( 420, 0 ) );
    if ( !ImGui::BeginPopupModal( id, nullptr, ImGuiWindowFlags_AlwaysAutoResize ) )
        return false;

    ImGui::TextWrapped( "%s", message ? message : "" );
    ImGui::Separator();
    const bool dismissed = accentButton( ok_label ? ok_label : "OK" );
    if ( dismissed ) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    return dismissed;
}

ConfirmResult renderConfirmBox( const char* id, const char* message ) {
    ImGui::SetNextWindowContentSize( ImVec2( 420, 0 ) );
    if ( !ImGui::BeginPopupModal( id, nullptr, ImGuiWindowFlags_AlwaysAutoResize ) )
        return ConfirmResult::Open;

    ImGui::TextWrapped( "%s", message ? message : "" );
    ImGui::Separator();
    if ( accentButton( "OK" ) ) {
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return ConfirmResult::Confirmed;
    }
    ImGui::SameLine();
    if ( ghostButton( "Cancel" ) ) {
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return ConfirmResult::Cancelled;
    }
    ImGui::EndPopup();
    return ConfirmResult::Open;
}

}

#endif
