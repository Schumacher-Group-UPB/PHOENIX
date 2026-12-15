/**
 * @file properties_rows.cpp
 * @brief Kit property rows for registry parameters: label, editor by type, unit, state and the edit routing.
 */

#ifdef SFML_RENDER

#include "gui/windows/detail/property_rows.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include <optional>
#include <map>
#include <sstream>
#include <variant>
#include <vector>

#include "imgui_internal.h"
#include "misc/cpp/imgui_stdlib.h"

#include "backend/backend.hpp"
#include "gui/core/parameter_editor.hpp"
#include "gui/core/property_spec.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Unit a parameter is expressed in: the active base unit, or the declared one.
 * @param[in] d [const ParameterDescriptor&] Descriptor with an optional dimension index and unit string.
 * @param[in] sys [const SystemParameters&] System parameters supplying the active unit system.
 * @return [std::string] Base unit name for a dimensioned parameter when units are ready, otherwise the declared unit; empty when neither exists.
 */
std::string unitFor( const ParameterDescriptor& d, const SystemParameters& sys ) {
    if ( d.unit_dim >= 0 && sys.unitsReady() ) return sys.units().baseName( (Units::Dim)d.unit_dim );
    if ( d.unit && *d.unit ) return d.unit;
    return {};
}

/**
 * @brief The row label without a trailing "[unit]" that the unit column already shows.
 * @param[in] d [const ParameterDescriptor&] Descriptor whose display name is shortened.
 * @param[in] unit [const std::string&] Unit shown in the unit column; empty keeps the name unchanged.
 * @return [std::string] The display name, minus a trailing bracketed unit when @p unit is non-empty.
 */
std::string labelFor( const ParameterDescriptor& d, const std::string& unit ) {
    std::string name = d.display_name ? d.display_name : "";
    const auto  open = name.rfind( " [" );
    if ( !unit.empty() && open != std::string::npos && name.back() == ']' ) name.erase( open );
    return name;
}

/**
 * @brief Splits a space-separated choices string.
 * @param[in] choices [const char*] "v1 v2 ..." as declared on a descriptor, or null.
 * @return [std::vector<std::string>] The options.
 */
std::vector<std::string> splitChoices( const char* choices ) {
    std::vector<std::string> out;
    if ( !choices ) return out;
    std::istringstream is( choices );
    for ( std::string t; is >> t; ) out.push_back( t );
    return out;
}

/**
 * @brief Options of a string parameter: its declared choices, or the engines of the active backend, or the noise kinds.
 * @param[in] d [const ParameterDescriptor&] Descriptor.
 * @param[in] sys [const SystemParameters&] Parameters supplying the backend.
 * @return [std::vector<std::string>] Options; empty for a free-text parameter.
 */
std::vector<std::string> optionsFor( const ParameterDescriptor& d, const SystemParameters& sys ) {
    const std::string key = d.cli_key ? d.cli_key : "";
    if ( key == "--rngEngine" ) {
        std::vector<std::string> out;
        for ( const char* e : BackendRegistry::rngEnginesFor( sys.backend ) ) out.push_back( e );
        return out;
    }
    if ( key == "--noiseType" ) return { "gauss", "random", "perlin" };
    return splitChoices( d.choices );
}

/**
 * @brief Draws a choice over string options.
 * @param[in] options [const std::vector<std::string>&] Option texts.
 * @param[in,out] value [std::string&] Current value; replaced by the picked option.
 * @param[in] width [float] Control width.
 * @return [bool] true when the pick changed.
 */
bool stringChoice( const std::vector<std::string>& options, std::string& value, float width ) {
    std::vector<const char*> items;
    for ( const std::string& o : options ) items.push_back( o.c_str() );
    int index = 0;
    for ( int i = 0; i < (int)options.size(); ++i )
        if ( options[(std::size_t)i] == value ) index = i;
    if ( !choice( "##v", items.data(), (int)items.size(), index, width ) ) return false;
    value = options[(std::size_t)index];
    return true;
}

/**
 * @brief Why a row is disabled, or null when its feature is on.
 * @param[in] d [const ParameterDescriptor&] Descriptor.
 * @param[in] sys [const SystemParameters&] Parameters supplying the feature switches.
 * @return [const char*] Tooltip line, or nullptr when the row applies.
 */
const char* disabledReason( const ParameterDescriptor& d, const SystemParameters& sys ) {
    const std::string key = d.cli_key ? d.cli_key : "";
    if ( key == "--seed" && !sys.evaluateStochastic() && !sys.randomly_initialize_system )
        return "Needs random noise (Initial state) or a stochastic amplitude above zero.";
    if ( key == "--noiseType" && !sys.evaluateStochastic() ) return "Needs a stochastic amplitude above zero.";
    if ( key == "--noiseCorrLength" && ( !sys.evaluateStochastic() || sys.noise_type != "perlin" ) )
        return "Needs a stochastic amplitude above zero and noise type perlin.";
    if ( key == "--imagTime" && !sys.use_imaginary_time ) return "Turn on imaginary time first.";
    return nullptr;
}

/**
 * @brief Editable text of free-text parameters, kept across frames so typing is not overwritten by the live value.
 * @return [std::map<std::string, std::string>&] Text by CLI key.
 */
std::map<std::string, std::string>& textState() {
    static std::map<std::string, std::string> texts;
    return texts;
}

/**
 * @brief The typed-unit popup of a real parameter: a text field accepting a value with its own unit (`1 um`), parsed by the system's unit scheme.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the unit system.
 * @param[in] d [const ParameterDescriptor&] Descriptor of the parameter.
 * @param[in] unit [const std::string&] Base unit of the row, as declared.
 * @param[out] next [std::optional<ParamValue>&] Receives the parsed value on Enter.
 */
void unitEditor( GuiContext& ctx, const ParameterDescriptor& d, const std::string& unit, std::optional<ParamValue>& next ) {
    static std::map<std::string, std::string> results;
    auto&             sys = ctx.system();
    const std::string key = d.cli_key ? d.cli_key : "";
    static char       buf[128];
    ImGui::SetNextItemWidth( -1.f );
    if ( ImGui::IsWindowAppearing() ) {
        buf[0] = '\0';
        ImGui::SetKeyboardFocusHere();
    }
    const std::string hint = "type e.g. 1 " + typesetUnit( unit );
    if ( ImGui::InputTextWithHint( "##unitval", hint.c_str(), buf, sizeof( buf ), ImGuiInputTextFlags_EnterReturnsTrue ) ) {
        try {
            const Type::real v = sys.parseQuantityIn( buf, unit, key );
            results[key]       = "= " + formatNumber( (double)v, "%.6g" ) + " " + typesetUnit( unit );
            next               = ParamValue{ v };
        } catch ( const std::exception& ex ) {
            results[key] = std::string( "invalid: " ) + ex.what();
        }
    }
    const auto it = results.find( key );
    ImGui::TextDisabled( "%s", it != results.end() ? it->second.c_str() : ( "in " + typesetUnit( unit ) ).c_str() );
}

}

bool containsLower( const char* haystack, const std::string& needle ) {
    if ( needle.empty() ) return true;
    if ( !haystack ) return false;
    std::string h( haystack );
    std::transform( h.begin(), h.end(), h.begin(), []( unsigned char c ) { return (char)std::tolower( c ); } );
    return h.find( needle ) != std::string::npos;
}

void valueRow( const char* label, const std::string& value, const char* unit, const char* desc ) {
    RowOpts o;
    o.unit = unit;
    o.desc = desc;
    propertyRow( label, o, [&]( float ) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( value.c_str() );
        return false;
    } );
}

void placeholderRow( const char* label, const std::string& unit, const char* why ) {
    const std::string typeset = typesetUnit( unit );
    RowOpts o;
    o.unit  = typeset.c_str();
    o.state = RowState::Disabled;
    o.why   = why;
    propertyRow( label, o, [&]( float ) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "\xE2\x80\x94" );
        return false;
    } );
}

bool paramRow( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto&       sys     = ctx.system();
    auto&       editor  = ctx.windows.parameters;
    const bool  running = ctx.mode == AppMode::Running;
    const char* key     = d.cli_key ? d.cli_key : "";

    if ( ( std::strcmp( key, "--rkvdt" ) == 0 || std::strcmp( key, "--tol" ) == 0 ) && !sys.use_adaptive_timestep ) return false;

    const std::string raw_unit = d.type == ParamType::Real ? unitFor( d, sys ) : std::string();
    const std::string unit     = typesetUnit( raw_unit );
    const std::string label    = d.system_scoped ? systemParamLabel( d.display_name ? d.display_name : key ) : labelFor( d, raw_unit );
    const std::string desc     = std::string( d.tooltip ? d.tooltip : "" ) + ( d.tooltip ? "\n" : "" ) + "CLI: " + key;

    const ParamValue* held  = editor.staged( d );
    const char*       off   = disabledReason( d, sys );
    const bool        lock  = running && ( !d.runtime_updatable || d.requires_restart );

    RowOpts o;
    o.unit = unit.empty() ? nullptr : unit.c_str();
    o.desc = desc.c_str();
    o.state = lock ? RowState::Locked : off ? RowState::Disabled : held ? RowState::Staged : RowState::Normal;
    o.why   = off;

    const ParamValue cur = held ? *held : ( d.get ? d.get( sys ) : ParamValue{ 0 } );
    bool             changed   = false;
    bool             cancelled = false;
    std::optional<ParamValue> next;

    const auto control = [&]( float w ) {
        if ( d.type == ParamType::Bool ) {
            bool b = std::holds_alternative<bool>( cur ) ? std::get<bool>( cur ) : false;
            if ( switchControl( "##v", b ) ) next = ParamValue{ b };
        } else if ( d.type == ParamType::Real ) {
            double v = std::holds_alternative<Type::real>( cur ) ? (double)std::get<Type::real>( cur ) : 0.0;
            NumberOpts n;
            if ( d.min || d.max ) {
                n.min = d.min ? (double)*d.min : -std::numeric_limits<double>::max();
                n.max = d.max ? (double)*d.max : std::numeric_limits<double>::max();
            }
            n.speed = (float)d.step;
            const bool edited = numberField( "##v", v, w, n );
            cancelled         = dragCancelled();
            if ( edited || cancelled ) next = ParamValue{ (Type::real)v };
        } else if ( d.type == ParamType::Int ) {
            const std::vector<std::string> opts = splitChoices( d.choices );
            int v = std::holds_alternative<int>( cur ) ? std::get<int>( cur ) : 0;
            if ( !opts.empty() ) {
                std::string text = v >= 0 && v < (int)opts.size() ? opts[(std::size_t)v] : opts.front();
                if ( stringChoice( opts, text, w ) )
                    next = ParamValue{ (int)( std::find( opts.begin(), opts.end(), text ) - opts.begin() ) };
            } else {
                const int  lo     = d.min ? (int)*d.min : std::numeric_limits<int>::min();
                const int  hi     = d.max ? (int)*d.max : std::numeric_limits<int>::max();
                const bool edited = intField( "##v", v, w, lo, hi );
                cancelled         = dragCancelled();
                if ( edited || cancelled ) next = ParamValue{ v };
            }
        } else {
            std::string v = std::holds_alternative<std::string>( cur ) ? std::get<std::string>( cur ) : std::string();
            const std::vector<std::string> opts = optionsFor( d, sys );
            if ( !opts.empty() ) {
                if ( stringChoice( opts, v, w ) ) next = ParamValue{ v };
            } else {
                std::string& text = textState()[key];
                if ( ImGui::GetActiveID() != ImGui::GetID( "##v" ) ) text = v;
                ImGui::SetNextItemWidth( w );
                ImGui::InputText( "##v", &text );
                if ( ImGui::IsItemDeactivatedAfterEdit() ) next = ParamValue{ text };
            }
        }
        return next.has_value();
    };

    propertyRow( label.c_str(), o, control );

    const ImVec2 row_min = ImGui::GetItemRectMin(), row_max = ImGui::GetItemRectMax();
    const bool   hot     = ImGui::IsWindowHovered( ImGuiHoveredFlags_ChildWindows ) && !ImGui::IsAnyItemActive();
    const ImVec2 unit_a( row_max.x - Layout::decoW() - Layout::unitW() - Layout::px( 8.f ), row_min.y );
    const ImVec2 unit_b( row_max.x - Layout::decoW(), row_max.y );
    const std::string popup = "##unitpop_" + std::string( key );
    if ( !unit.empty() && d.type == ParamType::Real && d.set && d.get && sys.unitsReady() && o.state != RowState::Locked &&
         hot && ImGui::IsMouseHoveringRect( unit_a, unit_b ) ) {
        tooltipRich( "Typed unit", ( "Click to enter a value with its own unit, e.g. 1 " + unit ).c_str() );
        if ( ImGui::IsMouseClicked( 0 ) ) ImGui::OpenPopup( popup.c_str() );
    }
    ImGui::SetNextWindowPos( ImVec2( unit_a.x, row_max.y ) );
    ImGui::SetNextWindowSize( ImVec2( Layout::px( 260.f ), 0.f ) );
    if ( ImGui::BeginPopup( popup.c_str() ) ) {
        unitEditor( ctx, d, raw_unit, next );
        ImGui::EndPopup();
    }

    const bool revertable = o.state != RowState::Locked && o.state != RowState::Disabled && editor.canRevert( sys, d );
    const ImVec2 deco_a( row_max.x - Layout::decoW(), row_min.y );
    if ( revertable && hot && ImGui::IsMouseHoveringRect( deco_a, row_max ) && ImGui::IsMouseClicked( 0 ) ) editor.revert( ctx, d );
    if ( revertable && hot && ImGui::IsMouseHoveringRect( row_min, row_max ) && ImGui::IsMouseClicked( 1 ) ) ImGui::OpenPopup( ( "##rowctx_" + std::string( key ) ).c_str() );
    if ( ImGui::BeginPopup( ( "##rowctx_" + std::string( key ) ).c_str() ) ) {
        if ( ImGui::MenuItem( ( std::string( Icon::kDiscard ) + "  Revert" ).c_str() ) ) editor.revert( ctx, d );
        ImGui::EndPopup();
    }

    if ( next ) {
        if ( cancelled ) editor.cancel( ctx, d, *next );
        else             editor.propose( ctx, d, *next, ImGui::IsMouseDown( 0 ) );
        changed = true;
    }
    if ( !ImGui::IsAnyItemActive() ) ctx.timeline_recorder.endGesture( key );
    return changed;
}

}

#endif
