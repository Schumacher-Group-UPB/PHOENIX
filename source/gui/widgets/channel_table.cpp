/**
 * @file channel_table.cpp
 * @brief The `--process` channel property rows shared by Setup and Control.
 */

#ifdef SFML_RENDER

#include "gui/widgets/channel_table.hpp"

#include <algorithm>
#include <map>
#include <string>

#include "misc/cpp/imgui_stdlib.h"
#include "system/cli_clause_helpers.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/kit.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Edit state of one `at` field: the text being typed and whether the field has focus.
 */
struct AtFieldState {
    std::string text;           ///< Text of the field; follows the model while the field is not focused.
    bool        editing = false; ///< The field had focus last frame.
};

/**
 * @brief Draws the interval value and unit of a row; a channel without an interval shows an `off` button that adds one.
 * @param[in] s [const ChannelRowSpec&] Row model.
 * @param[in] width [float] Width of the value column.
 * @param[in,out] edit [ChannelRowEdit&] Receives the edited interval.
 * @return [bool] true when the interval changed.
 */
bool intervalControl( const ChannelRowSpec& s, float width, ChannelRowEdit& edit ) {
    const bool is_global = s.at == nullptr;
    if ( !s.cadence.enabled ) {
        if ( ImGui::Button( "off##on", ImVec2( width, 0.f ) ) ) {
            PHOENIX::Cadence start = s.start;
            start.enabled          = true;
            edit.cadence           = start;
        }
        attachTooltip( "No interval: this channel fires only at its `at` times.\n"
                       "Click to add an interval, starting from the global cadence." );
        return false;
    }

    const bool inherited = !is_global && !s.overridden;
    if ( inherited ) ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
    const float unit_w = ImGui::CalcTextSize( "walltime" ).x + 2.f * ImGui::GetStyle().FramePadding.x;
    PHOENIX::Cadence c = s.cadence;
    bool changed = cadenceValueField( "##ch", c, s.overridden && !is_global, s.dt_ps, std::max( 1.f, width - unit_w - ImGui::GetStyle().ItemSpacing.x ) );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( unit_w );
    changed |= cadenceUnitCombo( "##ch", c, true );
    if ( inherited ) ImGui::PopStyleColor();
    if ( changed ) edit.cadence = c;
    return changed;
}

/**
 * @brief Draws the `at` row.
 * @param[in] s [const ChannelRowSpec&] Row model.
 * @param[in,out] edit [ChannelRowEdit&] Receives the parsed list once the edit ends.
 */
void atRow( const ChannelRowSpec& s, ChannelRowEdit& edit ) {
    static std::map<std::string, AtFieldState> states;
    AtFieldState&                              st = states[s.id];
    if ( !st.editing ) st.text = PHOENIX::formatAtTimes( *s.at );

    RowOpts o;
    o.span = true;
    o.desc = "Explicit times in addition to the interval: fs, ps or ns, or a share of the run (50%), for example `5ps 12.3ps 50%`. Empty = none. Turns red while the text does not parse.";
    (void)propertyRow( "at", o, [&]( float w ) {
        std::vector<PHOENIX::AtTime> parsed;
        const bool                   valid = PHOENIX::cli::parseAtText( st.text, parsed );
        if ( !valid ) ImGui::PushStyleColor( ImGuiCol_FrameBg, Theme::withAlpha( Theme::danger(), 0.35f ) );
        ImGui::SetNextItemWidth( w );
        (void)ImGui::InputTextWithHint( "##at", "none", &st.text );
        if ( !valid ) ImGui::PopStyleColor();
        st.editing = ImGui::IsItemActive();
        if ( ImGui::IsItemDeactivatedAfterEdit() ) {
            if ( valid ) edit.at = parsed;
            st.editing = false;
        }
        return false;
    } );
}

}

ChannelRowEdit channelPropertyRow( const ChannelRowSpec& spec ) {
    ChannelRowEdit edit;
    const bool     is_global    = spec.at == nullptr;
    const bool     has_at       = spec.at && !spec.at->empty();
    const bool     has_interval = spec.cadence.enabled && spec.cadence.unit == PHOENIX::CadenceUnit::Picoseconds;
    const bool     never        = spec.overridden && !spec.cadence.enabled && spec.at && spec.at->empty();
    const bool     exact_ok     = has_interval || has_at;
    bool           exact        = has_at ? std::all_of( spec.at->begin(), spec.at->end(), []( const PHOENIX::AtTime& a ) { return a.exact; } )
                                         : ( has_interval && spec.cadence.exact );

    static std::map<std::string, bool> expanded;
    bool&                              open = expanded[spec.id];

    ImGui::PushID( spec.id );
    RowOpts o;
    o.span  = true;
    o.desc  = spec.tooltip;
    o.state = RowState::Normal;
    const ImVec2 row_min = ImGui::GetCursorScreenPos();
    (void)propertyRow( spec.label, o, [&]( float w ) { return intervalControl( spec, w, edit ); } );
    const ImVec2 row_max( row_min.x + ImGui::GetContentRegionAvail().x, ImGui::GetCursorScreenPos().y );
    if ( ImGui::IsMouseHoveringRect( row_min, row_max ) && ImGui::IsMouseClicked( ImGuiMouseButton_Right ) ) ImGui::OpenPopup( "##rowmenu" );
    if ( ImGui::BeginPopup( "##rowmenu" ) ) {
        if ( !is_global ) {
            if ( ImGui::MenuItem( "Inherit the Output cadence", nullptr, false, spec.overridden ) ) edit.inherit = true;
            if ( ImGui::MenuItem( "Never", nullptr, never ) ) {
                if ( never ) edit.inherit = true;
                else         edit.never = true;
            }
            if ( ImGui::MenuItem( "At times...", nullptr, open || has_at ) ) open = !open;
        }
        if ( ImGui::MenuItem( "Exactly", nullptr, exact, exact_ok ) ) {
            if ( has_interval ) {
                PHOENIX::Cadence next = spec.cadence;
                next.exact            = !exact;
                edit.cadence          = next;
            }
            if ( has_at ) {
                std::vector<PHOENIX::AtTime> times = *spec.at;
                for ( PHOENIX::AtTime& a : times ) a.exact = !exact;
                edit.at = std::move( times );
            }
        }
        ImGui::EndPopup();
    }

    if ( !is_global && ( open || has_at || never ) ) {
        atRow( spec, edit );
        RowOpts eo;
        eo.state = exact_ok ? RowState::Normal : RowState::Disabled;
        eo.why   = "`exactly` applies to a ps interval and to `at` times; this channel has neither.";
        eo.desc  = "Land on each tick and `at` time with one shorter step. Off: it fires at the first step at or past its time and the timestep is not changed.";
        if ( propertyRow( "exactly", eo, [&]( float ) { return switchControl( "##exactly", exact ); } ) ) {
            if ( has_interval ) {
                PHOENIX::Cadence next = spec.cadence;
                next.exact            = exact;
                edit.cadence          = next;
            }
            if ( has_at ) {
                std::vector<PHOENIX::AtTime> times = *spec.at;
                for ( PHOENIX::AtTime& a : times ) a.exact = exact;
                edit.at = std::move( times );
            }
        }
        RowOpts no;
        no.desc = "Switch this channel off (no interval, no `at` times). Untick to inherit the global cadence again.";
        bool never_on = never;
        if ( propertyRow( "never", no, [&]( float ) { return switchControl( "##never", never_on ); } ) ) {
            if ( never_on ) edit.never = true;
            else            edit.inherit = true;
        }
    }
    ImGui::PopID();
    return edit;
}

}

#endif
