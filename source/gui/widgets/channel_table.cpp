/**
 * @file channel_table.cpp
 * @brief Compact table of the `--process` channels shared by Setup and Control.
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
 * @brief Moves the cursor so a frame-height widget sits in the middle of the cell.
 */
void centreInCell() {
    const float avail = ImGui::GetContentRegionAvail().x;
    ImGui::SetCursorPosX( ImGui::GetCursorPosX() + std::max( 0.f, ( avail - ImGui::GetFrameHeight() ) * 0.5f ) );
}

/**
 * @brief Draws a dimmed dash for a cell that does not apply to the row, centred when `centred` is set.
 * @param[in] centred [bool] Centre the dash in the cell (flag columns) instead of left-aligning it.
 */
void notApplicableCell( bool centred ) {
    ImGui::AlignTextToFramePadding();
    if ( centred ) {
        const float avail = ImGui::GetContentRegionAvail().x;
        ImGui::SetCursorPosX( ImGui::GetCursorPosX() + std::max( 0.f, ( avail - ImGui::CalcTextSize( "-" ).x ) * 0.5f ) );
    }
    ImGui::TextDisabled( "-" );
}

/**
 * @brief Draws the `every` and `unit` cells of a row; a channel without an interval shows `off` and a dimmed dash.
 * @param[in] s [const ChannelRowSpec&] Row model.
 * @param[in,out] edit [ChannelRowEdit&] Receives the edited interval.
 */
void intervalCells( const ChannelRowSpec& s, ChannelRowEdit& edit ) {
    const bool is_global = s.at == nullptr;

    ImGui::TableSetColumnIndex( 1 );
    if ( !s.cadence.enabled ) {
        if ( ImGui::Button( "off##on", ImVec2( ImGui::GetContentRegionAvail().x, 0.f ) ) ) {
            PHOENIX::Cadence start = s.start;
            start.enabled          = true;
            edit.cadence           = start;
        }
        attachTooltip( "No interval: this channel fires only at its `at` times.\n"
                       "Click to add an interval, starting from the global cadence." );
        ImGui::TableSetColumnIndex( 2 );
        notApplicableCell( false );
        return;
    }

    const bool inherited = !is_global && !s.overridden;
    if ( inherited ) ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );

    PHOENIX::Cadence c       = s.cadence;
    bool             changed = cadenceValueField( "##ch", c, s.overridden && !is_global, s.dt_ps,
                                                  ImGui::GetContentRegionAvail().x );
    if ( !is_global && ImGui::BeginPopupContextItem( "##inherit" ) ) {
        if ( ImGui::MenuItem( "Inherit the Output cadence", nullptr, false, s.overridden ) ) edit.inherit = true;
        ImGui::EndPopup();
    }

    ImGui::TableSetColumnIndex( 2 );
    changed |= cadenceUnitCombo( "##ch", c, true );
    if ( inherited ) ImGui::PopStyleColor();
    if ( !is_global )
        attachTooltip( s.overridden ? "Own interval of this channel. Right-click the value to inherit the Output cadence again."
                                    : "Inherits the Output cadence. Edit the value or unit to give this channel its own." );

    if ( changed ) edit.cadence = c;
}

/**
 * @brief Draws the `at` cell of a row.
 * @param[in] s [const ChannelRowSpec&] Row model.
 * @param[in,out] edit [ChannelRowEdit&] Receives the parsed list once the edit ends.
 */
void atCell( const ChannelRowSpec& s, ChannelRowEdit& edit ) {
    ImGui::TableSetColumnIndex( 3 );
    if ( !s.at ) {
        notApplicableCell( false );
        return;
    }

    static std::map<std::string, AtFieldState> states;
    AtFieldState&                              st = states[s.id];
    if ( !st.editing ) st.text = PHOENIX::formatAtTimes( *s.at );

    std::vector<PHOENIX::AtTime> parsed;
    const bool                   valid = PHOENIX::cli::parseAtText( st.text, parsed );
    if ( !valid ) ImGui::PushStyleColor( ImGuiCol_FrameBg, Theme::withAlpha( Theme::danger(), 0.35f ) );
    ImGui::SetNextItemWidth( -1.f );
    (void)ImGui::InputTextWithHint( "##at", "none", &st.text );
    if ( !valid ) ImGui::PopStyleColor();
    attachTooltip( "Explicit times in addition to the interval: fs, ps or ns, or a share of the run (50%),\n"
                   "for example `5ps 12.3ps 50%`. Empty = none. Turns red while the text does not parse." );

    st.editing = ImGui::IsItemActive();
    if ( ImGui::IsItemDeactivatedAfterEdit() ) {
        if ( valid ) edit.at = parsed;
        st.editing = false;
    }
}

/**
 * @brief Draws the `exactly` cell of a row; a row with neither a ps interval nor `at` times shows a dimmed dash instead of an unusable checkbox.
 * @param[in] s [const ChannelRowSpec&] Row model.
 * @param[in,out] edit [ChannelRowEdit&] Receives the interval and `at` list with the new flag.
 */
void exactlyCell( const ChannelRowSpec& s, ChannelRowEdit& edit ) {
    ImGui::TableSetColumnIndex( 4 );
    const bool has_at       = s.at && !s.at->empty();
    const bool has_interval = s.cadence.enabled && s.cadence.unit == PHOENIX::CadenceUnit::Picoseconds;
    bool       exact = has_at ? std::all_of( s.at->begin(), s.at->end(), []( const PHOENIX::AtTime& a ) { return a.exact; } )
                              : ( has_interval && s.cadence.exact );

    if ( !has_interval && !has_at ) {
        notApplicableCell( true );
        attachTooltip( "`exactly` applies to a ps interval and to `at` times; this channel has neither." );
        return;
    }
    centreInCell();
    if ( ImGui::Checkbox( "##exactly", &exact ) ) {
        if ( has_interval ) {
            PHOENIX::Cadence next = s.cadence;
            next.exact            = exact;
            edit.cadence          = next;
        }
        if ( has_at ) {
            std::vector<PHOENIX::AtTime> times = *s.at;
            for ( PHOENIX::AtTime& a : times ) a.exact = exact;
            edit.at = std::move( times );
        }
    }
    attachTooltip( "`exactly`: land on each tick and `at` time with one shorter step.\n"
                   "Off: it fires at the first step at or past its time and the timestep is not changed.\n"
                   "Applies to a ps interval and to every `at` time of this channel." );
}

/**
 * @brief Draws the `never` cell of a row.
 * @param[in] s [const ChannelRowSpec&] Row model.
 * @param[in,out] edit [ChannelRowEdit&] Receives the switch.
 */
void neverCell( const ChannelRowSpec& s, ChannelRowEdit& edit ) {
    ImGui::TableSetColumnIndex( 5 );
    if ( !s.at ) {
        notApplicableCell( true );
        return;
    }
    bool never = s.overridden && !s.cadence.enabled && s.at->empty();
    centreInCell();
    if ( ImGui::Checkbox( "##never", &never ) ) {
        if ( never ) edit.never = true;
        else         edit.inherit = true;
    }
    attachTooltip( "`never`: switch this channel off (no interval, no `at` times).\n"
                   "Untick to inherit the global cadence again." );
}

}

bool beginChannelTable( const char* id ) {
    const ImGuiTableFlags flags = ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_BordersInnerH |
                                  ImGuiTableFlags_NoPadOuterX;
    ImGui::PushStyleVar( ImGuiStyleVar_CellPadding, ImVec2( Layout::px( 3.f ), ImGui::GetStyle().CellPadding.y ) );
    if ( !ImGui::BeginTable( id, 6, flags ) ) {
        ImGui::PopStyleVar();
        return false;
    }

    const float flag_w = ImGui::GetFrameHeight() + 2.f * ImGui::GetStyle().CellPadding.x;
    ImGui::TableSetupColumn( "channel", ImGuiTableColumnFlags_WidthFixed, Layout::px( 56.f ) );
    ImGui::TableSetupColumn( "every", ImGuiTableColumnFlags_WidthFixed, Layout::px( 52.f ) );
    ImGui::TableSetupColumn( "unit", ImGuiTableColumnFlags_WidthFixed,
                             ImGui::CalcTextSize( "walltime" ).x + ImGui::GetStyle().FramePadding.x );
    ImGui::TableSetupColumn( "at", ImGuiTableColumnFlags_WidthStretch, 1.f );
    ImGui::TableSetupColumn( "exact", ImGuiTableColumnFlags_WidthFixed,
                             std::max( flag_w, ImGui::CalcTextSize( "exact" ).x + 2.f * ImGui::GetStyle().CellPadding.x ) );
    ImGui::TableSetupColumn( "never", ImGuiTableColumnFlags_WidthFixed,
                             std::max( flag_w, ImGui::CalcTextSize( "never" ).x + 2.f * ImGui::GetStyle().CellPadding.x ) );
    ImGui::TableHeadersRow();
    return true;
}

ChannelRowEdit channelTableRow( const ChannelRowSpec& spec ) {
    ChannelRowEdit edit;
    ImGui::PushID( spec.id );
    ImGui::TableNextRow();

    ImGui::TableSetColumnIndex( 0 );
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( spec.label );
    if ( spec.tooltip ) attachTooltip( "%s", spec.tooltip );

    intervalCells( spec, edit );
    atCell( spec, edit );
    exactlyCell( spec, edit );
    neverCell( spec, edit );

    ImGui::PopID();
    return edit;
}

void endChannelTable() {
    ImGui::EndTable();
    ImGui::PopStyleVar();
    ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
    ImGui::TextWrapped( "Dimmed values inherit the Output interval; an outline marks a channel's own. "
                        "`off` means no interval, only the `at` times." );
    ImGui::PopStyleColor();
}

}

#endif
