/**
 * @file kit.cpp
 * @brief The widget kit: section cards, property rows, fields, choices, buttons, lists, callouts, tooltips.
 */

#ifdef SFML_RENDER

#include "gui/widgets/kit.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <vector>

#include "imgui_internal.h"
#include "misc/cpp/imgui_stdlib.h"

#include "gui/core/gui_fonts.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/drag_step.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Packs a style colour for the draw list.
 * @param[in] c [const ImVec4&] Colour; its alpha is multiplied by the style alpha so disabled scopes dim it.
 * @return [ImU32] Packed colour.
 */
ImU32 col( ImVec4 c ) {
    c.w *= Theme::alpha();
    return ImGui::GetColorU32( c );
}

bool g_compact = false; ///< Whether property rows use the compact sidebar metrics (see CompactRows).

/**
 * @brief Row metrics at the current scale, honouring CompactRows.
 */
struct Metrics {
    float row, label, unit, deco; ///< Row height, label column, unit column and decorator slot widths in pixels.
};

/**
 * @brief The active row metrics.
 * @return [Metrics] Compact or full metrics.
 */
Metrics metrics() {
    if ( g_compact ) return { Layout::px( 44.f ), Layout::px( 100.f ), Layout::px( 38.f ), Layout::px( 14.f ) };
    return { Layout::rowH(), Layout::labelW(), Layout::unitW(), Layout::decoW() };
}

/**
 * @brief Open/closed state of the section being drawn, kept on a stack so cards and flat sub-sections can nest.
 */
struct SectionFrame {
    bool card; ///< true for a bordered card, false for a flat sub-section.
};
std::vector<SectionFrame> g_sections; ///< Sections begun and not yet ended, innermost last.

/**
 * @brief Draws a chevron that points right when closed and down when open.
 * @param[in,out] dl [ImDrawList*] Target draw list.
 * @param[in] c [ImVec2] Chevron centre.
 * @param[in] open [bool] Open state.
 * @param[in] color [ImU32] Line colour.
 */
void drawChevron( ImDrawList* dl, ImVec2 c, bool open, ImU32 color ) {
    const float a = Layout::px( 4.f ), b = Layout::px( 2.4f );
    if ( open ) {
        dl->AddLine( ImVec2( c.x - a, c.y - b ), ImVec2( c.x, c.y + b ), color, 1.7f );
        dl->AddLine( ImVec2( c.x, c.y + b ), ImVec2( c.x + a, c.y - b ), color, 1.7f );
    } else {
        dl->AddLine( ImVec2( c.x - b, c.y - a ), ImVec2( c.x + b, c.y ), color, 1.7f );
        dl->AddLine( ImVec2( c.x + b, c.y ), ImVec2( c.x - b, c.y + a ), color, 1.7f );
    }
}

/**
 * @brief Increment arrows of one number field, laid over the edges of its frame.
 */
struct StepArrows {
    ImRect dec;             ///< Left (decrement) hit zone.
    ImRect inc;             ///< Right (increment) hit zone.
    bool   live    = false; ///< Whether the zones were submitted this frame.
    int    hovered = 0;     ///< -1 or +1 for the arrow under the mouse or held, 0 for none.
    int    clicked = 0;     ///< -1 or +1 for the arrow clicked this frame, 0 for none.
};

/**
 * @brief Submits the increment-arrow hit zones of the number field about to be drawn with @p id.
 *
 * Must run before the field: the zones are items submitted first over the frame's left and right
 * edges, so they win the hover there and a press on an arrow neither starts a drag nor enters text
 * mode. They take no layout space; the item width set for the field is re-applied because ItemAdd()
 * consumes it. Nothing is submitted while the field itself is active (dragging or typing), so a
 * click at the edge of a text field still places the caret.
 * @param[in] id [const char*] ImGui id of the field.
 * @return [StepArrows] Zones, hover and click state.
 */
StepArrows stepArrowsBegin( const char* id ) {
    StepArrows    a;
    const ImGuiID fid = ImGui::GetID( id );
    if ( ImGui::GetActiveID() == fid ) return a;
    const float  w  = ImGui::CalcItemWidth();
    const ImVec2 p  = ImGui::GetCursorScreenPos();
    const float  h  = ImGui::GetFrameHeight();
    const float  aw = std::min( Layout::px( 16.f ), w / 3.f );
    a.dec  = ImRect( p, ImVec2( p.x + aw, p.y + h ) );
    a.inc  = ImRect( ImVec2( p.x + w - aw, p.y ), ImVec2( p.x + w, p.y + h ) );
    a.live = true;
    ImGui::PushID( id );
    for ( const int dir : { -1, 1 } ) {
        const ImRect& bb  = dir < 0 ? a.dec : a.inc;
        const ImGuiID aid = ImGui::GetID( dir < 0 ? "##dec" : "##inc" );
        if ( !ImGui::ItemAdd( bb, aid, nullptr, ImGuiItemFlags_NoNav ) ) continue;
        bool hov = false, held = false;
        if ( ImGui::ButtonBehavior( bb, aid, &hov, &held ) ) a.clicked = dir;
        if ( hov || held ) a.hovered = dir;
    }
    ImGui::PopID();
    ImGui::SetNextItemWidth( w );
    return a;
}

/**
 * @brief Draws the increment arrows over the field just submitted, while it or an arrow is hovered.
 * Chevrons in the dimmed text colour, the hovered one in the text colour; nothing while the field is active.
 * @param[in] a [const StepArrows&] State returned by stepArrowsBegin() for this field.
 */
void stepArrowsDraw( const StepArrows& a ) {
    if ( !a.live || ImGui::IsItemActive() || ( !a.hovered && !ImGui::IsItemHovered() ) ) return;
    ImDrawList*  dl = ImGui::GetWindowDrawList();
    const float  t  = Layout::px( 3.f ), r = Layout::px( 4.f );
    for ( const int dir : { -1, 1 } ) {
        const ImRect& bb = dir < 0 ? a.dec : a.inc;
        const ImVec2  c  = bb.GetCenter();
        const ImU32   cl = col( a.hovered == dir ? Theme::text() : Theme::withAlpha( Theme::textDim(), 0.7f ) );
        const float   tip = c.x + dir * t * 0.5f, back = c.x - dir * t * 0.5f;
        dl->AddLine( ImVec2( back, c.y - r ), ImVec2( tip, c.y ), cl, 1.7f );
        dl->AddLine( ImVec2( tip, c.y ), ImVec2( back, c.y + r ), cl, 1.7f );
    }
}

/**
 * @brief Upper-cases ASCII letters of @p s; other bytes (UTF-8 sequences) are kept.
 * @param[in] s [const char*] Source text.
 * @return [std::string] Upper-cased copy.
 */
std::string upper( const char* s ) {
    std::string out = s ? s : "";
    for ( char& ch : out )
        if ( (unsigned char)ch < 128 ) ch = (char)std::toupper( (unsigned char)ch );
    return out;
}

/**
 * @brief Draws a rounded pill with centred text at an explicit position.
 * @param[in,out] dl [ImDrawList*] Target draw list.
 * @param[in] pos [ImVec2] Top-left corner.
 * @param[in] text [const char*] Pill text (drawn in the tiny face).
 * @return [float] Width of the pill.
 */
float drawPill( ImDrawList* dl, ImVec2 pos, const char* text ) {
    ScopedUiFont f( UiFont::Tiny );
    const ImVec2 ts = ImGui::CalcTextSize( text );
    const float  px = Layout::px( 8.f ), py = Layout::px( 2.f );
    const ImVec2 max( pos.x + ts.x + 2.f * px, pos.y + ts.y + 2.f * py );
    dl->AddRectFilled( pos, max, col( Theme::surface() ), ( max.y - pos.y ) * 0.5f );
    dl->AddText( ImVec2( pos.x + px, pos.y + py ), col( Theme::textDim() ), text );
    return max.x - pos.x;
}

/**
 * @brief Text the ImGui way for strings that already include their trailing id: returns the visible part.
 * @param[in] label [const char*] Label that may carry a `##id` suffix.
 * @return [std::string] Text before `##`.
 */
std::string visible( const char* label ) {
    return stripImGuiId( label ? label : "" );
}

}

CompactRows::CompactRows() { g_compact = true; }
CompactRows::~CompactRows() { g_compact = false; }

bool propertyRow( const char* label, const RowOpts& o, const RowBody& control ) {
    const ImGuiStyle& st    = ImGui::GetStyle();
    const ImVec2      p     = ImGui::GetCursorScreenPos();
    const float       avail = std::max( 1.f, ImGui::GetContentRegionAvail().x );
    const Metrics     m     = metrics();
    const float       h     = m.row;
    const float       gap   = Layout::px( 8.f );
    const float       lw    = m.label, uw = m.unit, dw = m.deco;
    const bool        off   = o.state == RowState::Locked || o.state == RowState::Disabled;
    const float       vw    = std::max( Layout::px( 40.f ), avail - lw - dw - gap * 2.f - ( o.span ? 0.f : uw + gap ) );
    ImDrawList*       dl    = ImGui::GetWindowDrawList();
    const ImVec2      fp( p.x + lw + gap, p.y + ( h - Layout::fieldH() ) * 0.5f );

    const std::string lab = visible( label );
    const float       ty  = p.y + ( h - ImGui::GetFontSize() ) * 0.5f;
    const ImVec4      clip( p.x, p.y, p.x + lw, p.y + h );
    const ImU32       lab_col = col( off ? Theme::textDim() : Theme::text() );
    const std::size_t sub_at  = lab.find( '_' );
    if ( sub_at == std::string::npos || sub_at == 0 || sub_at + 1 >= lab.size() ) {
        dl->AddText( nullptr, 0.f, ImVec2( p.x, ty ), lab_col, lab.c_str(), nullptr, 0.f, &clip );
    } else {
        const std::string base = lab.substr( 0, sub_at ), sub = lab.substr( sub_at + 1 );
        dl->AddText( nullptr, 0.f, ImVec2( p.x, ty ), lab_col, base.c_str(), nullptr, 0.f, &clip );
        ScopedUiFont f( UiFont::Small );
        dl->AddText( nullptr, 0.f, ImVec2( p.x + ImGui::CalcTextSize( base.c_str() ).x * 1.15f - Layout::px( 1.f ), ty + Layout::px( 4.f ) ), lab_col,
                     sub.c_str(), nullptr, 0.f, &clip );
    }

    bool changed = false;
    ImGui::PushID( label );
    ImGui::SetCursorScreenPos( fp );
    {
        ScopedDisabled lock( off );
        ImGui::SetNextItemWidth( vw );
        if ( control ) changed = control( vw );
    }
    ImGui::PopID();

    if ( o.unit && o.unit[0] && !o.span ) {
        ScopedUiFont f( UiFont::Regular );
        dl->AddText( ImVec2( p.x + lw + gap + vw + gap, ty ), col( Theme::textDim() ), o.unit );
    }
    const float dx = p.x + avail - dw * 0.5f, dy = p.y + h * 0.5f;
    if ( o.state == RowState::Staged ) {
        dl->AddCircleFilled( ImVec2( dx, dy ), Layout::px( 4.5f ), col( Theme::warning() ) );
        dl->AddRect( fp, ImVec2( fp.x + vw, fp.y + Layout::fieldH() ), col( Theme::withAlpha( Theme::warning(), 0.55f ) ),
                     Layout::px( Layout::kRadiusSm ), 0, 1.f );
    } else if ( off ) {
        ScopedUiFont f( UiFont::Tiny );
        const char*  g  = o.state == RowState::Locked ? Icon::kLock : Icon::kDisabled;
        const ImVec2 gs = ImGui::CalcTextSize( g );
        dl->AddText( ImVec2( dx - gs.x * 0.5f, dy - gs.y * 0.5f ), col( Theme::withAlpha( Theme::textDim(), 0.8f ) ), g );
    }

    const ImVec2 rmax( p.x + avail, p.y + h );
    dl->AddLine( ImVec2( p.x, rmax.y ), rmax, col( Theme::border() ) );

    ImGui::SetCursorScreenPos( p );
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, ImVec2( st.ItemSpacing.x, 0.f ) );
    ImGui::Dummy( ImVec2( avail, h ) );
    ImGui::PopStyleVar();

    const bool wants_tip = o.desc || o.why || o.state != RowState::Normal;
    if ( wants_tip && ImGui::IsMouseHoveringRect( p, rmax ) && ImGui::IsWindowHovered( ImGuiHoveredFlags_ChildWindows ) &&
         !ImGui::IsAnyItemActive() ) {
        const char* why = o.why;
        if ( !why && o.state == RowState::Locked ) why = "Applies at next launch. Stop the run to change it.";
        if ( !why && o.state == RowState::Staged ) why = "Staged edit. Applies when you press Apply.";
        tooltipRich( lab.c_str(), o.desc, why );
    }
    return changed;
}

bool sectionBegin( const char* id, const char* icon, const char* title, const SectionOpts& o ) {
    ImGuiStorage* store = ImGui::GetStateStorage();
    const ImGuiID key   = ImGui::GetID( id );
    bool          open  = store->GetInt( key, o.default_open ? 1 : 0 ) != 0;

    ImGui::PushStyleColor( ImGuiCol_ChildBg, Theme::cardBg() );
    ImGui::PushStyleColor( ImGuiCol_Border, Theme::border() );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildRounding, Layout::px( Layout::kRadius ) );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildBorderSize, 1.f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( Layout::px( 16.f ), 0.f ) );
    ImGui::BeginChild( id, ImVec2( 0.f, 0.f ), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NoScrollbar );
    g_sections.push_back( { true } );

    const ImVec2 p     = ImGui::GetCursorScreenPos();
    const float  avail = ImGui::GetContentRegionAvail().x;
    const float  h     = Layout::px( 46.f );
    ImGui::InvisibleButton( "##hdr", ImVec2( std::max( 1.f, avail ), h ) );
    const bool hovered = ImGui::IsItemHovered();
    if ( ImGui::IsItemClicked() ) {
        open = !open;
        store->SetInt( key, open ? 1 : 0 );
    }
    if ( o.tooltip && hovered ) tooltipRich( title, nullptr, o.tooltip );

    ImDrawList*  dl = ImGui::GetWindowDrawList();
    const float  cy = p.y + h * 0.5f;
    float        x  = p.x;
    drawChevron( dl, ImVec2( x + Layout::px( 5.f ), cy ), open, col( hovered ? Theme::text() : Theme::withAlpha( Theme::textDim(), 0.8f ) ) );
    x += Layout::px( 24.f );
    if ( icon && icon[0] ) {
        const ImVec2 is = ImGui::CalcTextSize( icon );
        dl->AddText( ImVec2( x, cy - is.y * 0.5f ), col( o.greyed ? Theme::withAlpha( Theme::textDim(), 0.7f ) : Theme::accent() ), icon );
        x += Layout::px( 28.f );
    }
    float tw = 0.f;
    {
        ScopedUiFont f( UiFont::Bold );
        const ImVec2 ts = ImGui::CalcTextSize( title );
        tw              = ts.x;
        dl->AddText( ImVec2( x, cy - ts.y * 0.5f ), col( o.greyed ? Theme::textDim() : Theme::text() ), title );
    }
    if ( o.badge && o.badge[0] ) drawPill( dl, ImVec2( x + tw + Layout::px( 10.f ), cy - Layout::px( 10.f ) ), o.badge );

    return open;
}

void sectionEnd() {
    if ( !g_sections.empty() ) g_sections.pop_back();
    ImGui::Dummy( ImVec2( 0.f, Layout::px( 6.f ) ) );
    ImGui::EndChild();
    ImGui::PopStyleVar( 3 );
    ImGui::PopStyleColor( 2 );
    ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
}

bool subSectionBegin( const char* id, const char* icon, const char* title, bool default_open ) {
    ImGuiStorage* store = ImGui::GetStateStorage();
    ImGui::PushID( id );
    const ImGuiID key  = ImGui::GetID( "##open" );
    bool          open = store->GetInt( key, default_open ? 1 : 0 ) != 0;

    const ImVec2 p     = ImGui::GetCursorScreenPos();
    const float  avail = ImGui::GetContentRegionAvail().x;
    const float  h     = Layout::px( 38.f );
    ImGui::InvisibleButton( "##hdr", ImVec2( std::max( 1.f, avail ), h ) );
    const bool hovered = ImGui::IsItemHovered();
    if ( ImGui::IsItemClicked() ) {
        open = !open;
        store->SetInt( key, open ? 1 : 0 );
    }
    ImDrawList*  dl  = ImGui::GetWindowDrawList();
    const float  cy  = p.y + h * 0.5f;
    const ImU32  tc  = col( hovered ? Theme::text() : Theme::textDim() );
    dl->AddLine( p, ImVec2( p.x + avail, p.y ), col( Theme::border() ) );
    drawChevron( dl, ImVec2( p.x + Layout::px( 5.f ), cy ), open, col( Theme::withAlpha( Theme::textDim(), 0.7f ) ) );
    float x = p.x + Layout::px( 22.f );
    {
        ScopedUiFont f( UiFont::Small );
        if ( icon && icon[0] ) {
            const ImVec2 is = ImGui::CalcTextSize( icon );
            dl->AddText( ImVec2( x, cy - is.y * 0.5f ), col( Theme::withAlpha( Theme::textDim(), 0.7f ) ), icon );
            x += Layout::px( 24.f );
        }
        const std::string up = upper( title );
        const ImVec2      ts = ImGui::CalcTextSize( up.c_str() );
        dl->AddText( ImVec2( x, cy - ts.y * 0.5f ), tc, up.c_str() );
    }
    g_sections.push_back( { false } );
    if ( !open ) {
        g_sections.pop_back();
        ImGui::PopID();
    }
    return open;
}

void subSectionEnd() {
    if ( !g_sections.empty() ) g_sections.pop_back();
    ImGui::PopID();
}

bool numberField( const char* id, double& v, float width, const NumberOpts& o ) {
    if ( width > 0.f ) ImGui::SetNextItemWidth( width );
    const StepArrows arrows  = stepArrowsBegin( id );
    bool             changed = false;
    if ( !o.parse ) {
        changed = dragOrEditDouble( id, &v, o.speed, o.min, o.max, o.fmt );
    } else {
        static std::unordered_map<ImGuiID, std::string> texts;
        const ImGuiID key = ImGui::GetID( id );
        std::string&  txt = texts[key];
        if ( ImGui::GetActiveID() != key ) {
            char buf[64];
            std::snprintf( buf, sizeof( buf ), o.fmt, v );
            txt = buf;
        }
        ImGui::InputText( id, &txt, ImGuiInputTextFlags_AutoSelectAll );
        if ( ImGui::IsItemDeactivatedAfterEdit() ) {
            double parsed = v;
            if ( o.parse( txt, parsed ) && parsed != v ) {
                v       = parsed;
                changed = true;
            }
        }
    }
    stepArrowsDraw( arrows );
    if ( arrows.clicked ) {
        const bool   bounded = o.min < o.max;
        const double next    = nudgeValue( v, arrows.clicked, o.speed, false,
                                           bounded ? o.min : -std::numeric_limits<double>::max(),
                                           bounded ? o.max : std::numeric_limits<double>::max() );
        changed |= next != v;
        v = next;
    }
    return changed;
}

bool intField( const char* id, int& v, float width, int min, int max ) {
    if ( width > 0.f ) ImGui::SetNextItemWidth( width );
    const StepArrows arrows  = stepArrowsBegin( id );
    bool             changed = dragOrEditInt( id, &v, 0.f, min, max, "%d" );
    stepArrowsDraw( arrows );
    if ( arrows.clicked ) {
        const bool bounded = min < max;
        const int  next    = (int)nudgeValue( v, arrows.clicked, 0.0, true,
                                              bounded ? min : std::numeric_limits<int>::min(),
                                              bounded ? max : std::numeric_limits<int>::max() );
        changed |= next != v;
        v = next;
    }
    return changed;
}

bool pairField( const char* id, double& x, double& y, bool& linked, float width, const NumberOpts& o ) {
    ImGui::PushID( id );
    const float lw = Layout::px( 26.f );
    const float fw = std::max( 1.f, ( width - lw ) * 0.5f );
    bool        changed = false;
    const double x0 = x, y0 = y;
    numberField( "##x", x, fw, o );
    ImGui::SameLine( 0.f, 0.f );
    const ImVec2 p = ImGui::GetCursorScreenPos();
    if ( ImGui::InvisibleButton( "##link", ImVec2( std::max( 1.f, lw ), Layout::fieldH() ) ) ) linked = !linked;
    const bool hovered = ImGui::IsItemHovered();
    {
        ScopedUiFont f( UiFont::Small );
        const char*  g  = linked ? Icon::kLink : Icon::kUnlink;
        const ImVec2 gs = ImGui::CalcTextSize( g );
        ImGui::GetWindowDrawList()->AddText( ImVec2( p.x + ( lw - gs.x ) * 0.5f, p.y + ( Layout::fieldH() - gs.y ) * 0.5f ),
                                             col( linked ? Theme::accentBright() : ( hovered ? Theme::textDim() : Theme::withAlpha( Theme::textDim(), 0.6f ) ) ), g );
    }
    if ( hovered ) tooltipRich( "Link X and Y" );
    ImGui::SameLine( 0.f, 0.f );
    numberField( "##y", y, fw, o );
    if ( linked ) {
        if ( x != x0 ) y = x;
        else if ( y != y0 ) x = y;
    }
    changed = x != x0 || y != y0;
    ImGui::PopID();
    return changed;
}

bool comboBegin( const char* id, const char* preview, float width, bool fit_preview ) {
    if ( width > 0.f ) ImGui::SetNextItemWidth( width );
    else if ( fit_preview )
        ImGui::SetNextItemWidth( ImGui::CalcTextSize( preview ).x + 2.f * ImGui::GetStyle().FramePadding.x + Layout::px( 22.f ) );
    const bool open = ImGui::BeginCombo( id, preview, ImGuiComboFlags_NoArrowButton );
    const ImVec2 mn = ImGui::GetItemRectMin(), mx = ImGui::GetItemRectMax();
    drawChevron( ImGui::GetWindowDrawList(), ImVec2( mx.x - Layout::px( 16.f ), ( mn.y + mx.y ) * 0.5f ), true,
                 col( Theme::textDim() ) );
    return open;
}

bool choice( const char* id, const char* const* options, int count, int& index, float width ) {
    if ( count <= 0 ) return false;
    index = std::clamp( index, 0, count - 1 );
    if ( count <= 3 ) {
        SegmentItem items[3];
        for ( int i = 0; i < count; ++i ) items[i] = { options[i], Theme::accent(), nullptr };
        return segmentedSingle( id, items, count, index, width );
    }
    bool changed = false;
    if ( comboBegin( id, options[index], width ) ) {
        for ( int i = 0; i < count; ++i ) {
            const bool sel = i == index;
            if ( ImGui::Selectable( options[i], sel ) && !sel ) {
                index   = i;
                changed = true;
            }
            if ( sel ) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    return changed;
}

bool buttonPrimary( const char* label, const ImVec2& size ) {
    ImGui::PushStyleColor( ImGuiCol_Button, Theme::accent() );
    ImGui::PushStyleColor( ImGuiCol_ButtonHovered, Theme::accentBright() );
    ImGui::PushStyleColor( ImGuiCol_ButtonActive, Theme::accentDeep() );
    ImGui::PushStyleColor( ImGuiCol_Text, Theme::contrastOn( Theme::accent() ) );
    const bool clicked = ImGui::Button( label, size );
    ImGui::PopStyleColor( 4 );
    return clicked;
}

bool buttonSecondary( const char* label, const ImVec2& size ) {
    return ImGui::Button( label, size );
}

bool buttonDanger( const char* label, const ImVec2& size ) {
    const ImVec4 d = Theme::danger();
    ImGui::PushStyleColor( ImGuiCol_Button, Theme::withAlpha( d, 0.18f ) );
    ImGui::PushStyleColor( ImGuiCol_ButtonHovered, Theme::withAlpha( d, 0.30f ) );
    ImGui::PushStyleColor( ImGuiCol_ButtonActive, Theme::withAlpha( d, 0.42f ) );
    ImGui::PushStyleColor( ImGuiCol_Text, Theme::mix( d, Theme::isLight() ? Theme::shade( d, 0.8f ) : ImVec4( 1, 1, 1, 1 ), 0.35f ) );
    const bool clicked = ImGui::Button( label, size );
    ImGui::PopStyleColor( 4 );
    return clicked;
}

bool buttonGhost( const char* label, const ImVec2& size ) {
    ImGui::PushStyleColor( ImGuiCol_Button, ImVec4( 0, 0, 0, 0 ) );
    ImGui::PushStyleColor( ImGuiCol_ButtonHovered, Theme::surface() );
    ImGui::PushStyleColor( ImGuiCol_ButtonActive, Theme::surfaceActive() );
    ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
    const bool clicked = ImGui::Button( label, size );
    ImGui::PopStyleColor( 4 );
    return clicked;
}

void drawIconCentered( ImDrawList* dl, const ImVec2& min, const ImVec2& max, const char* icon, ImU32 color ) {
    if ( !icon || !icon[0] ) return;
    unsigned int cp = 0;
    ImTextCharFromUtf8( &cp, icon, nullptr );
    ImFont*            font  = ImGui::GetFont();
    const float        fs    = ImGui::GetFontSize();
    const ImFontGlyph* glyph = font->FindGlyph( (ImWchar)cp );
    if ( !glyph ) return;
    const float  scale = fs / font->FontSize;
    const ImVec2 ink( ( glyph->X1 - glyph->X0 ) * scale, ( glyph->Y1 - glyph->Y0 ) * scale );
    const ImVec2 pos( std::floor( ( min.x + max.x - ink.x ) * 0.5f - glyph->X0 * scale + 0.5f ),
                      std::floor( ( min.y + max.y - ink.y ) * 0.5f - glyph->Y0 * scale + 0.5f ) );
    dl->AddText( font, fs, pos, color, icon, icon + ImTextCountUtf8BytesFromChar( icon, nullptr ) );
}

bool buttonIcon( const char* id, const char* icon, const char* tooltip, bool active, bool ghost ) {
    const std::string label = std::string( "##" ) + id;
    const ImVec2      sz( Layout::fieldH(), Layout::fieldH() );
    bool              clicked;
    ImVec4            text_col = ImGui::GetStyleColorVec4( ImGuiCol_Text );
    if ( active ) {
        ImGui::PushStyleColor( ImGuiCol_Button, Theme::accentSoft() );
        ImGui::PushStyleColor( ImGuiCol_ButtonHovered, Theme::withAlpha( Theme::accent(), 0.28f ) );
        clicked  = ImGui::Button( label.c_str(), sz );
        text_col = Theme::accentBright();
        ImGui::PopStyleColor( 2 );
    } else if ( ghost ) {
        clicked  = buttonGhost( label.c_str(), sz );
        text_col = Theme::textDim();
    } else {
        clicked = ImGui::Button( label.c_str(), sz );
    }
    drawIconCentered( ImGui::GetWindowDrawList(), ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), icon,
                      ImGui::GetColorU32( text_col ) );
    if ( tooltip && ImGui::IsItemHovered() ) tooltipRich( tooltip );
    return clicked;
}

void tagPill( const char* text ) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float  w = drawPill( dl, p, text );
    ImGui::Dummy( ImVec2( w, Layout::px( 22.f ) ) );
}

void callout( CalloutKind kind, const char* text ) {
    const ImVec4 tint = kind == CalloutKind::Warning ? Theme::warning() : kind == CalloutKind::Success ? Theme::success() : Theme::info();
    const char*  icon = kind == CalloutKind::Warning ? Icon::kWarning : kind == CalloutKind::Success ? Icon::kSuccess : Icon::kInfo;
    ScopedUiFont f( UiFont::Small );
    const float  avail = ImGui::GetContentRegionAvail().x;
    const float  padx = Layout::px( 12.f ), pady = Layout::px( 8.f ), iconw = Layout::px( 24.f );
    const float  wrap = std::max( 1.f, avail - 2.f * padx - iconw );
    const ImVec2 ts   = ImGui::CalcTextSize( text, nullptr, false, wrap );
    const ImVec2 p    = ImGui::GetCursorScreenPos();
    const ImVec2 max( p.x + avail, p.y + ts.y + 2.f * pady );
    ImDrawList*  dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled( p, max, col( Theme::withAlpha( tint, Theme::isLight() ? 0.12f : 0.12f ) ), Layout::px( Layout::kRadiusSm ) );
    dl->AddText( ImVec2( p.x + padx, p.y + pady ), col( tint ), icon );
    dl->AddText( nullptr, 0.f, ImVec2( p.x + padx + iconw, p.y + pady ), col( tint ), text, nullptr, wrap );
    ImGui::Dummy( ImVec2( avail, max.y - p.y ) );
}

void tooltipRich( const char* title, const char* desc, const char* why ) {
    const bool plain = !desc && !why;
    beginTooltipFrame();
    ImGui::PushTextWrapPos( Layout::px( 340.f ) );
    {
        ScopedUiFont f( plain ? UiFont::Small : UiFont::Bold );
        ImGui::TextUnformatted( title );
    }
    {
        ScopedUiFont f( UiFont::Small );
        if ( desc ) {
            ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
            ImGui::TextWrapped( "%s", desc );
            ImGui::PopStyleColor();
        }
        if ( why ) {
            ImGui::Separator();
            ImGui::PushStyleColor( ImGuiCol_Text, Theme::warning() );
            ImGui::TextWrapped( "%s  %s", Icon::kInfo, why );
            ImGui::PopStyleColor();
        }
    }
    ImGui::PopTextWrapPos();
    endTooltipFrame();
}

void listBegin( const char* id ) {
    ImGui::PushStyleColor( ImGuiCol_ChildBg, Theme::windowBg() );
    ImGui::PushStyleColor( ImGuiCol_Border, Theme::border() );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildRounding, Layout::px( Layout::kRadiusSm ) );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildBorderSize, 1.f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( 0.f, 0.f ) );
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, ImVec2( 0.f, 0.f ) );
    ImGui::BeginChild( id, ImVec2( 0.f, 0.f ), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NoScrollbar );
}

bool listRow( const char* id, const ListRow& r ) {
    const ImVec2 p     = ImGui::GetCursorScreenPos();
    const float  avail = ImGui::GetContentRegionAvail().x;
    const float  h     = Layout::px( 50.f );
    ImGui::PushID( id );
    if ( r.toggle ) ImGui::SetNextItemAllowOverlap();
    const bool clicked = ImGui::InvisibleButton( "##row", ImVec2( std::max( 1.f, avail ), h ) );
    const bool hovered = ImGui::IsItemHovered();
    ImGui::PopID();
    if ( hovered && r.why && r.why[0] ) tooltipRich( r.title, r.subtitle, r.why );

    ImDrawList* dl  = ImGui::GetWindowDrawList();
    const ImVec2 max( p.x + avail, p.y + h );
    if ( r.selected ) {
        dl->AddRectFilled( p, max, col( Theme::accentSoft() ) );
        dl->AddRectFilled( p, ImVec2( p.x + Layout::px( 3.f ), max.y ), col( Theme::accent() ) );
    } else if ( hovered ) {
        dl->AddRectFilled( p, max, col( Theme::surface() ) );
    }
    dl->AddLine( ImVec2( p.x, max.y ), max, col( Theme::border() ) );

    float x = p.x + Layout::px( 12.f );
    if ( r.icon ) {
        const float  t  = Layout::px( 30.f );
        const ImVec2 t0( x, p.y + ( h - t ) * 0.5f );
        dl->AddRectFilled( t0, ImVec2( t0.x + t, t0.y + t ), col( Theme::surface() ), Layout::px( Layout::kRadiusSm ) );
        const ImVec2 is = ImGui::CalcTextSize( r.icon );
        dl->AddText( ImVec2( t0.x + ( t - is.x ) * 0.5f, t0.y + ( t - is.y ) * 0.5f ), col( Theme::accentBright() ), r.icon );
        x += t + Layout::px( 12.f );
    }
    const bool two = r.subtitle && r.subtitle[0];
    float      ty  = p.y + ( two ? Layout::px( 3.f ) : ( h - ImGui::GetFontSize() ) * 0.5f );
    {
        ScopedUiFont f( UiFont::Bold );
        const ImVec2 ts = ImGui::CalcTextSize( r.title );
        if ( two ) ty = p.y + ( h - ts.y - Layout::px( 17.f ) ) * 0.5f;
        dl->AddText( ImVec2( x, ty ), col( Theme::text() ), r.title );
        ty += ts.y - Layout::px( 3.f );
    }
    if ( two ) {
        ScopedUiFont f( UiFont::Small );
        dl->AddText( ImVec2( x, ty ), col( Theme::textDim() ), r.subtitle );
    }
    float right = max.x - Layout::px( 12.f );
    if ( r.toggle ) {
        right -= Layout::px( 46.f );
        ImGui::PushID( id );
        ImGui::SetCursorScreenPos( ImVec2( right, p.y + ( h - ImGui::GetFrameHeight() ) * 0.5f ) );
        (void)switchControl( "##row_toggle", *r.toggle );
        ImGui::PopID();
        ImGui::SetCursorScreenPos( ImVec2( p.x, p.y + h ) );
        ImGui::Dummy( ImVec2( 0.f, 0.f ) );
        right -= Layout::px( 8.f );
    }
    if ( r.badge && r.badge[0] ) {
        ScopedUiFont f( UiFont::Tiny );
        const float  bw = ImGui::CalcTextSize( r.badge ).x + Layout::px( 16.f );
        drawPill( dl, ImVec2( right - bw, p.y + ( h - Layout::px( 22.f ) ) * 0.5f ), r.badge );
    }
    return clicked;
}

void listEnd() {
    ImGui::EndChild();
    ImGui::PopStyleVar( 4 );
    ImGui::PopStyleColor( 2 );
    ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
}

ListActions listButtons( bool can_remove ) {
    ListActions  out;
    const float  w = Layout::fieldH() * 3.f + ImGui::GetStyle().ItemSpacing.x * 2.f;
    ImGui::SetCursorPosX( ImGui::GetCursorPosX() + std::max( 0.f, ImGui::GetContentRegionAvail().x - w ) );
    out.add = buttonIcon( "##list_add", Icon::kAdd, "Add" );
    ImGui::SameLine();
    {
        ScopedDisabled lock( !can_remove );
        out.remove = buttonIcon( "##list_remove", Icon::kRemove, "Remove" );
        ImGui::SameLine();
        out.duplicate = buttonIcon( "##list_dup", Icon::kDuplicate, "Duplicate" );
    }
    return out;
}

}

#endif
