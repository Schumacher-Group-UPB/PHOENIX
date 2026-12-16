/**
 * @file controls.cpp
 * @brief Themed switches, chips, segmented bars, cards and collapsible sections.
 */

#ifdef SFML_RENDER

#include "gui/widgets/controls.hpp"

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#include "gui/core/gui_fonts.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr float kSegPadX  = 12.0f; ///< horizontal text padding inside a chip/segment
constexpr float kSegRadius = 8.0f; ///< design-px corner radius of a segmented bar; its segments are two pixels tighter.

/**
 * @brief Packed ImU32 colour for a themed colour.
 * @param[in] c [const ImVec4&] Themed colour to convert.
 * @return [ImU32] Packed colour for ImDrawList calls.
 */
ImU32 col( const ImVec4& c ) { return ImGui::GetColorU32( c ); }

/**
 * @brief Draw @p s horizontally centred in the box [x, x+w] at vertical centre y..y+h.
 * @param[in,out] dl [ImDrawList*] Draw list the text is added to.
 * @param[in] x [float] Left edge of the box in screen pixels.
 * @param[in] w [float] Box width in pixels.
 * @param[in] y [float] Top edge of the box in screen pixels.
 * @param[in] h [float] Box height in pixels.
 * @param[in] c [const ImVec4&] Text colour.
 * @param[in] s [const char*] Null-terminated text to draw.
 */
void centeredText( ImDrawList* dl, float x, float w, float y, float h, const ImVec4& c, const char* s ) {
    const ImVec2 ts = ImGui::CalcTextSize( s );
    dl->AddText( ImVec2( x + ( w - ts.x ) * 0.5f, y + ( h - ts.y ) * 0.5f ), col( c ), s );
}

/**
 * @brief Greedy word wrap of @p text to @p max_w pixels, ellipsising the last of @p max_lines lines.
 * @param[in] text [const std::string&] Text to wrap; split on whitespace.
 * @param[in] max_w [float] Maximum line width in pixels; non-positive yields no lines.
 * @param[in] max_lines [int] Maximum number of lines; non-positive yields no lines.
 * @return [std::vector<std::string>] The wrapped lines, at most `max_lines` of them.
 */
std::vector<std::string> wrapText( const std::string& text, float max_w, int max_lines ) {
    std::vector<std::string> lines;
    if ( max_lines <= 0 || max_w <= 0.f ) return lines;

    std::vector<std::string> words;
    {
        std::istringstream iss( text );
        std::string        w;
        while ( iss >> w ) words.push_back( w );
    }

    std::string line;
    std::size_t i = 0;
    for ( ; i < words.size(); ++i ) {
        const std::string cand = line.empty() ? words[i] : line + " " + words[i];
        if ( line.empty() || ImGui::CalcTextSize( cand.c_str() ).x <= max_w ) {
            line = cand;
        } else {
            lines.push_back( line );
            line = words[i];
            if ( (int)lines.size() >= max_lines ) break;
        }
    }
    const bool truncated = ( i + 1 < words.size() ) || ( !line.empty() && (int)lines.size() >= max_lines );
    if ( (int)lines.size() < max_lines && !line.empty() ) {
        lines.push_back( line );
        line.clear();
    }
    if ( truncated && !lines.empty() ) {
        static const char* kEllipsis = "\xE2\x80\xA6";
        std::string&       last       = lines.back();
        while ( !last.empty() &&
                ImGui::CalcTextSize( ( last + kEllipsis ).c_str() ).x > max_w )
            last.pop_back();
        last += kEllipsis;
    }
    return lines;
}

}

bool switchControl( const char* id, bool& v, const char* label, const char* tooltip ) {
    const float h = Layout::px( 26.f );
    const float w = Layout::px( 46.f );
    const float r = h * 0.5f;

    if ( label && label[0] ) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( label );
        ImGui::SameLine();
    }
    const ImVec2 box = ImGui::GetCursorScreenPos();
    const ImVec2 p( box.x, box.y + ( ImGui::GetFrameHeight() - h ) * 0.5f );
    ImGui::SetCursorScreenPos( p );

    const bool clicked = ImGui::InvisibleButton( id, ImVec2( std::max( 1.f, w ), std::max( 1.f, h ) ) );
    const bool hovered = ImGui::IsItemHovered();
    if ( clicked ) v = !v;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float a  = Theme::alpha();

    ImVec4 track = v ? Theme::accent() : Theme::buttonFill();
    if ( hovered ) track = Theme::shade( track, 1.12f );
    track.w *= a;
    dl->AddRectFilled( p, ImVec2( p.x + w, p.y + h ), col( track ), r );

    const float  kr = r - Layout::px( 3.f );
    const ImVec2 kc( v ? p.x + w - r : p.x + r, p.y + r );
    const ImVec4 knob = v ? Theme::overlay( Theme::Overlay::Guide, a ) : Theme::withAlpha( Theme::mix( Theme::text(), Theme::buttonFill(), 0.2f ), a );
    dl->AddCircleFilled( kc, kr, col( knob ) );

    if ( tooltip && hovered ) showTooltipf( "%s", tooltip );
    ImGui::SetCursorScreenPos( ImVec2( box.x, box.y ) );
    ImGui::Dummy( ImVec2( std::max( 1.f, w ), ImGui::GetFrameHeight() ) );
    return clicked;
}

bool labeledSwitch( const char* label, bool& v, const char* id, const char* tooltip ) {
    const std::string wid = id ? std::string( id ) : ( std::string( "##sw_" ) + ( label ? label : "" ) );
    return switchControl( wid.c_str(), v, label, tooltip );
}

void sameLineOrWrap( const char* next_label ) {
    const float w     = ImGui::CalcTextSize( stripImGuiId( next_label ? next_label : "" ).c_str() ).x + kSegPadX * 2.0f;
    const float right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
    if ( ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + w <= right ) ImGui::SameLine();
}

bool sameLineOrWrapWidth( float next_w ) {
    const float right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
    const bool  fits  = ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + next_w <= right;
    if ( fits ) ImGui::SameLine();
    return fits;
}

bool toggleChip( const char* label, bool& v, const ImVec4& active_color ) {
    const std::string disp = stripImGuiId( label ? label : "" );
    const ImVec2      ts   = ImGui::CalcTextSize( disp.c_str() );
    const float       h    = ImGui::GetFrameHeight();
    const ImVec2      size( ts.x + kSegPadX * 2.0f, h );
    const ImVec2      p    = ImGui::GetCursorScreenPos();

    const bool clicked = ImGui::InvisibleButton( label ? label : "##chip", ImVec2( std::max( 1.f, size.x ), std::max( 1.f, size.y ) ) );
    const bool hovered = ImGui::IsItemHovered();
    if ( clicked ) v = !v;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float a  = Theme::alpha();
    const float r  = h * 0.5f;

    ImVec4 bg = v ? active_color : Theme::chipOff();
    if ( hovered ) bg = v ? Theme::shade( active_color, 1.12f ) : Theme::surfaceHi();
    bg.w *= a;
    dl->AddRectFilled( p, ImVec2( p.x + size.x, p.y + size.y ), col( bg ), r );
    dl->AddRect( p, ImVec2( p.x + size.x, p.y + size.y ), col( Theme::withAlpha( Theme::border(), a ) ), r );

    ImVec4 tc = v ? Theme::contrastOn( active_color ) : Theme::text();
    tc.w *= a;
    centeredText( dl, p.x, size.x, p.y, size.y, tc, disp.c_str() );
    return clicked;
}

bool segmentedMulti( const char* id, const SegmentItem* items, int count, unsigned& mask,
                     unsigned allowed_mask, float pad_x ) {
    if ( count <= 0 ) return false;
    ImGui::PushID( id );
    const float pad = pad_x > 0.f ? pad_x : kSegPadX;

    ImDrawList* dl    = ImGui::GetWindowDrawList();
    const float h     = ImGui::GetFrameHeight();
    const ImVec2 start = ImGui::GetCursorScreenPos();

    std::vector<float>       w( count ), xoff( count );
    std::vector<std::string> disp( count );
    float                    total = 0.f;
    for ( int i = 0; i < count; ++i ) {
        disp[i] = stripImGuiId( items[i].label ? items[i].label : "" );
        const bool allow = ( allowed_mask & ( 1u << i ) ) != 0;
        w[i]    = allow ? ImGui::CalcTextSize( disp[i].c_str() ).x + pad * 2.0f : 0.f;
        xoff[i] = total;
        total += w[i];
    }
    if ( total <= 0.f ) { ImGui::PopID(); return false; }

    const float a = Theme::alpha();
    const ImVec2 end( start.x + total, start.y + h );
    dl->AddRectFilled( start, end, col( Theme::withAlpha( Theme::surface(), a ) ), Layout::px( kSegRadius ) );

    bool changed = false;
    for ( int i = 0; i < count; ++i ) {
        if ( w[i] <= 0.f ) continue;
        ImGui::SetCursorScreenPos( ImVec2( start.x + xoff[i], start.y ) );
        ImGui::PushID( i );
        const bool clicked = ImGui::InvisibleButton( "##seg", ImVec2( std::max( 1.f, w[i] ), std::max( 1.f, h ) ) );
        const bool hovered = ImGui::IsItemHovered();
        ImGui::PopID();

        const bool   on = ( mask & ( 1u << i ) ) != 0;
        const ImVec2 a0( start.x + xoff[i] + 1.f, start.y + 1.f );
        const ImVec2 b0( start.x + xoff[i] + w[i] - 1.f, start.y + h - 1.f );
        if ( on )
            dl->AddRectFilled( a0, b0, col( Theme::withAlpha( items[i].color, a ) ), Layout::px( kSegRadius ) - 2.f );
        else if ( hovered )
            dl->AddRectFilled( a0, b0, col( Theme::withAlpha( Theme::surfaceHi(), a ) ), Layout::px( kSegRadius ) - 2.f );

        ImVec4 tc = on ? Theme::contrastOn( items[i].color ) : Theme::textDim();
        tc.w *= a;
        centeredText( dl, start.x + xoff[i], w[i], start.y, h, tc, disp[i].c_str() );

        if ( hovered && items[i].tooltip ) showTooltipf( "%s", items[i].tooltip );

        if ( clicked ) { mask ^= ( 1u << i ); changed = true; }
    }

    ImGui::PopID();
    ImGui::SetCursorScreenPos( ImVec2( start.x, start.y + h ) );
    return changed;
}

bool segmentedSingle( const char* id, const SegmentItem* items, int count, int& idx, float width ) {
    if ( count <= 0 ) return false;
    ImGui::PushID( id );

    ImDrawList* dl    = ImGui::GetWindowDrawList();
    const float h     = ImGui::GetFrameHeight();
    const ImVec2 start = ImGui::GetCursorScreenPos();

    std::vector<float>       w( count ), xoff( count );
    std::vector<std::string> disp( count );
    float                    total = 0.f;
    for ( int i = 0; i < count; ++i ) {
        disp[i] = stripImGuiId( items[i].label ? items[i].label : "" );
        w[i]    = ImGui::CalcTextSize( disp[i].c_str() ).x + kSegPadX * 2.0f;
        total += w[i];
    }
    if ( width > total ) {
        const float extra = ( width - total ) / (float)count;
        for ( int i = 0; i < count; ++i ) w[i] += extra;
        total = width;
    }
    float run = 0.f;
    for ( int i = 0; i < count; ++i ) {
        xoff[i] = run;
        run += w[i];
    }

    const float a = Theme::alpha();
    const ImVec2 end( start.x + total, start.y + h );
    dl->AddRectFilled( start, end, col( Theme::withAlpha( Theme::surface(), a ) ), Layout::px( kSegRadius ) );

    bool changed = false;
    for ( int i = 0; i < count; ++i ) {
        ImGui::SetCursorScreenPos( ImVec2( start.x + xoff[i], start.y ) );
        ImGui::PushID( i );
        const bool clicked = ImGui::InvisibleButton( "##seg", ImVec2( std::max( 1.f, w[i] ), std::max( 1.f, h ) ) );
        const bool hovered = ImGui::IsItemHovered();
        ImGui::PopID();

        const bool   on = ( idx == i );
        const ImVec2 a0( start.x + xoff[i] + 1.f, start.y + 1.f );
        const ImVec2 b0( start.x + xoff[i] + w[i] - 1.f, start.y + h - 1.f );
        if ( on )
            dl->AddRectFilled( a0, b0, col( Theme::withAlpha( items[i].color, a ) ), Layout::px( kSegRadius ) - 2.f );
        else if ( hovered )
            dl->AddRectFilled( a0, b0, col( Theme::withAlpha( Theme::surfaceHi(), a ) ), Layout::px( kSegRadius ) - 2.f );

        ImVec4 tc = on ? Theme::contrastOn( items[i].color ) : Theme::textDim();
        tc.w *= a;
        centeredText( dl, start.x + xoff[i], w[i], start.y, h, tc, disp[i].c_str() );

        if ( hovered && items[i].tooltip ) showTooltipf( "%s", items[i].tooltip );

        if ( clicked && idx != i ) { idx = i; changed = true; }
    }

    ImGui::PopID();
    ImGui::SetCursorScreenPos( ImVec2( start.x, start.y + h ) );
    return changed;
}

bool selectCard( const char* title, const char* description, bool selected, bool current,
                 const ImVec4& color, const char* tooltip, float width, float height ) {
    const std::string t    = stripImGuiId( title ? title : "" );
    const std::string desc = description ? description : "";

    const float kPadX = Layout::px( 12.f );
    const float kPadY = Layout::px( 9.f );
    const float kGap  = Layout::px( 4.f );

    const ImVec2 tsz = ImGui::CalcTextSize( t.c_str() );
    if ( width <= 0.f ) width = std::max( tsz.x + kPadX * 2.f, Layout::px( 190.f ) );

    const std::vector<std::string> desc_lines =
        desc.empty() ? std::vector<std::string>{} : wrapText( desc, width - kPadX * 2.f, 6 );
    const float line_h = ImGui::GetTextLineHeight();
    const float text_h = tsz.y + ( desc_lines.empty() ? 0.f : kGap + (float)desc_lines.size() * line_h );
    if ( height <= 0.f ) height = std::max( kPadY * 2.f + text_h, ImGui::GetFrameHeight() * 1.6f );

    const ImVec2 p    = ImGui::GetCursorScreenPos();
    const ImVec2 size( width, height );

    const bool clicked = ImGui::InvisibleButton( title ? title : "##selcard", ImVec2( std::max( 1.f, size.x ), std::max( 1.f, size.y ) ) );
    const bool hovered = ImGui::IsItemHovered();
    if ( tooltip && hovered ) showTooltipf( "%s", tooltip );

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float a  = Theme::alpha();
    const float r  = ImGui::GetStyle().FrameRounding + 2.f;

    ImVec4 bg;
    if ( selected )      bg = color;
    else if ( current )  bg = Theme::withAlpha( color, 0.22f );
    else                 bg = Theme::withAlpha( color, 0.12f );
    if ( hovered ) bg = Theme::shade( bg, 1.12f );
    bg.w *= a;

    const bool  is_current = current && !selected;
    const float thickness  = is_current ? 2.f : 1.f;

    const ImVec2 e( p.x + size.x, p.y + size.y );
    dl->AddRectFilled( p, e, col( bg ), r );
    dl->AddRect( p, e, col( Theme::withAlpha( color, is_current ? a : a * 0.6f ) ), r, 0, thickness );

    ImVec4 tc = selected ? Theme::contrastOn( color ) : Theme::text();
    tc.w *= a;
    dl->AddText( ImVec2( p.x + kPadX, p.y + kPadY ), col( tc ), t.c_str() );

    if ( !desc_lines.empty() ) {
        ImVec4 dc = selected ? Theme::contrastOn( color ) : Theme::textDim();
        dc.w *= ( selected ? 0.85f : 1.0f ) * a;
        float y = p.y + kPadY + tsz.y + kGap;
        for ( const auto& ln : desc_lines ) {
            dl->AddText( ImVec2( p.x + kPadX, y ), col( dc ), ln.c_str() );
            y += line_h;
        }
    }
    return clicked;
}

bool inlineFloat( const char* label, const char* id, float* v, float width, const char* fmt ) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( width > 0.f ? width : Layout::fieldSm() );
    return dragOrEditFloat( id, v, 0.f, 0.f, 0.f, fmt );
}

bool inlineDouble( const char* label, const char* id, double* v, float width, const char* fmt ) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( width > 0.f ? width : Layout::fieldSm() );
    return dragOrEditDouble( id, v, 0.f, 0.0, 0.0, fmt );
}

bool inlineInt( const char* label, const char* id, int* v, int min, int max, float width, const char* fmt ) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( width > 0.f ? width : Layout::fieldXs() );
    return dragOrEditInt( id, v, 0.f, min, max, fmt );
}

bool ghostButton( const char* label, const ImVec2& size ) {
    return buttonSecondary( label, size );
}

bool sectionCardBegin( const char* id, float pad_x, float pad_y, float height ) {
    ImGui::PushStyleColor( ImGuiCol_ChildBg, Theme::cardBg() );
    ImGui::PushStyleColor( ImGuiCol_Border, Theme::border() );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildRounding, Layout::px( Layout::kRadius ) );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildBorderSize, 1.f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( Layout::px( pad_x ), Layout::px( pad_y ) ) );
    ImGuiChildFlags flags = ImGuiChildFlags_Borders;
    ImVec2           size( 0.f, 0.f );
    if ( height > 0.f ) size.y = height;
    else                flags |= ImGuiChildFlags_AutoResizeY;
    return ImGui::BeginChild( id, size, flags );
}

void sectionCardEnd() {
    ImGui::EndChild();
    ImGui::PopStyleVar( 3 );
    ImGui::PopStyleColor( 2 );
}

SectionHeaderResult collapsibleSection( const char* id, const char* label, bool open,
                                        const char* action_label, const char* action_tooltip,
                                        bool action_enabled ) {
    SectionHeaderResult res;
    res.open = open;

    ImGui::PushID( id );

    const ImGuiStyle& st    = ImGui::GetStyle();
    const ImVec2      p     = ImGui::GetCursorScreenPos();
    const float       avail = ImGui::GetContentRegionAvail().x;
    const float       h     = Layout::px( 46.f );

    const std::string action = action_label ? action_label : "";
    const float       action_w =
        action.empty() ? 0.f : ImGui::CalcTextSize( action.c_str() ).x + 2.f * st.FramePadding.x;
    const float action_gap = action.empty() ? 0.f : st.ItemSpacing.x;
    const float hdr_w      = std::max( 1.f, avail - action_w - action_gap );

    ImGui::InvisibleButton( "##sectionhdr", ImVec2( std::max( 1.f, hdr_w ), std::max( 1.f, h ) ) );
    const bool hovered = ImGui::IsItemHovered();
    if ( ImGui::IsItemClicked() ) res.open = !open;

    ImDrawList* dl       = ImGui::GetWindowDrawList();
    const ImU32 chev_col = ImGui::GetColorU32( hovered ? Theme::text() : Theme::withAlpha( Theme::textDim(), 0.8f ) );
    const float cy       = p.y + h * 0.5f;
    const float cx       = p.x + Layout::px( 5.f );
    const float a        = Layout::px( 4.f );
    const float b        = Layout::px( 2.4f );
    if ( res.open ) {
        dl->AddLine( ImVec2( cx - a, cy - b ), ImVec2( cx, cy + b ), chev_col, 1.6f );
        dl->AddLine( ImVec2( cx, cy + b ), ImVec2( cx + a, cy - b ), chev_col, 1.6f );
    } else {
        dl->AddLine( ImVec2( cx - b, cy - a ), ImVec2( cx + b, cy ), chev_col, 1.6f );
        dl->AddLine( ImVec2( cx + b, cy ), ImVec2( cx - b, cy + a ), chev_col, 1.6f );
    }

    const char*  lab = label ? label : "";
    const float  lx  = p.x + Layout::px( 24.f );
    {
        ScopedUiFont f( UiFont::Bold );
        const ImVec2 ls = ImGui::CalcTextSize( lab );
        dl->AddText( ImVec2( lx, cy - ls.y * 0.5f ), ImGui::GetColorU32( Theme::text() ), lab );
    }

    if ( !action.empty() ) {
        ImGui::SetCursorScreenPos( ImVec2( p.x + avail - action_w, p.y ) );
        {
            ScopedDisabled lock( !action_enabled );
            res.action_clicked = accentButton( action.c_str(), ImVec2( action_w, h ) );
        }
        if ( action_tooltip && ImGui::IsItemHovered() ) showTooltipf( "%s", action_tooltip );
    }

    ImGui::SetCursorScreenPos( ImVec2( p.x, p.y + h ) );
    ImGui::PopID();
    return res;
}

}

#endif
