#ifdef SFML_RENDER

#include "gui/widgets/controls.hpp"

#include <algorithm>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "gui/core/theme_palette.hpp"
#include "gui/core/icons.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp" // dragOrEdit* primitives

namespace PHOENIX::Gui {

namespace {

constexpr float kSegPadX  = 12.0f; ///< horizontal text padding inside a chip/segment
constexpr float kCardPadX = 12.0f; ///< card inner horizontal padding
constexpr float kCardPadY = 8.0f;  ///< card inner vertical padding

ImU32 col( const ImVec4& c ) { return ImGui::GetColorU32( c ); }

/** @brief Draw @p s horizontally centred in the box [x, x+w] at vertical centre y..y+h. */
void centeredText( ImDrawList* dl, float x, float w, float y, float h, const ImVec4& c, const char* s ) {
    const ImVec2 ts = ImGui::CalcTextSize( s );
    dl->AddText( ImVec2( x + ( w - ts.x ) * 0.5f, y + ( h - ts.y ) * 0.5f ), col( c ), s );
}

/**
 * @brief Greedy word-wrap of @p text to @p max_w pixels, at most @p max_lines lines.
 * The last line is ellipsised when the text does not fit. Used by selectCard().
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
        static const char* kEllipsis = "\xE2\x80\xA6"; // …
        std::string&       last       = lines.back();
        while ( !last.empty() &&
                ImGui::CalcTextSize( ( last + kEllipsis ).c_str() ).x > max_w )
            last.pop_back();
        last += kEllipsis;
    }
    return lines;
}

} // namespace

bool switchControl( const char* id, bool& v, const char* label, const char* tooltip ) {
    const float  h = ImGui::GetFrameHeight();
    const float  w = h * 1.7f;
    const float  r = h * 0.5f;
    const ImVec2 p = ImGui::GetCursorScreenPos();

    const bool clicked = ImGui::InvisibleButton( id, ImVec2( w, h ) );
    const bool hovered = ImGui::IsItemHovered();
    if ( clicked ) v = !v;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float a  = Theme::alpha();

    ImVec4 track = v ? Theme::accent() : Theme::trackOff();
    if ( hovered ) track = Theme::shade( track, 1.12f );
    track.w *= a;
    dl->AddRectFilled( p, ImVec2( p.x + w, p.y + h ), col( track ), r );

    const ImVec2 kc( v ? p.x + w - r : p.x + r, p.y + r );
    dl->AddCircleFilled( kc, r - 1.5f, col( Theme::withAlpha( ImVec4( 0.97f, 0.98f, 1.0f, 1.0f ), a ) ) );

    if ( tooltip && hovered ) ImGui::SetTooltip( "%s", tooltip );

    if ( label && label[0] ) {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( label );
    }
    return clicked;
}

bool labeledSwitch( const char* label, bool& v, const char* id, const char* tooltip ) {
    const std::string wid = id ? std::string( id ) : ( std::string( "##sw_" ) + ( label ? label : "" ) );
    return switchControl( wid.c_str(), v, label, tooltip );
}

bool toggleChip( const char* label, bool& v, const ImVec4& active_color ) {
    const std::string disp = stripImGuiId( label ? label : "" );
    const ImVec2      ts   = ImGui::CalcTextSize( disp.c_str() );
    const float       h    = ImGui::GetFrameHeight();
    const ImVec2      size( ts.x + kSegPadX * 2.0f, h );
    const ImVec2      p    = ImGui::GetCursorScreenPos();

    const bool clicked = ImGui::InvisibleButton( label ? label : "##chip", size );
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
                     unsigned allowed_mask ) {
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
        const bool allow = ( allowed_mask & ( 1u << i ) ) != 0;
        w[i]    = allow ? ImGui::CalcTextSize( disp[i].c_str() ).x + kSegPadX * 2.0f : 0.f;
        xoff[i] = total;
        total += w[i];
    }
    if ( total <= 0.f ) { ImGui::PopID(); return false; }

    const float a = Theme::alpha();
    const ImVec2 end( start.x + total, start.y + h );
    dl->AddRectFilled( start, end, col( Theme::withAlpha( Theme::chipOff(), a ) ), h * 0.5f );
    dl->AddRect( start, end, col( Theme::withAlpha( Theme::border(), a ) ), h * 0.5f );

    bool changed = false;
    for ( int i = 0; i < count; ++i ) {
        if ( w[i] <= 0.f ) continue;
        ImGui::SetCursorScreenPos( ImVec2( start.x + xoff[i], start.y ) );
        ImGui::PushID( i );
        const bool clicked = ImGui::InvisibleButton( "##seg", ImVec2( w[i], h ) );
        const bool hovered = ImGui::IsItemHovered();
        ImGui::PopID();

        const bool   on = ( mask & ( 1u << i ) ) != 0;
        const ImVec2 a0( start.x + xoff[i] + 1.f, start.y + 1.f );
        const ImVec2 b0( start.x + xoff[i] + w[i] - 1.f, start.y + h - 1.f );
        if ( on )
            dl->AddRectFilled( a0, b0, col( Theme::withAlpha( items[i].color, a ) ), h * 0.5f - 1.f );
        else if ( hovered )
            dl->AddRectFilled( a0, b0, col( Theme::withAlpha( Theme::surfaceHi(), a ) ), h * 0.5f - 1.f );

        ImVec4 tc = on ? Theme::contrastOn( items[i].color ) : Theme::text();
        tc.w *= a;
        centeredText( dl, start.x + xoff[i], w[i], start.y, h, tc, disp[i].c_str() );

        if ( hovered && items[i].tooltip ) ImGui::SetTooltip( "%s", items[i].tooltip );

        if ( clicked ) { mask ^= ( 1u << i ); changed = true; }
    }

    ImGui::PopID();
    ImGui::SetCursorScreenPos( ImVec2( start.x, start.y + h ) );
    return changed;
}

bool segmentedSingle( const char* id, const SegmentItem* items, int count, int& idx ) {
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
        xoff[i] = total;
        total += w[i];
    }

    const float a = Theme::alpha();
    const ImVec2 end( start.x + total, start.y + h );
    dl->AddRectFilled( start, end, col( Theme::withAlpha( Theme::chipOff(), a ) ), h * 0.5f );
    dl->AddRect( start, end, col( Theme::withAlpha( Theme::border(), a ) ), h * 0.5f );

    bool changed = false;
    for ( int i = 0; i < count; ++i ) {
        ImGui::SetCursorScreenPos( ImVec2( start.x + xoff[i], start.y ) );
        ImGui::PushID( i );
        const bool clicked = ImGui::InvisibleButton( "##seg", ImVec2( w[i], h ) );
        const bool hovered = ImGui::IsItemHovered();
        ImGui::PopID();

        const bool   on = ( idx == i );
        const ImVec2 a0( start.x + xoff[i] + 1.f, start.y + 1.f );
        const ImVec2 b0( start.x + xoff[i] + w[i] - 1.f, start.y + h - 1.f );
        if ( on )
            dl->AddRectFilled( a0, b0, col( Theme::withAlpha( items[i].color, a ) ), h * 0.5f - 1.f );
        else if ( hovered )
            dl->AddRectFilled( a0, b0, col( Theme::withAlpha( Theme::surfaceHi(), a ) ), h * 0.5f - 1.f );

        ImVec4 tc = on ? Theme::contrastOn( items[i].color ) : Theme::text();
        tc.w *= a;
        centeredText( dl, start.x + xoff[i], w[i], start.y, h, tc, disp[i].c_str() );

        if ( hovered && items[i].tooltip ) ImGui::SetTooltip( "%s", items[i].tooltip );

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

    constexpr float kPadX = 12.f;
    constexpr float kPadY = 9.f;
    constexpr float kGap  = 4.f;

    const ImVec2 tsz = ImGui::CalcTextSize( t.c_str() );
    if ( width <= 0.f ) width = std::max( tsz.x + kPadX * 2.f, 190.f );

    const std::vector<std::string> desc_lines =
        desc.empty() ? std::vector<std::string>{} : wrapText( desc, width - kPadX * 2.f, 3 );
    const float line_h = ImGui::GetTextLineHeight();
    const float text_h = tsz.y + ( desc_lines.empty() ? 0.f : kGap + (float)desc_lines.size() * line_h );
    if ( height <= 0.f ) height = std::max( kPadY * 2.f + text_h, ImGui::GetFrameHeight() * 1.6f );

    const ImVec2 p    = ImGui::GetCursorScreenPos();
    const ImVec2 size( width, height );

    const bool clicked = ImGui::InvisibleButton( title ? title : "##selcard", size );
    const bool hovered = ImGui::IsItemHovered();
    if ( tooltip && hovered ) ImGui::SetTooltip( "%s", tooltip );

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float a  = Theme::alpha();
    const float r  = ImGui::GetStyle().FrameRounding + 2.f;

    ImVec4 bg;
    if ( selected )      bg = color;
    else if ( current )  bg = Theme::withAlpha( color, 0.22f );
    else                 bg = Theme::withAlpha( color, 0.12f );
    if ( hovered ) bg = Theme::shade( bg, 1.12f );
    bg.w *= a;

    // The live/current choice (when a different one is staged) gets a heavier
    // colour border so "active" reads apart from "staged" and "idle".
    const bool  is_current = current && !selected;
    const float thickness  = is_current ? 2.f : 1.f;

    const ImVec2 e( p.x + size.x, p.y + size.y );
    dl->AddRectFilled( p, e, col( bg ), r );
    dl->AddRect( p, e, col( Theme::withAlpha( color, is_current ? a : a * 0.6f ) ), r, 0, thickness );

    // Title.
    ImVec4 tc = selected ? Theme::contrastOn( color ) : Theme::text();
    tc.w *= a;
    dl->AddText( ImVec2( p.x + kPadX, p.y + kPadY ), col( tc ), t.c_str() );

    // Description: dim, secondary to the title.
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
    ImGui::SetNextItemWidth( width );
    return dragOrEditFloat( id, v, 0.f, 0.f, 0.f, fmt );
}

bool inlineDouble( const char* label, const char* id, double* v, float width, const char* fmt ) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( width );
    return dragOrEditDouble( id, v, 0.f, 0.0, 0.0, fmt );
}

bool inlineInt( const char* label, const char* id, int* v, int min, int max, float width, const char* fmt ) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( width );
    return dragOrEditInt( id, v, 0.f, min, max, fmt );
}

bool ghostButton( const char* label, const ImVec2& size ) {
    ImGui::PushStyleColor( ImGuiCol_Button, Theme::withAlpha( Theme::surface(), 0.65f ) );
    ImGui::PushStyleColor( ImGuiCol_ButtonHovered, Theme::withAlpha( Theme::surfaceHi(), 0.90f ) );
    ImGui::PushStyleColor( ImGuiCol_ButtonActive, Theme::withAlpha( Theme::surfaceActive(), 1.0f ) );
    const bool clicked = ImGui::Button( label, size );
    ImGui::PopStyleColor( 3 );
    return clicked;
}

// --- section cards + collapsible headers ----------------------------------------

bool sectionCardBegin( const char* id, float pad_x, float pad_y, float height ) {
    ImGui::PushStyleColor( ImGuiCol_ChildBg, Theme::cardBg() );
    ImGui::PushStyleColor( ImGuiCol_Border, Theme::border() );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildRounding, 10.f );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildBorderSize, 1.f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( pad_x, pad_y ) );
    // A positive height forces a fixed card (paired cards line up); otherwise the
    // card auto-sizes to its content. Unlike Begin(), BeginChild may report false
    // when clipped, but EndChild must still be called — callers always pair them.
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
    const float       h     = ImGui::GetFrameHeight();

    // The optional action button reserves its width on the right; the header's
    // click/draw area is everything to its left.
    const std::string action = action_label ? action_label : "";
    const float       action_w =
        action.empty() ? 0.f : ImGui::CalcTextSize( action.c_str() ).x + 2.f * st.FramePadding.x;
    const float action_gap = action.empty() ? 0.f : st.ItemSpacing.x;
    const float hdr_w      = std::max( 1.f, avail - action_w - action_gap );

    ImGui::InvisibleButton( "##sectionhdr", ImVec2( hdr_w, h ) );
    const bool hovered = ImGui::IsItemHovered();
    if ( ImGui::IsItemClicked() ) res.open = !open;

    ImDrawList* dl       = ImGui::GetWindowDrawList();
    const ImU32 chev_col = ImGui::GetColorU32( hovered ? Theme::text() : Theme::textDim() );
    const float cy       = p.y + h * 0.5f;
    const float cx       = p.x + 5.f;
    if ( res.open ) {
        dl->AddLine( ImVec2( cx - 4.f, cy - 2.f ), ImVec2( cx, cy + 2.f ), chev_col, 1.6f );
        dl->AddLine( ImVec2( cx, cy + 2.f ), ImVec2( cx + 4.f, cy - 2.f ), chev_col, 1.6f );
    } else {
        dl->AddLine( ImVec2( cx - 2.f, cy - 4.f ), ImVec2( cx + 2.f, cy ), chev_col, 1.6f );
        dl->AddLine( ImVec2( cx + 2.f, cy ), ImVec2( cx - 2.f, cy + 4.f ), chev_col, 1.6f );
    }

    const char*  lab     = label ? label : "";
    const ImVec2 ls      = ImGui::CalcTextSize( lab );
    const float  lx      = p.x + 16.f;
    const float  ly      = p.y + ( h - ls.y ) * 0.5f;
    const ImU32  lab_col = ImGui::GetColorU32( Theme::text() );
    dl->AddText( ImVec2( lx, ly ), lab_col, lab );
    dl->AddText( ImVec2( lx + 0.6f, ly ), lab_col, lab ); // fake-bold pass

    // Rule filling the gap between the label and the action button / right edge.
    const float rule_x0 = lx + ls.x + 10.f;
    const float rule_x1 = p.x + hdr_w - 2.f;
    if ( rule_x1 > rule_x0 )
        dl->AddLine( ImVec2( rule_x0, cy ), ImVec2( rule_x1, cy ),
                     ImGui::GetColorU32( Theme::withAlpha( Theme::border(), 0.9f ) ), 1.f );

    if ( !action.empty() ) {
        ImGui::SetCursorScreenPos( ImVec2( p.x + avail - action_w, p.y ) );
        {
            ScopedDisabled lock( !action_enabled );
            res.action_clicked = accentButton( action.c_str(), ImVec2( action_w, h ) );
        }
        if ( action_tooltip && ImGui::IsItemHovered() ) ImGui::SetTooltip( "%s", action_tooltip );
    }

    ImGui::SetCursorScreenPos( ImVec2( p.x, p.y + h ) );
    ImGui::PopID();
    return res;
}

bool switchControlTitled( const char* id, bool& v, const char* title, const char* subtitle,
                          const char* tooltip ) {
    const bool clicked = switchControl( id, v, nullptr, tooltip );
    ImGui::SameLine();
    ImGui::BeginGroup();
    ImGui::TextUnformatted( title ? title : "" );
    ImGui::TextDisabled( "%s", subtitle ? subtitle : "" );
    ImGui::EndGroup();
    return clicked;
}

// --- collapsible toolbar (bubbles + cards in one flow) --------------------------

namespace {

// Shared left-to-right flow for a toolbar row. Items are bubbles (collapsed) or
// cards (expanded); both wrap onto a new row when they do not fit, and items in a
// row are top-aligned so a tall card does not push its neighbours down. Because
// both item kinds share this flow, expanding a group fills its own slot and simply
// pushes the following items to the right / onto the next row.
struct ToolbarFlow {
    bool  has_prev    = false;
    float line_left   = 0.f;
    float right_limit = 0.f;
    float row_top     = 0.f;
    float row_bottom  = 0.f;
    float last_right  = 0.f;
    float max_bottom  = 0.f;
};

ToolbarFlow& toolbarFlow() { static ToolbarFlow s; return s; }

ToolbarExpandMode s_bubble_mode     = ToolbarExpandMode::InlineOriginal;
ImVec2            s_last_bubble_pos = ImVec2( 0.f, 0.f );

struct ToolbarCardState {
    ImDrawList* dl = nullptr;
    ImGuiID     key = 0;
    std::string close_id; ///< unique ImGui id for this card's close button
};

std::vector<ToolbarCardState>&      cardStack() { static std::vector<ToolbarCardState> s; return s; }
std::unordered_map<ImGuiID, float>& cardWidths() { static std::unordered_map<ImGuiID, float> s; return s; }

// Last measured expanded-card height, keyed by a per-window id. A single shared
// value let one window's card (e.g. a two-line History card) raise the bubble
// height of every other window's toolbar; keying by window keeps each bar
// self-consistent — all its bubbles match its own cards.
std::unordered_map<ImGuiID, float>& cardHeights() { static std::unordered_map<ImGuiID, float> s; return s; }

// Stable map key for the current window. ImGui ids are already scoped to the
// window, so the same literal resolves to a different id in each window.
ImGuiID cardHeightKey() { return ImGui::GetID( "##toolbar_cardheight" ); }

// Place the next item of width @p w, wrapping if it does not fit the current row.
void flowPlace( float w ) {
    ToolbarFlow& f = toolbarFlow();
    if ( !f.has_prev ) return; // first item: cursor is already at (line_left, row_top)
    const ImGuiStyle& st = ImGui::GetStyle();
    const float       nx = f.last_right + st.ItemSpacing.x;
    if ( nx + w <= f.right_limit ) {
        ImGui::SetCursorScreenPos( ImVec2( nx, f.row_top ) );
    } else {
        const float ny = f.row_bottom + st.ItemSpacing.y;
        ImGui::SetCursorScreenPos( ImVec2( f.line_left, ny ) );
        f.row_top    = ny;
        f.row_bottom = ny;
    }
}

void flowCommit( float right, float bottom ) {
    ToolbarFlow& f = toolbarFlow();
    f.has_prev   = true;
    f.last_right = right;
    f.row_bottom = std::max( f.row_bottom, bottom );
    f.max_bottom = std::max( f.max_bottom, bottom );
}

void flowBegin() {
    ToolbarFlow& f = toolbarFlow();
    f              = ToolbarFlow{};
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing,
                         ImVec2( ImGui::GetStyle().ItemSpacing.x, 6.f ) );
    ImGui::Dummy( ImVec2( 0.f, 2.f ) ); // breathing room below the window edge
    const ImVec2 p = ImGui::GetCursorScreenPos();
    f.line_left    = p.x;
    f.right_limit  = p.x + ImGui::GetContentRegionAvail().x;
    f.row_top      = p.y;
    f.row_bottom   = p.y;
    f.max_bottom   = p.y;
}

void flowEnd() {
    ToolbarFlow& f = toolbarFlow();
    ImGui::SetCursorScreenPos(
        ImVec2( f.line_left, f.max_bottom + ImGui::GetStyle().ItemSpacing.y ) );
    ImGui::PopStyleVar();
}

// Height of one toolbar item. A collapsed bubble is raised to its window's
// expanded-card height so the row never changes height when a group opens. Once a
// card has been drawn in this window, its measured height is used verbatim; until
// then the exact structural formula stands in (top pad + header line + control row
// + bottom pad plus the three inter-item spacings the layout inserts).
float toolbarItemHeight() {
    const auto it = cardHeights().find( cardHeightKey() );
    if ( it != cardHeights().end() && it->second > 0.f ) return it->second;
    const ImGuiStyle& st = ImGui::GetStyle();
    return 2.f * kCardPadY + ImGui::GetTextLineHeight() + ImGui::GetFrameHeight() + 3.f * st.ItemSpacing.y;
}

} // namespace

void toolbarBubbleBarBegin( ToolbarExpandMode mode ) {
    s_bubble_mode = mode;
    flowBegin();
}

ToolbarExpandMode toolbarBubbleMode() { return s_bubble_mode; }

void toolbarBubbleBarEnd() { flowEnd(); }

// Back-compat aliases: the card helpers share the same flow.
void toolbarBegin() { flowBegin(); }
void toolbarEnd() { flowEnd(); }

ImVec2 toolbarLastBubblePos() { return s_last_bubble_pos; }

bool toolbarBubble( const char* icon, const char* label, bool active ) {
    const std::string disp = stripImGuiId( label ? label : "" );
    const char*       ic   = icon ? icon : "";
    const ImVec2      its  = ImGui::CalcTextSize( ic );
    const ImVec2      tts  = ImGui::CalcTextSize( disp.c_str() );
    const float       padx = 12.f, gap = 3.f;
    const ImVec2      size( std::max( its.x, tts.x ) + padx * 2.f, toolbarItemHeight() );

    flowPlace( size.x );
    const ImVec2 p       = ImGui::GetCursorScreenPos();
    const bool   clicked = ImGui::InvisibleButton( label ? label : "##bubble", size );
    const bool   hovered = ImGui::IsItemHovered();

    ImDrawList* dl  = ImGui::GetWindowDrawList();
    const float a   = Theme::alpha();
    const float rnd = 8.f;

    ImVec4 bg = active ? Theme::withAlpha( Theme::accent(), 0.20f ) : Theme::chipOff();
    bg.w *= a;
    if ( hovered ) bg = Theme::shade( bg, 1.15f );
    const ImVec2 e( p.x + size.x, p.y + size.y );
    dl->AddRectFilled( p, e, col( bg ), rnd );
    dl->AddRect( p, e, col( Theme::withAlpha( active ? Theme::accent() : Theme::border(), a ) ), rnd );

    ImVec4 ic_col = active ? Theme::accent() : Theme::text();
    ic_col.w *= a;
    ImVec4 tc = Theme::text();
    tc.w *= a;

    // Centre the icon-above-label block vertically in the (card-height) bubble.
    const float block = its.y + gap + tts.y;
    const float oy    = p.y + ( size.y - block ) * 0.5f;
    centeredText( dl, p.x, size.x, oy, its.y, ic_col, ic );
    centeredText( dl, p.x, size.x, oy + its.y + gap, tts.y, tc, disp.c_str() );

    s_last_bubble_pos = ImVec2( p.x, p.y + size.y );
    flowCommit( p.x + size.x, p.y + size.y );
    return clicked;
}

bool beginToolbarPanel( const char* id, bool* p_open ) {
    ImGui::PushStyleColor( ImGuiCol_WindowBg, Theme::cardBg() );
    ImGui::PushStyleColor( ImGuiCol_Border, Theme::border() );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowBorderSize, 1.f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowRounding, 10.f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( 14.f, 12.f ) );

    const ImGuiWindowFlags flags = ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoDocking |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoCollapse |
                                   ImGuiWindowFlags_NoFocusOnAppearing;
    const bool visible = ImGui::Begin( id, p_open, flags );
    if ( !visible ) {
        // Begin() must still be paired with End() even when a window is collapsed;
        // here that only happens once the close button cleared *p_open.
        ImGui::End();
        ImGui::PopStyleVar( 3 );
        ImGui::PopStyleColor( 2 );
        return false;
    }
    return true;
}

void endToolbarPanel() {
    ImGui::End();
    ImGui::PopStyleVar( 3 );
    ImGui::PopStyleColor( 2 );
}

// --- card toolbar (shares the bubble flow) --------------------------------------

void toolbarCard( const char* icon, const char* title ) {
    const ImGuiID key = ImGui::GetID( title ? title : "" );
    auto          it  = cardWidths().find( key );
    const float   w   = it != cardWidths().end()
                          ? it->second
                          : ImGui::CalcTextSize( title ? title : "" ).x + 180.f;
    flowPlace( w );

    ImGui::BeginGroup();
    ToolbarCardState cs;
    cs.dl       = ImGui::GetWindowDrawList();
    cs.key      = key;
    cs.close_id = std::string( ICON_XMARK ) + "##cardclose" + ( title ? title : "" );
    cs.dl->ChannelsSplit( 2 );
    cs.dl->ChannelsSetCurrent( 1 );
    cardStack().push_back( cs );

    ImGui::Dummy( ImVec2( 0.f, kCardPadY ) );
    ImGui::Indent( kCardPadX );
    const ImVec2 base = ImGui::GetCursorPos();
    if ( icon && icon[0] ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::accent() );
        ImGui::TextUnformatted( icon );
        ImGui::PopStyleColor();
        ImGui::SameLine();
    }
    ImGui::TextDisabled( "%s", title ? title : "" );
    ImGui::SetCursorPos( ImVec2( base.x, base.y + ImGui::GetTextLineHeightWithSpacing() ) );
}

bool toolbarCardEnd() {
    ToolbarCardState cs = cardStack().back();
    cardStack().pop_back();

    ImGui::Dummy( ImVec2( 0.f, kCardPadY ) );
    ImGui::Unindent( kCardPadX );
    ImGui::EndGroup();

    const ImVec2 mn = ImGui::GetItemRectMin();
    const ImVec2 mx = ImGui::GetItemRectMax();
    const ImVec2 a( mn.x, mn.y );
    const ImVec2 b( mx.x + kCardPadX, mx.y );
    const float  rounding = ImGui::GetStyle().FrameRounding + 2.f;

    cs.dl->ChannelsSetCurrent( 0 );
    cs.dl->AddRectFilled( a, b, col( Theme::cardBg() ), rounding );
    cs.dl->AddRect( a, b, col( Theme::border() ), rounding );

    // Close button: a borderless ✕ hit-box in the card's TOP-RIGHT corner. It is
    // handled here, after the content, because only now is the card's width known.
    const float  gs  = ImGui::GetFontSize();
    const ImVec2 csz( gs + 10.f, gs + 10.f );
    const ImVec2 cmn( b.x - kCardPadX - csz.x + 4.f, a.y + 3.f );
    ImGui::SetCursorScreenPos( cmn );
    const bool closed = ImGui::InvisibleButton( cs.close_id.c_str(), csz );
    const bool chover = ImGui::IsItemHovered();

    cs.dl->ChannelsSetCurrent( 1 );
    const ImVec2 gts = ImGui::CalcTextSize( ICON_XMARK );
    cs.dl->AddText( ImVec2( cmn.x + ( csz.x - gts.x ) * 0.5f, cmn.y + ( csz.y - gts.y ) * 0.5f ),
                    col( chover ? Theme::text() : Theme::textDim() ), ICON_XMARK );

    cs.dl->ChannelsMerge();

    cardWidths()[cs.key] = b.x - a.x;
    cardHeights()[cardHeightKey()] = b.y - a.y; // bubbles in this window adopt it
    flowCommit( b.x, b.y );
    return closed;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
