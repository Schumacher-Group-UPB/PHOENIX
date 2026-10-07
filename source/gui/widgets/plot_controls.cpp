#ifdef SFML_RENDER

#include "gui/widgets/plot_controls.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <system_error>
#include <unordered_map>
#include <vector>

#include "imgui.h"
#include "imgui_internal.h" // SeparatorEx / ImGuiSeparatorFlags_Vertical (not exposed in imgui.h)
#include "implot.h"

#include "system/system_parameters.hpp" // sys.filehandler (exportDir forwarder)
#include "gui/core/colormap_store.hpp"  // ColormapStore::combo

namespace PHOENIX::Gui {

namespace {

// Colour used by the "Auto X" / "Auto Y" buttons when a follow is armed.
constexpr ImVec4 kFollowColor{ 0.20f, 0.60f, 0.20f, 0.90f };

// History-buffer control clamps. Shared by historyWindowRow (window + capacity)
// and bufferCapRow (capacity only) so a buffer whose cap is edited outside a
// display-window row gets the same lower clamps. There is no upper ceiling.
constexpr int kMinHistoryWindow  = 10; // lower clamp for window AND capacity
constexpr int kMinMaxDiv2        = 16; // floor for the ÷2 button

// Full-word tooltip for each standard component, in CompBits order.
const char* componentTooltip( int idx ) {
    static const char* s_tooltips[] = {
        "|z| magnitude",
        "|z|\xc2\xb2 intensity",
        "Re real part",
        "Im imaginary part",
        "arg phase",
        "z complex-input FFT",
    };
    return s_tooltips[ std::clamp( idx, 0, (int)std::size( s_tooltips ) - 1 ) ];
}

// Single-letter label for the compact variant, in CompBits order.
const char* componentShortLabel( int idx ) {
    static const char* s_short[] = { "a", "\xc2\xb2", "R", "I", "\xcf\x86", "z" };
    return s_short[ std::clamp( idx, 0, (int)std::size( s_short ) - 1 ) ];
}

// "drag to change · double-click to edit" tooltip attached to every
// dragOrEdit* widget.
void attachDragTooltip() {
    attachTooltip( "drag to change (hold Shift for fine) \xc2\xb7 double-click to edit" );
}

/**
 * @brief Progressive drag sensitivity multiplier for the dragOrEdit* widgets.
 *
 * ImGui charges a fixed "speed" per pixel, which makes small parameters jump and
 * large ones crawl. Scale that speed by how far the mouse has travelled from the
 * press point: 1x for a nudge, up to ~100x for a long sweep. Holding Shift
 * divides it by ten for precise work. Returns 1 when not dragging, so it is inert
 * for every other widget.
 */
float dragSensitivityScale() {
    if ( !ImGui::IsMouseDown( ImGuiMouseButton_Left ) ) return 1.0f;
    const float travel = std::fabs( ImGui::GetMouseDragDelta( ImGuiMouseButton_Left ).x );
    float       scale  = 1.0f + ( travel / 50.0f ) * ( travel / 50.0f );
    if ( scale > 100.0f ) scale = 100.0f;
    if ( ImGui::GetIO().KeyShift ) scale *= 0.1f;
    return scale;
}

} // namespace

bool autoscaleButtons( const char* id, AxisFollow& f ) {
    ImGui::PushID( id );
    const bool x_changed = toggleButton( "Auto X", "Auto X", f.x, kFollowColor );
    attachTooltip( "Auto-fit the X axis to the newest data" );
    ImGui::SameLine();
    const bool y_changed = toggleButton( "Auto Y", "Auto Y", f.y, kFollowColor );
    attachTooltip( "Auto-fit the Y axis to the newest data" );
    ImGui::PopID();
    return x_changed || y_changed;
}

void applyAxisFollow( const AxisFollow& f, ImPlotAxisFlags& x_flags, ImPlotAxisFlags& y_flags ) {
    if ( f.x ) x_flags |= ImPlotAxisFlags_AutoFit;
    if ( f.y ) y_flags |= ImPlotAxisFlags_AutoFit;
}

void breakFollowOnInteraction( AxisFollow& f ) {
    const auto& io = ImGui::GetIO();
    const bool interacting = io.MouseWheel != 0.f ||
                             ImGui::IsMouseDragging( ImGuiMouseButton_Left ) ||
                             ImGui::IsMouseDragging( ImGuiMouseButton_Right );
    if ( !interacting ) {
        // A double-click on the plot body resets the view (ImPlot behaviour);
        // re-arm both axes to match, so follow resumes with the reset.
        if ( ImGui::IsMouseDoubleClicked( ImGuiMouseButton_Left ) && ImPlot::IsPlotHovered() )
            f.x = f.y = true;
        return;
    }
    const bool hx = ImPlot::IsAxisHovered( ImAxis_X1 );
    const bool hy = ImPlot::IsAxisHovered( ImAxis_Y1 );
    if ( hx && !hy )        f.x = false;           // X-axis region only
    else if ( hy && !hx )   f.y = false;           // Y-axis region only
    else if ( ImPlot::IsPlotHovered() ) f.x = f.y = false; // 2-D body pan/zoom
}

bool scaleControlsRow( const char* id, const ColormapStore& colormaps, ScaleControls& s,
                       unsigned show_mask ) {
    bool changed = false;
    bool first   = true;
    ImGui::PushID( id );

    if ( show_mask & ScaleShowLog ) {
        changed |= ImGui::Checkbox( "Log##log", &s.log );
        attachTooltip( "Display values on a log10 scale" );
        first = false;
    }

    if ( show_mask & ScaleShowFixRange ) {
        if ( !first ) ImGui::SameLine();
        changed |= ImGui::Checkbox( "Fix range##fr", &s.fix_range );
        attachTooltip( "Lock the scale to a fixed min/max instead of auto-fitting" );
        first = false;
        if ( s.fix_range ) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 90.f );
            changed |= dragOrEditFloat( "##min", &s.vmin, 0.f, 0.f, 0.f, "%.3e" );
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 90.f );
            changed |= dragOrEditFloat( "##max", &s.vmax, 0.f, 0.f, 0.f, "%.3e" );
        }
    }

    if ( show_mask & ScaleShowColormap ) {
        if ( !first ) ImGui::SameLine();
        ImGui::SetNextItemWidth( 90.f );
        changed |= colormaps.combo( "##cmap", s.colormap );
    }

    ImGui::PopID();
    return changed;
}

bool bufferCapRow( int& cap ) {
    cap = std::max( cap, kMinHistoryWindow );
    const int kMaxCapacity = std::numeric_limits<int>::max(); // no hard ceiling; int is the only bound

    bool changed = false;

    ImGui::TextUnformatted( "Max" );
    attachTooltip( "Retained-buffer capacity per tracked series.\n"
                   "When full the OLDEST entry is dropped (FIFO) - memory is the only practical bound." );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 70.f );
    changed |= dragOrEditInt( "##max", &cap, 0.f, kMinHistoryWindow, kMaxCapacity ); // lower clamp, no ceiling

    ImGui::SameLine();
    if ( cap >= kMaxCapacity ) ImGui::BeginDisabled();
    if ( ImGui::SmallButton( "\xc3\x97" "2##dbl" ) )
        cap = ( cap > kMaxCapacity / 2 ) ? kMaxCapacity : cap * 2;
    if ( cap >= kMaxCapacity ) ImGui::EndDisabled();
    attachTooltip( "Double the buffer capacity" );

    ImGui::SameLine();
    if ( cap <= kMinMaxDiv2 ) ImGui::BeginDisabled();
    if ( ImGui::SmallButton( "\xc3\xb7" "2##hlf" ) ) cap = std::max( cap / 2, kMinMaxDiv2 );
    if ( cap <= kMinMaxDiv2 ) ImGui::EndDisabled();
    attachTooltip( "Halve the buffer capacity" );

    return changed;
}

// "<used>/<cap> elements · ≈ <size>" memory text for a ring-buffer readout.
std::string bufferMemoryText( std::size_t elements, std::size_t bytes, int cap ) {
    char buf[96];
    if ( cap > 0 )
        std::snprintf( buf, sizeof( buf ),
                       "\xe2\x89\x88 %.2f MB  \xc2\xb7  %zu/%d elements",
                       (double)bytes / ( 1024.0 * 1024.0 ), elements, cap );
    else
        std::snprintf( buf, sizeof( buf ),
                       "\xe2\x89\x88 %.2f MB  \xc2\xb7  %zu elements",
                       (double)bytes / ( 1024.0 * 1024.0 ), elements );
    return buf;
}

bool historyWindowRow( const char* id, HistoryWindowControl& h ) {
    h.max    = std::max( h.max, kMinHistoryWindow );
    h.window = std::clamp( h.window, kMinHistoryWindow, h.max );

    bool changed = false;
    ImGui::PushID( id );

    char wlabel[32];
    if ( h.window >= h.max ) std::snprintf( wlabel, sizeof( wlabel ), "Window: All" );
    else                     std::snprintf( wlabel, sizeof( wlabel ), "Window: %d", h.window );
    ImGui::SetNextItemWidth( -205.f );
    changed |= ImGui::SliderInt( "##win", &h.window, kMinHistoryWindow, h.max, wlabel );
    attachTooltip( "Samples shown in the plot and used for the FFT" );

    const int old_max = h.max;

    ImGui::SameLine();
    changed |= bufferCapRow( h.max );

    // If the user was at "All" (window == old max) and grew or shrank the
    // buffer, keep them at "All" — the intuitive behaviour when doubling.
    if ( h.max != old_max ) {
        changed = true;
        if ( h.window >= old_max ) h.window = h.max;
        h.window = std::clamp( h.window, kMinHistoryWindow, h.max );
    }

    ImGui::PopID();
    return changed;
}

bool fftCadenceRow( const char* id, FftCadence& c ) {
    bool changed = false;
    ImGui::PushID( id );

    changed |= ImGui::Checkbox( "Every frame##evfr", &c.every_frame );
    attachTooltip( "Recomputes the transform on every rendered frame \xe2\x80\x94 "
                   "accurate but costly on large windows." );

    ImGui::SameLine();
    char lbl[32];
    std::snprintf( lbl, sizeof( lbl ), "Recompute: %.2f s", (double)c.interval_s );
    ImGui::SetNextItemWidth( 170.f );
    changed |= ImGui::SliderFloat( "##ivl", &c.interval_s, 0.05f, 10.0f, lbl,
                                   ImGuiSliderFlags_Logarithmic );

    ImGui::PopID();
    return changed;
}

bool fftCadenceDue( const FftCadence& c, FftTimePoint& last, bool force ) {
    if ( force || c.every_frame ||
         std::chrono::duration<float>( FftClock::now() - last ).count() >= c.interval_s ) {
        last = FftClock::now();
        return true;
    }
    return false;
}

std::span<const CompInfo> standardComponents() {
    static const CompInfo s_comps[] = {
        { "|z|",          { 1.00f, 1.00f, 1.00f, 1.f } }, // CompAbs
        { "|z|\xc2\xb2",  { 0.75f, 0.75f, 0.75f, 1.f } }, // CompAbs2
        { "Re",           { 0.30f, 1.00f, 0.30f, 1.f } }, // CompRe
        { "Im",           { 1.00f, 0.50f, 0.10f, 1.f } }, // CompIm
        { "arg",          { 0.40f, 0.80f, 1.00f, 1.f } }, // CompArg
        { "z",            { 1.00f, 0.80f, 0.20f, 1.f } }, // CompZ (complex FFT input)
    };
    return s_comps;
}

bool componentToggleRow( const char* id, unsigned& mask, unsigned allowed_mask, const char* prefix ) {
    bool changed = false;
    bool first   = true;
    ImGui::PushID( id );
    if ( prefix && prefix[0] ) {
        ImGui::TextDisabled( "%s", prefix );
        first = false;
    }
    const auto comps = standardComponents();
    for ( int i = 0; i < (int)comps.size(); ++i ) {
        const unsigned bit = 1u << i;
        if ( !( allowed_mask & bit ) ) continue;
        if ( !first ) ImGui::SameLine();
        first = false;
        bool on = ( mask & bit ) != 0;
        ImGui::PushID( i );
        ImGui::PushStyleColor( ImGuiCol_Text, comps[i].col );
        if ( ImGui::Checkbox( comps[i].suffix, &on ) ) {
            changed = true;
            if ( on ) mask |= bit;
            else      mask &= ~bit;
        }
        ImGui::PopStyleColor();
        ImGui::PopID();
        attachTooltip( "%s", componentTooltip( i ) );
    }
    ImGui::PopID();
    return changed;
}

bool componentToggleRowCompact( const char* id, unsigned& mask, unsigned allowed_mask ) {
    bool changed = false;
    bool first   = true;
    ImGui::PushID( id );
    const auto comps = standardComponents();
    for ( int i = 0; i < (int)comps.size(); ++i ) {
        const unsigned bit = 1u << i;
        if ( !( allowed_mask & bit ) ) continue;
        if ( !first ) ImGui::SameLine();
        first = false;
        bool on = ( mask & bit ) != 0;
        ImGui::PushID( i );
        ImGui::PushStyleColor( ImGuiCol_Text, comps[i].col );
        if ( ImGui::Checkbox( componentShortLabel( i ), &on ) ) {
            changed = true;
            if ( on ) mask |= bit;
            else      mask &= ~bit;
        }
        ImGui::PopStyleColor();
        ImGui::PopID();
        attachTooltip( "%s", componentTooltip( i ) );
    }
    ImGui::PopID();
    return changed;
}

namespace {

// Last measured outer width of each toolbar group, keyed by the group label's
// window-scoped ImGui id. The old wrap test used a caption-width guess, which
// was far smaller than a group's real width and so wrapped too late; measuring
// the group after it is drawn lets the NEXT row wrap before it overflows.
std::unordered_map<ImGuiID, float>& toolbarGroupWidths() {
    static std::unordered_map<ImGuiID, float> s_widths;
    return s_widths;
}

// Group ids pushed by beginToolbarGroup and popped by endToolbarGroup (calls
// are strictly nested), so end can file the measured width under the right key.
std::vector<ImGuiID>& toolbarGroupStack() {
    static std::vector<ImGuiID> s_stack;
    return s_stack;
}

// Screen-space layout state for a row of multi-line groups (caption + controls).
// ImGui's line-based SameLine() cannot align such groups: after a multi-line
// group it resolves to the group's LAST line, not its top, so every group after
// a separator drifts one line lower. These fields let the helpers place each
// group explicitly instead of relying on CursorPosPrevLine.
struct ToolbarRowState {
    float row_top_y    = 0.0f;  ///< screen Y of the current row's caption top
    float row_bottom_y = 0.0f;  ///< screen Y of the deepest group bottom so far
    float last_right_x = 0.0f;  ///< screen X of the last placed group's right edge
    bool  placed       = false;  ///< true when a separator already positioned the group
};
ToolbarRowState& toolbarRow() {
    static ToolbarRowState s_state;
    return s_state;
}

// First-frame estimate, used until a group has been measured once. Deliberately
// generous (caption + a couple of controls) so an unmeasured group errs toward
// wrapping early rather than clipping.
float toolbarGroupEstimate( const char* label ) {
    return ImGui::CalcTextSize( label ? label : "" ).x + 120.f;
}

// Measured width of a group, or the fallback estimate before it has been drawn.
float toolbarGroupWidth( const char* label, ImGuiID key ) {
    auto& widths = toolbarGroupWidths();
    auto  it     = widths.find( key );
    return ( it != widths.end() ) ? it->second : toolbarGroupEstimate( label );
}

} // namespace

void toolbarGroupBreakIfNeeded( float estimated_width ) {
    if ( ImGui::GetContentRegionAvail().x < estimated_width )
        ImGui::NewLine();
}

void beginToolbarGroup( const char* label ) {
    ToolbarRowState& row = toolbarRow();
    // The first group of a row (no separator already positioned it) defines the
    // row top. Wrapping is owned by toolbarSeparator(next_label), which runs
    // before this and left the cursor on the next row's first line.
    if ( !row.placed )
        row.row_top_y = ImGui::GetCursorScreenPos().y;
    row.placed = false;

    toolbarGroupStack().push_back( ImGui::GetID( label ? label : "" ) );
    ImGui::BeginGroup();
    if ( label && label[0] ) {
        const ImVec2 base = ImGui::GetCursorPos();
        // Caption uses TextDisabled at normal size (the project has no small
        // font helper); the controls sit on one line beneath it.
        ImGui::TextDisabled( "%s", label );
        ImGui::SetCursorPos( ImVec2( base.x, base.y + ImGui::GetTextLineHeightWithSpacing() ) );
    }
}

void endToolbarGroup() {
    ImGui::EndGroup();
    ToolbarRowState& row = toolbarRow();
    // File this group's actual outer width for next frame's wrap decision.
    if ( !toolbarGroupStack().empty() ) {
        const ImGuiID key = toolbarGroupStack().back();
        toolbarGroupStack().pop_back();
        toolbarGroupWidths()[key] = ImGui::GetItemRectSize().x;
    }
    // Record where the group ended so the separator can span it and the next
    // group can be placed to its right. EndGroup leaves the cursor on the line
    // BELOW the group, at the row's left edge — exactly where a wrap belongs.
    const ImVec2 group_max = ImGui::GetItemRectMax();
    row.last_right_x = group_max.x;
    row.row_bottom_y = std::max( row.row_bottom_y, group_max.y );
}

bool draggableSplitterV( const char* id, float& pane_h, float min_h, float max_h, bool pane_below ) {
    const float thickness = 6.f;
    ImGui::InvisibleButton( id ? id : "##vsplit", ImVec2( ImGui::GetContentRegionAvail().x, thickness ) );
    const bool active = ImGui::IsItemActive();
    if ( ImGui::IsItemHovered() || active ) ImGui::SetMouseCursor( ImGuiMouseCursor_ResizeNS );
    if ( active ) pane_h += ( pane_below ? -1.f : 1.f ) * ImGui::GetIO().MouseDelta.y;
    if ( max_h > min_h ) pane_h = std::clamp( pane_h, min_h, max_h );
    else                 pane_h = std::max( pane_h, min_h );

    const ImVec2 p   = ImGui::GetItemRectMin();
    const ImVec2 q   = ImGui::GetItemRectMax();
    const float  y   = 0.5f * ( p.y + q.y );
    const ImU32  col = active ? IM_COL32( 210, 210, 210, 230 )
                     : ImGui::IsItemHovered() ? IM_COL32( 180, 180, 180, 190 )
                                              : IM_COL32( 120, 120, 120, 150 );
    ImGui::GetWindowDrawList()->AddLine( ImVec2( p.x, y ), ImVec2( q.x, y ), col, active ? 2.f : 1.f );
    return active;
}

void toolbarSeparator( const char* next_label ) {
    ToolbarRowState& row = toolbarRow();
    const float      spacing = ImGui::GetStyle().ItemSpacing.x;

    // Remaining width to the right of the last group. After endToolbarGroup the
    // cursor sits at the row's left edge, so recover the last group's right edge
    // from the content-region width.
    const float line_start_x = ImGui::GetCursorScreenPos().x;
    const float avail_right  = ImGui::GetContentRegionAvail().x - ( row.last_right_x - line_start_x );

    if ( next_label ) {
        const ImGuiID key = ImGui::GetID( next_label );
        const float   w   = toolbarGroupWidth( next_label, key );
        if ( avail_right < w + spacing ) {
            // Wrap: EndGroup already advanced the cursor to the next row's top.
            row.row_bottom_y = 0.0f;
            row.placed       = false;
            return;
        }
    }

    // Same row: draw a vertical divider to the right of the last group, then
    // place the next group after it, top-aligned with the row.
    const float sep_x      = row.last_right_x + spacing;
    const float row_bottom = std::max( row.row_bottom_y, row.row_top_y );
    ImGui::GetWindowDrawList()->AddLine( ImVec2( sep_x, row.row_top_y ),
                                         ImVec2( sep_x, row_bottom ),
                                         ImGui::GetColorU32( ImGuiCol_Separator ) );
    ImGui::SetCursorScreenPos( ImVec2( sep_x + 1.0f + spacing, row.row_top_y ) );
    row.placed = true;
}

bool dragOrEditFloat( const char* label, float* v, float speed, float min, float max,
                      const char* fmt ) {
    if ( speed == 0.f ) speed = std::max( std::fabs( *v ), 1.f ) * 0.01f;
    speed *= dragSensitivityScale();
    const float lo = ( min == max ) ? -std::numeric_limits<float>::max() : min;
    const float hi = ( min == max ) ?  std::numeric_limits<float>::max() : max;
    const bool changed = ImGui::DragFloat( label, v, speed, lo, hi, fmt,
                                           ImGuiSliderFlags_AlwaysClamp );
    attachDragTooltip();
    return changed;
}

bool dragOrEditDouble( const char* label, double* v, float speed, double min, double max,
                       const char* fmt ) {
    if ( speed == 0.f ) speed = (float)( std::max( std::fabs( *v ), 1.0 ) * 0.01 );
    speed *= dragSensitivityScale();
    const bool changed = ImGui::DragScalar( label, ImGuiDataType_Double, v, speed,
                                            ( min == max ) ? nullptr : &min,
                                            ( min == max ) ? nullptr : &max,
                                            fmt, ImGuiSliderFlags_AlwaysClamp );
    attachDragTooltip();
    return changed;
}

bool dragOrEditInt( const char* label, int* v, float speed, int min, int max, const char* fmt ) {
    if ( speed == 0.f ) speed = (float)std::max( std::abs( *v ), 1 ) * 0.01f;
    speed *= dragSensitivityScale();
    const int lo = ( min == max ) ? std::numeric_limits<int>::min() : min;
    const int hi = ( min == max ) ? std::numeric_limits<int>::max() : max;
    const bool changed = ImGui::DragInt( label, v, speed, lo, hi, fmt,
                                         ImGuiSliderFlags_AlwaysClamp );
    attachDragTooltip();
    return changed;
}

bool tableFloatRow( const char* label, const char* id, float& v, const char* fmt ) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex( 0 );
    ImGui::TextUnformatted( label );
    ImGui::TableSetColumnIndex( 1 );
    ImGui::SetNextItemWidth( -1.f );
    return dragOrEditFloat( id, &v, 0.f, 0.f, 0.f, fmt );
}

bool tableIntRow( const char* label, const char* id, int& v ) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex( 0 );
    ImGui::TextUnformatted( label );
    ImGui::TableSetColumnIndex( 1 );
    ImGui::SetNextItemWidth( -1.f );
    return dragOrEditInt( id, &v, 0.f, 0, 0 );
}

bool tableComboRow( const char* label, const char* id, const char* const* items,
                    int count, int& idx ) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex( 0 );
    ImGui::TextUnformatted( label );
    ImGui::TableSetColumnIndex( 1 );
    ImGui::SetNextItemWidth( -1.f );
    return ImGui::Combo( id, &idx, items, count );
}

bool tableRadioRow( const char* label, const char* id, const char* const* names,
                    int count, int& idx, unsigned disabled_mask ) {
    (void)id; // radio buttons derive their ids from their text labels
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex( 0 );
    ImGui::TextUnformatted( label );
    ImGui::TableSetColumnIndex( 1 );
    return radioRow( names, count, idx, disabled_mask );
}

std::string exportDir( const PHOENIX::SystemParameters& sys, ExportKind kind ) {
    return sys.filehandler.exportDir( kind );
}

namespace {

// Replace every byte that is not a legal Windows filename guard with '_'.
// stripImGuiId() runs first so the "##id" suffix cannot leak into the name.
std::string sanitiseFileComponent( const std::string& s ) {
    std::string out = stripImGuiId( s );
    for ( char& c : out ) {
        const bool ok = ( c >= 'a' && c <= 'z' ) || ( c >= 'A' && c <= 'Z' ) ||
                        ( c >= '0' && c <= '9' ) || c == '+' || c == '.' || c == '_' || c == '-';
        if ( !ok ) c = '_';
    }
    return out;
}

} // namespace

std::string exportFileName( const std::string& window, const std::string& matrix,
                            double t, const char* kind, const char* ext ) {
    std::string fname = sanitiseFileComponent( window );
    if ( !matrix.empty() ) {
        fname += "_";
        fname += sanitiseFileComponent( matrix );
    }
    char tbuf[32];
    std::snprintf( tbuf, sizeof( tbuf ), "%.1f", t );
    fname += "_t";
    fname += tbuf;
    fname += "_";
    fname += ( kind && kind[0] ) ? kind : "out";
    fname += ".";
    fname += ( ext && ext[0] ) ? ext : "dat";
    return fname;
}

std::string uniqueExportPath( const std::string& dir, const std::string& fname ) {
    const std::string stem = fname.substr( 0, fname.rfind( '.' ) );
    const std::string ext  = fname.substr( fname.rfind( '.' ) );
    std::string candidate  = dir + "/" + fname;
    for ( int i = 2; std::filesystem::exists( candidate ); ++i )
        candidate = dir + "/" + stem + "_" + std::to_string( i ) + ext;
    return candidate;
}

void exportStatusLine( std::string& msg, float& age ) {
    if ( msg.empty() ) return;
    age += ImGui::GetIO().DeltaTime;
    if ( age >= 5.f ) {
        msg.clear();
        return;
    }
    ImGui::TextDisabled( "%s", msg.c_str() );
}

namespace {

// RFC-4180 field escaping: quote only when the field contains a separator,
// quote, newline or carriage return; embedded quotes are doubled.
std::string csvField( const std::string& s ) {
    const bool quote = s.find_first_of( ",\"\n\r" ) != std::string::npos;
    if ( !quote ) return s;
    std::string out;
    out.reserve( s.size() + 2 );
    out += '"';
    for ( char c : s ) {
        if ( c == '"' ) out += '"';
        out += c;
    }
    out += '"';
    return out;
}

} // namespace

bool writeCsvFile( const std::string& path,
                   const std::vector<std::string>& header,
                   const std::vector<std::vector<std::string>>& rows ) {
    std::ofstream f( path, std::ios::out );
    if ( !f.is_open() ) return false;

    auto writeRow = [&]( const std::vector<std::string>& cells ) {
        for ( size_t k = 0; k < cells.size(); ++k ) {
            if ( k ) f << ',';
            f << csvField( cells[k] );
        }
        f << '\n';
    };
    if ( !header.empty() ) writeRow( header );
    for ( const auto& row : rows ) writeRow( row );

    return f.good();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
