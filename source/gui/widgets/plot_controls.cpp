/**
 * @file plot_controls.cpp
 * @brief Shared plot controls, the drag-or-edit primitives and the file-export helpers.
 */

#ifdef SFML_RENDER

#include "analysis/csv.hpp"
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
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "imgui.h"
#include "imgui_internal.h"
#include "implot.h"

#include "system/system_parameters.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/drag_step.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr int kMinHistoryWindow  = 10; ///< Lower clamps for the history buffer controls; there is no upper ceiling. Shared by historyWindowRow() (window and capacity) and bufferCapRow() (capacity only), so a capacity edited outside a display-window row gets the same floor.
constexpr int kMinMaxDiv2        = 16; ///< floor for the ÷2 button

constexpr float kComponentPadX = 6.f; ///< Horizontal text padding of a component segment in pixels.

constexpr float kDragSnapPx = 40.f; ///< Mouse travel per Ctrl (multiples) or Alt (decades) snap step, in design pixels.

/**
 * @brief Usage tooltip attached to every dragOrEdit* widget.
 */
void attachDragTooltip() {
    attachTooltip( "drag to change \xc2\xb7 Shift fine \xc2\xb7 Ctrl multiples \xc2\xb7 Alt \xc3\x97" "10 steps \xc2\xb7 "
                   "Esc cancels \xc2\xb7 double-click to edit" );
}

/**
 * @brief The drag in progress: which field, and its value at the press.
 * Only one item can be active at a time, so one record serves every dragOrEdit* field.
 */
struct DragSession {
    ImGuiID id              = 0;   ///< Field being dragged; 0 when none was started.
    double  v0              = 0.0; ///< Value at the press, restored exactly by Escape.
    ImGuiID cancelled_id    = 0;   ///< Field whose drag Escape cancelled last.
    int     cancelled_frame = -1;  ///< ImGui frame count of that cancel.
};

/**
 * @brief The process-wide drag record.
 * @return [DragSession&] Function-local static record.
 */
DragSession& dragSession() {
    static DragSession s_session;
    return s_session;
}

/**
 * @brief Shared drag-or-edit field for float, double and int.
 *
 * ImGui::DragScalar draws the field and handles click or double-click to type (clamped to the bounds),
 * but is told the value is read-only, so it never accumulates mouse deltas itself. Instead the value at
 * the press is remembered, and while the drag runs the value is set to dragValue() of that press value,
 * the horizontal travel from the press point and the modifiers held this frame (Shift fine, Ctrl
 * multiples, Alt decades, 40 design pixels per snap step), before the field is drawn. Escape owns the key
 * while the drag runs, restores the press value exactly and ends the drag; the field then returns true
 * when that differs from the value it was given, so a caller that applied the drag live applies the
 * restore too.
 * @tparam T Value type: float, double or int.
 * @param[in] label [const char*] Field label, optionally with a "##id" suffix.
 * @param[in] type [ImGuiDataType] ImGui data type matching @p T.
 * @param[in,out] v [T*] Edited value.
 * @param[in] fallback [float] Step used when the press value is zero; zero selects 0.01.
 * @param[in] lo [const T*] Lower bound, or nullptr when unbounded.
 * @param[in] hi [const T*] Upper bound, or nullptr when unbounded.
 * @param[in] fmt [const char*] printf-style display format.
 * @return [bool] True when the value changed this frame.
 */
template <class T>
bool dragField( const char* label, ImGuiDataType type, T* v, float fallback, const T* lo, const T* hi,
                const char* fmt ) {
    constexpr bool integer = std::is_integral_v<T>;
    ImGuiContext&  g       = *ImGui::GetCurrentContext();
    const ImGuiID  id      = ImGui::GetID( label );
    DragSession&   s       = dragSession();
    const T        entry   = *v;

    bool dragging  = s.id == id && g.ActiveId == id && !ImGui::TempInputIsActive( id );
    bool cancelled = false;
    if ( dragging && ImGui::IsKeyPressed( ImGuiKey_Escape, ImGuiInputFlags_None, id ) ) {
        *v = (T)s.v0;
        ImGui::ClearActiveID();
        s.id              = 0;
        s.cancelled_id    = id;
        s.cancelled_frame = ImGui::GetFrameCount();
        dragging  = false;
        cancelled = true;
    } else if ( dragging && ImGui::IsMouseDragPastThreshold( ImGuiMouseButton_Left, g.IO.MouseDragThreshold * 0.5f ) ) {
        const DragModifiers mods{ g.IO.KeyShift, g.IO.KeyCtrl, g.IO.KeyAlt };
        const double        dx = g.IO.MousePos.x - g.IO.MouseClickedPos[ImGuiMouseButton_Left].x;
        *v = (T)dragValue( s.v0, dx, fallback, integer, mods, Layout::px( kDragSnapPx ),
                           lo ? (double)*lo : (double)std::numeric_limits<T>::lowest(),
                           hi ? (double)*hi : (double)std::numeric_limits<T>::max() );
    }

    const bool typed = ImGui::DragScalar( label, type, v, 0.f, lo, hi, fmt,
                                          ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_ReadOnly );
    if ( ImGui::IsItemActivated() && !ImGui::TempInputIsActive( id ) ) s = { id, (double)*v };
    if ( g.ActiveId == id && !ImGui::TempInputIsActive( id ) ) ImGui::SetKeyOwner( ImGuiKey_Escape, id );
    const bool dragged = dragging && *v != entry;
    if ( dragged ) ImGui::MarkItemEdited( id );
    attachDragTooltip();
    return typed || dragged || ( cancelled && *v != entry );
}

}

bool autoscaleButtons( const char* id, AxisFollow& f ) {
    const SegmentItem items[] = { { "Auto X", Theme::accent() }, { "Auto Y", Theme::accent() } };
    unsigned          mask    = ( f.x ? 1u : 0u ) | ( f.y ? 2u : 0u );
    const bool        changed = segmentedMulti( id, items, 2, mask );
    if ( changed ) {
        f.x = ( mask & 1u ) != 0;
        f.y = ( mask & 2u ) != 0;
    }
    attachTooltip( "Auto-fit each axis to the newest data" );
    return changed;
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
        if ( ImGui::IsMouseDoubleClicked( ImGuiMouseButton_Left ) && ImPlot::IsPlotHovered() )
            f.x = f.y = true;
        return;
    }
    const bool hx = ImPlot::IsAxisHovered( ImAxis_X1 );
    const bool hy = ImPlot::IsAxisHovered( ImAxis_Y1 );
    if ( hx && !hy )        f.x = false;
    else if ( hy && !hx )   f.y = false;
    else if ( ImPlot::IsPlotHovered() ) f.x = f.y = false;
}

bool scaleControlsRow( const char* id, const ColormapStore& colormaps, ScaleControls& s,
                       unsigned show_mask ) {
    bool changed = false;
    bool first   = true;
    ImGui::PushID( id );

    if ( show_mask & ScaleShowLog ) {
        changed |= toggleChip( "Log##log", s.log, Theme::accent() );
        attachTooltip( "Display values on a log10 scale" );
        first = false;
    }

    if ( show_mask & ScaleShowFixRange ) {
        if ( !first ) ImGui::SameLine();
        changed |= toggleChip( "Fix range##fr", s.fix_range, Theme::accent() );
        attachTooltip( "Lock the scale to a fixed min/max instead of auto-fitting" );
        first = false;
        if ( s.fix_range ) {
            ImGui::SameLine();
            changed |= inlineFloat( "min", "##min", &s.vmin, Layout::fieldSm(), "%.3e" );
            ImGui::SameLine();
            changed |= inlineFloat( "max", "##max", &s.vmax, Layout::fieldSm(), "%.3e" );
        }
    }

    if ( show_mask & ScaleShowColormap ) {
        if ( !first ) ImGui::SameLine();
        ImGui::SetNextItemWidth( Layout::fieldSm() );
        changed |= colormaps.combo( "##cmap", s.colormap );
    }

    ImGui::PopID();
    return changed;
}

bool bufferCapRow( int& cap ) {
    cap = std::max( cap, kMinHistoryWindow );
    const int kMaxCapacity = std::numeric_limits<int>::max();

    bool changed = false;

    ImGui::TextUnformatted( "Max" );
    attachTooltip( "Retained-buffer capacity per tracked series.\n"
                   "When full the OLDEST entry is dropped (FIFO) - memory is the only practical bound." );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( Layout::fieldXs() );
    changed |= dragOrEditInt( "##max", &cap, 0.f, kMinHistoryWindow, kMaxCapacity );

    ImGui::SameLine();
    {
        ScopedDisabled lock( cap >= kMaxCapacity );
        if ( ghostButton( "\xc3\x97" "2##dbl" ) )
            cap = ( cap > kMaxCapacity / 2 ) ? kMaxCapacity : cap * 2;
    }
    attachTooltip( "Double the buffer capacity" );

    ImGui::SameLine();
    {
        ScopedDisabled lock( cap <= kMinMaxDiv2 );
        if ( ghostButton( "\xc3\xb7" "2##hlf" ) ) cap = std::max( cap / 2, kMinMaxDiv2 );
    }
    attachTooltip( "Halve the buffer capacity" );

    return changed;
}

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

bool historyWindowRow( const char* id, HistoryWindowControl& h, float slider_width ) {
    h.max    = std::max( h.max, kMinHistoryWindow );
    h.window = std::clamp( h.window, kMinHistoryWindow, h.max );

    bool changed = false;
    ImGui::PushID( id );

    char wlabel[32];
    if ( h.window >= h.max ) std::snprintf( wlabel, sizeof( wlabel ), "Window: All" );
    else                     std::snprintf( wlabel, sizeof( wlabel ), "Window: %d", h.window );
    ImGui::SetNextItemWidth( slider_width != 0.f ? slider_width : Layout::fieldXl() );
    changed |= ImGui::SliderInt( "##win", &h.window, kMinHistoryWindow, h.max, wlabel );
    attachTooltip( "Samples shown in the plot and used for the FFT" );

    const int old_max = h.max;

    const ImGuiStyle& st    = ImGui::GetStyle();
    const float       cap_w = ImGui::CalcTextSize( "Max" ).x + Layout::fieldXs() +
                              2.f * ( ImGui::CalcTextSize( "×" "2" ).x + 2.f * st.FramePadding.x ) + 4.f * st.ItemSpacing.x;
    const float       right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
    if ( ImGui::GetItemRectMax().x + st.ItemSpacing.x + cap_w <= right ) ImGui::SameLine();
    changed |= bufferCapRow( h.max );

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

    changed |= toggleChip( "Every frame##evfr", c.every_frame, Theme::accent() );
    attachTooltip( "Recomputes the transform on every rendered frame \xe2\x80\x94 "
                   "accurate but costly on large windows." );

    ImGui::SameLine();
    if ( inlineFloat( "Recompute", "##ivl", &c.interval_s, Layout::fieldMd(), "%.2fs" ) )
        changed = true;
    c.interval_s = std::clamp( c.interval_s, 0.05f, 10.0f );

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
        { "|z|",          { 1.00f, 1.00f, 1.00f, 1.f } },
        { "|z|\xc2\xb2",  { 0.75f, 0.75f, 0.75f, 1.f } },
        { "Re",           { 0.30f, 1.00f, 0.30f, 1.f } },
        { "Im",           { 1.00f, 0.50f, 0.10f, 1.f } },
        { "arg",          { 0.40f, 0.80f, 1.00f, 1.f } },
        { "z",            { 1.00f, 0.80f, 0.20f, 1.f } },
    };
    return s_comps;
}

/**
 * @brief Multi-select segmented bar whose entries carry the standard curve colours.
 * Bit order is preserved: item @p i is bit (1 << @p i), and disallowed entries are hidden by passing
 * @p allowed_mask through, so the mask keeps the meaning documented for CompBits.
 * @param[in] id [const char*] ImGui id of the bar; must be unique within the window.
 * @param[in,out] mask [unsigned&] Selected components, one bit per entry; updated on a click.
 * @param[in] allowed_mask [unsigned] Bits of the components the bar offers; the others are hidden.
 * @return [bool] true when `mask` changed this frame.
 */
bool componentSegmentedRow( const char* id, unsigned& mask, unsigned allowed_mask ) {
    const auto comps = standardComponents();
    std::vector<SegmentItem> items;
    items.reserve( comps.size() );
    for ( int i = 0; i < (int)comps.size(); ++i )
        items.push_back( SegmentItem{ comps[i].suffix, comps[i].col } );
    return segmentedMulti( id, items.data(), (int)items.size(), mask, allowed_mask, kComponentPadX );
}

bool componentToggleRow( const char* id, unsigned& mask, unsigned allowed_mask, const char* prefix ) {
    if ( prefix && prefix[0] ) {
        ImGui::TextDisabled( "%s", prefix );
        ImGui::SameLine();
    }
    const bool changed = componentSegmentedRow( id, mask, allowed_mask );
    attachTooltip( "Toggle which components the plot draws" );
    return changed;
}

float componentToggleRowWidth( unsigned allowed_mask ) {
    const auto comps = standardComponents();
    float      w     = 0.f;
    for ( int i = 0; i < (int)comps.size(); ++i )
        if ( allowed_mask & ( 1u << i ) ) w += ImGui::CalcTextSize( comps[i].suffix ).x + kComponentPadX * 2.f;
    return w;
}

namespace {

/**
 * @brief Last measured outer width of each toolbar group, keyed by its window-scoped id.
 * Measuring the group after it is drawn lets the next row wrap before it overflows; a caption-width
 * guess was far smaller than a group's real width and so wrapped too late.
 * @return [std::unordered_map<ImGuiID, float>&] Function-local static map.
 */
std::unordered_map<ImGuiID, float>& toolbarGroupWidths() {
    static std::unordered_map<ImGuiID, float> s_widths;
    return s_widths;
}

/**
 * @brief Ids pushed by beginToolbarGroup() and popped by endToolbarGroup(), strictly nested.
 * @return [std::vector<ImGuiID>&] Function-local static stack.
 */
std::vector<ImGuiID>& toolbarGroupStack() {
    static std::vector<ImGuiID> s_stack;
    return s_stack;
}

/**
 * @brief Screen-space layout state for a row of multi-line toolbar groups.
 * ImGui's line-based SameLine() resolves to a multi-line group's LAST line, so every group after a
 * separator would drift one line lower; these fields place each group explicitly instead.
 */
struct ToolbarRowState {
    float row_top_y    = 0.0f;  ///< screen Y of the current row's caption top
    float row_bottom_y = 0.0f;  ///< screen Y of the deepest group bottom so far
    float last_right_x = 0.0f;  ///< screen X of the last placed group's right edge
    bool  placed       = false; ///< true when a separator already positioned the group
};

/**
 * @brief The layout state of the toolbar row currently being built.
 * @return [ToolbarRowState&] Function-local static row state.
 */
ToolbarRowState& toolbarRow() {
    static ToolbarRowState s_state;
    return s_state;
}

/**
 * @brief First-frame width estimate, used until a group has been measured once.
 * Deliberately generous (caption plus a couple of controls), so an unmeasured group errs toward
 * wrapping early rather than clipping.
 * @param[in] label [const char*] Group caption.
 * @return [float] Caption width plus 120 pixels.
 */
float toolbarGroupEstimate( const char* label ) {
    return ImGui::CalcTextSize( label ? label : "" ).x + 120.f;
}

/**
 * @brief Measured width of a group, or the fallback estimate before it has been drawn.
 * @param[in] label [const char*] Group caption, used for the fallback estimate.
 * @param[in] key [ImGuiID] Window-scoped id the group's width was recorded under.
 * @return [float] Group width in pixels.
 */
float toolbarGroupWidth( const char* label, ImGuiID key ) {
    auto& widths = toolbarGroupWidths();
    auto  it     = widths.find( key );
    return ( it != widths.end() ) ? it->second : toolbarGroupEstimate( label );
}

}

void beginToolbarGroup( const char* label ) {
    ToolbarRowState& row = toolbarRow();
    if ( !row.placed )
        row.row_top_y = ImGui::GetCursorScreenPos().y;
    row.placed = false;

    toolbarGroupStack().push_back( ImGui::GetID( label ? label : "" ) );
    ImGui::BeginGroup();
    if ( label && label[0] ) {
        const ImVec2 base = ImGui::GetCursorPos();
        ImGui::TextDisabled( "%s", label );
        ImGui::SetCursorPos( ImVec2( base.x, base.y + ImGui::GetTextLineHeightWithSpacing() ) );
    }
}

void endToolbarGroup() {
    ImGui::EndGroup();
    ToolbarRowState& row = toolbarRow();
    if ( !toolbarGroupStack().empty() ) {
        const ImGuiID key = toolbarGroupStack().back();
        toolbarGroupStack().pop_back();
        toolbarGroupWidths()[key] = ImGui::GetItemRectSize().x;
    }
    const ImVec2 group_max = ImGui::GetItemRectMax();
    row.last_right_x = group_max.x;
    row.row_bottom_y = std::max( row.row_bottom_y, group_max.y );
}

bool draggableSplitterV( const char* id, float& pane_h, float min_h, float max_h, bool pane_below ) {
    const float thickness = 6.f;
    ImGui::InvisibleButton( id ? id : "##vsplit",
                            ImVec2( std::max( 1.f, ImGui::GetContentRegionAvail().x ), thickness ) );
    const bool active = ImGui::IsItemActive();
    if ( ImGui::IsItemHovered() || active ) ImGui::SetMouseCursor( ImGuiMouseCursor_ResizeNS );
    if ( active ) pane_h += ( pane_below ? -1.f : 1.f ) * ImGui::GetIO().MouseDelta.y;
    if ( max_h > min_h ) pane_h = std::clamp( pane_h, min_h, max_h );
    else                 pane_h = std::max( pane_h, min_h );

    const ImVec2 p   = ImGui::GetItemRectMin();
    const ImVec2 q   = ImGui::GetItemRectMax();
    const float  y   = 0.5f * ( p.y + q.y );
    const ImU32  col = ImGui::GetColorU32( active ? Theme::text()
                                           : ImGui::IsItemHovered() ? Theme::withAlpha( Theme::text(), 0.75f )
                                                                    : Theme::withAlpha( Theme::textDim(), 0.7f ) );
    ImGui::GetWindowDrawList()->AddLine( ImVec2( p.x, y ), ImVec2( q.x, y ), col, active ? 2.f : 1.f );
    return active;
}

void toolbarSeparator( const char* next_label ) {
    ToolbarRowState& row = toolbarRow();
    const float      spacing = ImGui::GetStyle().ItemSpacing.x;

    const float line_start_x = ImGui::GetCursorScreenPos().x;
    const float avail_right  = ImGui::GetContentRegionAvail().x - ( row.last_right_x - line_start_x );

    if ( next_label ) {
        const ImGuiID key = ImGui::GetID( next_label );
        const float   w   = toolbarGroupWidth( next_label, key );
        if ( avail_right < w + spacing ) {
            row.row_bottom_y = 0.0f;
            row.placed       = false;
            return;
        }
    }

    const float sep_x      = row.last_right_x + spacing;
    const float row_bottom = std::max( row.row_bottom_y, row.row_top_y );
    ImGui::GetWindowDrawList()->AddLine( ImVec2( sep_x, row.row_top_y ),
                                         ImVec2( sep_x, row_bottom ),
                                         ImGui::GetColorU32( ImGuiCol_Separator ) );
    ImGui::SetCursorScreenPos( ImVec2( sep_x + 1.0f + spacing, row.row_top_y ) );
    row.placed = true;
}

bool dragCancelled() {
    const DragSession& s = dragSession();
    return s.cancelled_frame == ImGui::GetFrameCount() && s.cancelled_id == ImGui::GetItemID();
}

bool dragOrEditFloat( const char* label, float* v, float speed, float min, float max,
                      const char* fmt ) {
    const bool bounded = min < max;
    return dragField<float>( label, ImGuiDataType_Float, v, speed, bounded ? &min : nullptr,
                             bounded ? &max : nullptr, fmt );
}

bool dragOrEditDouble( const char* label, double* v, float speed, double min, double max,
                       const char* fmt ) {
    const bool bounded = min < max;
    return dragField<double>( label, ImGuiDataType_Double, v, speed, bounded ? &min : nullptr,
                              bounded ? &max : nullptr, fmt );
}

bool dragOrEditInt( const char* label, int* v, float speed, int min, int max, const char* fmt ) {
    const bool bounded = min < max;
    return dragField<int>( label, ImGuiDataType_S32, v, speed, bounded ? &min : nullptr,
                           bounded ? &max : nullptr, fmt );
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
    (void)id;
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex( 0 );
    ImGui::TextUnformatted( label );
    ImGui::TableSetColumnIndex( 1 );
    return radioRow( names, count, idx, disabled_mask );
}

std::string exportDir( const PHOENIX::SystemParameters& sys, ExportKind kind ) {
    return sys.filehandler.exportDir( kind );
}

std::string exportFileName( const std::string& window, const std::string& matrix,
                            double t, const char* kind, const char* ext ) {
    std::string fname = Analysis::sanitiseFileComponent( window );
    if ( !matrix.empty() ) {
        fname += "_";
        fname += Analysis::sanitiseFileComponent( matrix );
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

void ExportStatus::draw() {
    if ( message.empty() ) return;
    age += ImGui::GetIO().DeltaTime;
    if ( age >= 5.f ) {
        message.clear();
        return;
    }
    ImGui::TextDisabled( "%s", message.c_str() );
}

}

#endif
