/**
 * @file shortcuts_window.cpp
 * @brief The Keyboard Shortcuts cheat-sheet window.
 */

#ifdef SFML_RENDER

#include "gui/windows/shortcuts_window.hpp"

#include <iterator>

#include "imgui.h"
#include "gui/core/shortcuts.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/layout_widgets.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief One mouse gesture row of the cheat-sheet.
 */
struct GestureInfo {
    const char* gesture;     ///< the gesture, e.g. "Right-click a 2D image view".
    const char* description; ///< what it does.
};

constexpr GestureInfo kGestures[] = {
    { "Right-click a 2D image view", "Start tracking the point under the cursor" },
    { "Right-click a kymograph plot", "Track a line cut (in Line Cut mode)" },
    { "Drag a window tab", "Dock the window next to another, or float it" },
    { "Pop-out button on a tab", "Move the window into its own OS window" },
}; ///< Mouse gestures that have no menu entry.

template <typename Row>
/**
 * @brief Draws a two-column table of label and description rows.
 * @tparam Row Callable invoked as `row( int i, const char*& first, const char*& second )`, filling the two texts of row `i`.
 * @param[in] id [const char*] ImGui id of the table.
 * @param[in] head [const char*] Header of the first column.
 * @param[in] count [int] Number of rows.
 * @param[in] row [Row&&] Row filler.
 */
void rowsTable( const char* id, const char* head, int count, Row&& row ) {
    if ( !beginDataTable( id, { { head, ImGuiTableColumnFlags_WidthStretch, 1.f },
                                { "Action", ImGuiTableColumnFlags_WidthStretch, 2.f } } ) )
        return;
    for ( int i = 0; i < count; ++i ) {
        const char *a = "", *b = "";
        row( i, a, b );
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted( a );
        ImGui::TableNextColumn();
        ImGui::TextUnformatted( b );
    }
    endDataTable();
}

}

void ShortcutsWindow::render( GuiContext& ctx ) {
    if ( !open ) return;
    beginWindow( ctx, "Keyboard Shortcuts##keys", &open, 0, WindowSize::Medium );

    sectionHeader( "Keys" );
    rowsTable( "##keys_tbl", "Key", (int)std::size( kShortcuts ), []( int i, const char*& a, const char*& b ) {
        a = kShortcuts[i].label;
        b = kShortcuts[i].description;
    } );
    ImGui::TextDisabled( "Keys are ignored while a text field has focus." );

    sectionHeader( "Mouse" );
    rowsTable( "##mouse_tbl", "Gesture", (int)std::size( kGestures ), []( int i, const char*& a, const char*& b ) {
        a = kGestures[i].gesture;
        b = kGestures[i].description;
    } );

    endWindow();
}

}

#endif
