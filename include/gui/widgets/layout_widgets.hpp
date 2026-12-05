#pragma once

#ifdef SFML_RENDER

/**
 * @file layout_widgets.hpp
 * @brief Window-level building blocks: section headers, empty states, the compact toolbar, data tables and status banners.
 *
 * These are the shared pieces every window is assembled from, so headings, empty states and toolbars look and behave the same
 * everywhere. Sizes come from layout_tokens.hpp and colours from theme_palette.hpp.
 */

#include <functional>
#include <initializer_list>

#include "imgui.h"

namespace PHOENIX::Gui {

/**
 * @brief Section heading: a labelled rule with the standard spacing above it.
 * The one heading style of the GUI; windows must not draw ad hoc labels or bare separators as headings.
 * @param[in] label [const char*] Heading text.
 */
void sectionHeader( const char* label );

/**
 * @brief Standard empty state: a dimmed icon and a sentence, with an optional primary action.
 * The sentence says what is missing and what to do about it ("No tracked points yet. Right-click a matrix view to add one.").
 * @param[in] icon [const char*] ICON_* glyph shown in front of the sentence.
 * @param[in] message [const char*] The sentence.
 * @param[in] action_label [const char*] Label of the primary action button, or null for none.
 * @param[in] action_tooltip [const char*] Tooltip of the action button, or null for none.
 * @return [bool] True on the frame the action button was clicked.
 */
bool emptyState( const char* icon, const char* message, const char* action_label = nullptr,
                 const char* action_tooltip = nullptr );

/**
 * @brief Which end of the toolbar an item sits at.
 */
enum class ToolbarSide {
    Left,  ///< Primary actions, packed from the left edge.
    Right, ///< Export and settings, packed from the right edge; submitted after every left item.
};

/**
 * @brief Starts the compact window toolbar: one row of frame-height buttons.
 * Submit all Left items first, then the Right items, then call windowToolbarEnd(). When the Right
 * items do not fit beside the Left ones they move to a second row instead of overlapping them.
 */
void windowToolbarBegin();

/**
 * @brief Toolbar button with an icon and a short label.
 * @param[in] icon [const char*] ICON_* glyph.
 * @param[in] label [const char*] Short label, optionally with a `##id` suffix.
 * @param[in] tooltip [const char*] Hover text, or null.
 * @param[in] side [ToolbarSide] Left or right end of the row.
 * @param[in] active [bool] Draws the button highlighted (a toggled-on tool).
 * @return [bool] True when clicked.
 */
bool toolbarButton( const char* icon, const char* label, const char* tooltip = nullptr,
                    ToolbarSide side = ToolbarSide::Left, bool active = false );

/**
 * @brief Dimmed read-only text in the toolbar row (a status readout).
 * @param[in] text [const char*] Text to show.
 * @param[in] side [ToolbarSide] Left or right end of the row.
 */
void toolbarLabel( const char* text, ToolbarSide side = ToolbarSide::Right );

/**
 * @brief Toolbar button that opens a popover holding a group of settings.
 * Inside an editor window the popover becomes a section of the editor's settings sidebar instead (see addSidebarSection()).
 * @param[in] name [const char*] Unique name within the window; scopes the popup id.
 * @param[in] icon [const char*] ICON_* glyph.
 * @param[in] label [const char*] Short label shown on the button.
 * @param[in] body [const std::function<void()>&] Draws the popover content; called only while it is open.
 * @param[in] side [ToolbarSide] Left or right end of the row.
 * @param[in] tooltip [const char*] Hover text, or null.
 */
void toolbarPopover( const char* name, const char* icon, const char* label, const std::function<void()>& body,
                     ToolbarSide side = ToolbarSide::Left, const char* tooltip = nullptr );

/**
 * @brief Ends the toolbar row and draws the rule under it; an editor window whose row stayed empty draws nothing.
 */
void windowToolbarEnd();

/**
 * @brief Column of a data table.
 */
struct TableColumn {
    const char*           label;                                        ///< Header text; "" for an unlabelled column.
    ImGuiTableColumnFlags flags = ImGuiTableColumnFlags_WidthStretch;   ///< Sizing policy.
    float                 width = 0.f;                                  ///< Fixed width in design pixels (scaled), or the stretch weight.
};

/**
 * @brief Begins a bordered, row-shaded data table and declares its columns and header row.
 * A table with ScrollY keeps its header row frozen. Rows use the compact Layout::tableCellPadY().
 * @param[in] id [const char*] ImGui id of the table.
 * @param[in] columns [std::initializer_list<TableColumn>] Column declarations, in order.
 * @param[in] extra_flags [ImGuiTableFlags] Flags added to the standard set (for example ScrollY or Resizable).
 * @param[in] size [const ImVec2&] Outer size as in ImGui::BeginTable.
 * @return [bool] True when the table is visible; endDataTable() is required only then.
 */
bool beginDataTable( const char* id, std::initializer_list<TableColumn> columns, ImGuiTableFlags extra_flags = 0,
                     const ImVec2& size = ImVec2( 0.f, 0.f ) );

/**
 * @brief Ends a table begun by beginDataTable().
 */
void endDataTable();

/**
 * @brief Severity of a status banner.
 */
enum class BannerLevel { Info, Warning, Error };

/**
 * @brief Persistent banner pinned to the top of the main window, below the menu bar.
 * A viewport side bar: it reserves a strip of the main viewport, so the dockspace shrinks instead of
 * windows being overlapped. Call once per frame after the menu bar while the condition holds; it cannot be
 * dismissed. The strip height follows the wrapped message and takes effect on the next frame.
 * @param[in] level [BannerLevel] Severity, which selects the colour and icon.
 * @param[in] title [const char*] Bold first line.
 * @param[in] message [const char*] Wrapped detail text.
 * @param[in] action_label [const char*] Label of the action button, or null for none.
 * @return [bool] True on the frame the action button was clicked.
 */
bool statusBanner( BannerLevel level, const char* title, const char* message, const char* action_label = nullptr );

}

#endif
