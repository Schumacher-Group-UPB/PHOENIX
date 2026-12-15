#pragma once

#ifdef SFML_RENDER

/**
 * @file kit.hpp
 * @brief The widget kit of the GUI: collapsible section cards, property rows, number and paired fields,
 *        choices, buttons, lists, callouts and rich tooltips, all in one visual language.
 *
 * Every builder here draws with Theme:: colours and Layout:: tokens only, so the look follows the active
 * theme and the UI scale. Older helpers (collapsibleSection, ghostButton, accentButton, dangerButton,
 * switchControl, segmentedSingle, emptyState) forward to or share the styling of these builders. The
 * Developer window's "Widgets" tab shows every element in every state.
 */

#include <functional>
#include <string>

#include "imgui.h"

namespace PHOENIX::Gui {

/**
 * @brief State of a property row.
 */
enum class RowState {
    Normal,   ///< Editable.
    Staged,   ///< Edited, waiting for Apply: warning ring around the value and a dot in the decorator slot.
    Locked,   ///< Cannot change now (for example launch-only while running): dimmed, lock in the decorator slot.
    Disabled, ///< Not applicable (for example needs another system): dimmed, ban glyph in the decorator slot.
};

/**
 * @brief Options of a property row.
 */
struct RowOpts {
    const char* unit = nullptr;            ///< Unit text in the unit column, or nullptr.
    RowState    state = RowState::Normal;  ///< Row state; drives dimming, decorator and tooltip line.
    const char* desc  = nullptr;           ///< Description line of the row tooltip, or nullptr.
    const char* why   = nullptr;           ///< "Why disabled / how to enable" line of the tooltip; defaulted for Staged and Locked.
    bool        span  = false;             ///< The control spans the value and the unit column (sliders, wide fields).
};

/**
 * @brief Draws the control of a property row; receives the width of its column.
 * Returns true when the value changed.
 */
using RowBody = std::function<bool( float width )>;

/**
 * @brief One property row: label column, value, unit column and decorator slot, with a hairline underneath.
 * A Locked or Disabled row dims its control, draws the lock / ban glyph and explains itself in the tooltip.
 * @param[in] label [const char*] Row label; also pushed as the ImGui id of the row's controls.
 * @param[in] opts [const RowOpts&] Unit, state and tooltip texts.
 * @param[in] control [const RowBody&] Draws the control into the value column.
 * @return [bool] true when the control reported a change.
 */
bool propertyRow( const char* label, const RowOpts& opts, const RowBody& control );

/**
 * @brief RAII scope that switches property rows to the compact metrics of a narrow sidebar
 * (label 100, unit 38, decorator 14, row 44 design px) instead of the Properties column's.
 */
struct CompactRows {
    /**
     * @brief Enters the compact metrics.
     */
    CompactRows();
    /**
     * @brief Restores the previous metrics.
     */
    ~CompactRows();
    /**
     * @brief Not copyable: owns one enter/leave pair.
     */
    CompactRows( const CompactRows& )            = delete;
    /**
     * @brief Not copyable: owns one enter/leave pair.
     */
    CompactRows& operator=( const CompactRows& ) = delete;
};

/**
 * @brief Options of a section.
 */
struct SectionOpts {
    bool        default_open = true;    ///< Open state before the user toggles it.
    const char* badge        = nullptr; ///< Small pill after the title, or nullptr.
    const char* tooltip      = nullptr; ///< Tooltip of the header (for example why the section is greyed), or nullptr.
    bool        greyed       = false;   ///< Title and icon muted: the section does not apply now.
};

/**
 * @brief Begins a collapsible section card: bordered card with chevron, accent icon and bold title.
 * The open state lives in the parent window's state storage under @p id. Call sectionEnd() whether or not the section is open.
 * @param[in] id [const char*] Stable ImGui id of the card.
 * @param[in] icon [const char*] Icon from the Icon:: table, or nullptr for none.
 * @param[in] title [const char*] Section title.
 * @param[in] opts [const SectionOpts&] Initial state, badge and tooltip.
 * @return [bool] true when the body must be drawn.
 */
bool sectionBegin( const char* id, const char* icon, const char* title, const SectionOpts& opts = {} );

/**
 * @brief Ends the card opened by sectionBegin() and adds the gap before the next one.
 */
void sectionEnd();

/**
 * @brief Begins a flat sub-section: small-caps muted title with a hairline above, no card.
 * @param[in] id [const char*] Stable ImGui id.
 * @param[in] icon [const char*] Icon from the Icon:: table, or nullptr for none.
 * @param[in] title [const char*] Title, drawn in capitals.
 * @param[in] default_open [bool] Open state before the user toggles it.
 * @return [bool] true when the body must be drawn. Pair with subSectionEnd().
 */
bool subSectionBegin( const char* id, const char* icon, const char* title, bool default_open = true );

/**
 * @brief Ends a flat sub-section.
 */
void subSectionEnd();

/**
 * @brief Options of a number field.
 */
struct NumberOpts {
    double      min   = 0.0;           ///< Lower bound; the field is unbounded when min >= max.
    double      max   = 0.0;           ///< Upper bound; the field is unbounded when min >= max.
    float       speed = 0.f;           ///< Per-pixel drag step and arrow step used only while the value is zero (otherwise both are 1 % of the value); 0 selects 0.01.
    const char* fmt   = "%.6g";        ///< printf format of the displayed value.
    std::function<bool( const std::string&, double& )> parse; ///< Optional typed-unit parser; when set the field is a text field whose text is parsed on commit (for example SystemParameters::parseQuantityIn).
};

/**
 * @brief Number field: drag to change, click or double-click to type, bounds clamped, centred text.
 * Dragging follows dragOrEditDouble(): 1 % of the value at the press per pixel, Shift fine, Ctrl multiples,
 * Alt decades, Escape restores the press value. While hovered, arrows at the frame's left and right edges
 * step the value down or up by 1 % of the current value per click (the typed-unit field has them too).
 * @param[in] id [const char*] ImGui id (without visible label).
 * @param[in,out] v [double&] Value.
 * @param[in] width [float] Field width in pixels; 0 keeps the current item width.
 * @param[in] opts [const NumberOpts&] Bounds, speed, format and optional typed-unit parser.
 * @return [bool] true when the value changed.
 */
bool numberField( const char* id, double& v, float width, const NumberOpts& opts = {} );

/**
 * @brief Integer number field with the same behaviour as numberField() (drag, Escape, hover arrows); the
 * arrows step by 1 and the drag moves at least 0.05 per pixel.
 * @param[in] id [const char*] ImGui id.
 * @param[in,out] v [int&] Value.
 * @param[in] width [float] Field width in pixels.
 * @param[in] min [int] Lower bound; the field is unbounded when min >= max.
 * @param[in] max [int] Upper bound; the field is unbounded when min >= max.
 * @return [bool] true when the value changed.
 */
bool intField( const char* id, int& v, float width, int min = 0, int max = 0 );

/**
 * @brief Paired X/Y number field with a link toggle between the two; while linked, editing one axis mirrors the other.
 * @param[in] id [const char*] ImGui id.
 * @param[in,out] x [double&] First value.
 * @param[in,out] y [double&] Second value.
 * @param[in,out] linked [bool&] Link state, toggled by the middle button.
 * @param[in] width [float] Total width in pixels.
 * @param[in] opts [const NumberOpts&] Options applied to both fields.
 * @return [bool] true when either value changed.
 */
bool pairField( const char* id, double& x, double& y, bool& linked, float width, const NumberOpts& opts = {} );

/**
 * @brief Opens a dropdown in the kit style: framed field with a chevron instead of the arrow box.
 * Use it wherever a dropdown needs custom items (Selectable rows, disabled entries); call ImGui::EndCombo()
 * when it returns true. choice() builds on it.
 * @param[in] id [const char*] ImGui id.
 * @param[in] preview [const char*] Text of the closed field.
 * @param[in] width [float] Width in pixels; 0 keeps the width set by the caller's SetNextItemWidth, or fits the preview when @p fit_preview.
 * @param[in] fit_preview [bool] Size the field to the preview text when @p width is 0.
 * @return [bool] true when the popup is open.
 */
bool comboBegin( const char* id, const char* preview, float width = 0.f, bool fit_preview = false );

/**
 * @brief Choice of one option: a segmented bar for up to three options, otherwise a dropdown.
 * @param[in] id [const char*] ImGui id.
 * @param[in] options [const char* const*] Option labels.
 * @param[in] count [int] Number of options.
 * @param[in,out] index [int&] Selected option.
 * @param[in] width [float] Width in pixels.
 * @return [bool] true when the selection changed.
 */
bool choice( const char* id, const char* const* options, int count, int& index, float width );

/**
 * @brief Primary button (one per area): accent fill.
 * @param[in] label [const char*] Label, with optional leading icon.
 * @param[in] size [const ImVec2&] Size; zero components auto-size.
 * @return [bool] true when clicked.
 */
bool buttonPrimary( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );

/**
 * @brief Secondary button: neutral fill.
 * @param[in] label [const char*] Label, with optional leading icon.
 * @param[in] size [const ImVec2&] Size; zero components auto-size.
 * @return [bool] true when clicked.
 */
bool buttonSecondary( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );

/**
 * @brief Danger button: soft red fill, light red text.
 * @param[in] label [const char*] Label, with optional leading icon.
 * @param[in] size [const ImVec2&] Size; zero components auto-size.
 * @return [bool] true when clicked.
 */
bool buttonDanger( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );

/**
 * @brief Ghost button: no fill, muted text; fills on hover.
 * @param[in] label [const char*] Label, with optional leading icon.
 * @param[in] size [const ImVec2&] Size; zero components auto-size.
 * @return [bool] true when clicked.
 */
bool buttonGhost( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );

/**
 * @brief Draws an icon glyph centred on its visible outline inside a rectangle.
 * FontAwesome glyphs do not fill their advance width or the line height of the merged UI font,
 * so centring by CalcTextSize() shifts them off-centre; this uses the glyph's ink box instead.
 * Uses the current font and font size.
 * @param[in] dl [ImDrawList*] Draw list to draw into.
 * @param[in] min [const ImVec2&] Top-left corner of the target rectangle (screen space).
 * @param[in] max [const ImVec2&] Bottom-right corner of the target rectangle (screen space).
 * @param[in] icon [const char*] UTF-8 icon from the Icon:: table (first code point is drawn).
 * @param[in] color [ImU32] Glyph colour.
 */
void drawIconCentered( ImDrawList* dl, const ImVec2& min, const ImVec2& max, const char* icon, ImU32 color );

/**
 * @brief Square icon button with a tooltip; the icon is centred on its visible outline.
 * @param[in] id [const char*] ImGui id (also the tooltip fallback when @p tooltip is null).
 * @param[in] icon [const char*] Icon from the Icon:: table.
 * @param[in] tooltip [const char*] Hover text, or nullptr.
 * @param[in] active [bool] Draw as toggled on (accent wash, accent icon).
 * @param[in] ghost [bool] Draw without fill.
 * @return [bool] true when clicked.
 */
bool buttonIcon( const char* id, const char* icon, const char* tooltip = nullptr, bool active = false, bool ghost = false );

/**
 * @brief Draws a small rounded tag (count or status) at the cursor.
 * @param[in] text [const char*] Tag text.
 */
void tagPill( const char* text );

/**
 * @brief Kind of a callout.
 */
enum class CalloutKind { Info, Warning, Success };

/**
 * @brief Full-width callout: tinted rounded box with an icon and wrapped small text.
 * @param[in] kind [CalloutKind] Colour and icon.
 * @param[in] text [const char*] Message.
 */
void callout( CalloutKind kind, const char* text );

/**
 * @brief Tooltip with a bold title, a muted description and an optional "why disabled / how to enable" line.
 * Call it while the item is hovered; also works for disabled items when the caller tests the item rectangle.
 * @param[in] title [const char*] Bold first line.
 * @param[in] desc [const char*] Muted description, or nullptr.
 * @param[in] why [const char*] Warning-coloured explanation line below a divider, or nullptr.
 */
void tooltipRich( const char* title, const char* desc = nullptr, const char* why = nullptr );

/**
 * @brief Content of one list row.
 */
struct ListRow {
    const char* icon     = nullptr; ///< Icon tile glyph, or nullptr.
    const char* title    = "";      ///< Bold first line.
    const char* subtitle = nullptr; ///< Muted second line, or nullptr.
    const char* badge    = nullptr; ///< Pill on the right, or nullptr.
    bool        selected = false;   ///< Draw as the selected row.
    const char* why      = nullptr; ///< Reason shown as the warning line of the row tooltip while hovered (for example why the row is inactive), or nullptr for no tooltip.
    bool*       toggle   = nullptr; ///< When set, a switch at the right edge edits this flag in place; clicks on it do not count as row clicks.
};

/**
 * @brief Begins a list: rounded editor-coloured box that holds listRow() rows.
 * @param[in] id [const char*] ImGui id.
 */
void listBegin( const char* id );

/**
 * @brief One list row: icon tile, title, subtitle, badge, optional switch, selection highlight.
 * @param[in] id [const char*] ImGui id of the row.
 * @param[in] row [const ListRow&] Row content.
 * @return [bool] true when the row body was clicked (not its switch).
 */
bool listRow( const char* id, const ListRow& row );

/**
 * @brief Ends the list box.
 */
void listEnd();

/**
 * @brief Result of the list button bar.
 */
struct ListActions {
    bool add       = false; ///< "+" clicked.
    bool remove    = false; ///< "-" clicked.
    bool duplicate = false; ///< Duplicate clicked.
};

/**
 * @brief The right-aligned "+ / - / duplicate" icon buttons under a list.
 * @param[in] can_remove [bool] false greys the remove and duplicate buttons (nothing selected).
 * @return [ListActions] Which buttons were clicked.
 */
ListActions listButtons( bool can_remove = true );

}

#endif
