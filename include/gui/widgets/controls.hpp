#pragma once

#ifdef SFML_RENDER

/**
 * @file controls.hpp
 * @brief Themed replacements for the checkbox, button and radio patterns every window uses.
 *
 * Colours come from Theme:: only; a change returns true, as in gui_widgets.hpp.
 */

#include "imgui.h"

namespace PHOENIX::Gui {

/**
 * @brief RAII guard around ImGui::BeginDisabled/EndDisabled.
 * @note Replaces the repeated `if ( x ) BeginDisabled() ... EndDisabled()` pairs and
 * keeps them balanced across early returns.
 */
struct ScopedDisabled {
    /**
     * @brief Disables the following ImGui widgets when @p cond is true.
     * @param[in] cond [bool] True to begin a disabled scope; false makes the guard a no-op.
     */
    explicit ScopedDisabled( bool cond ) : on_( cond ) { if ( on_ ) ImGui::BeginDisabled(); }
    /**
     * @brief Ends the disabled scope if one was begun.
     */
    ~ScopedDisabled() { if ( on_ ) ImGui::EndDisabled(); }
    /**
     * @brief Not copyable: the guard owns one balanced BeginDisabled/EndDisabled pair.
     */
    ScopedDisabled( const ScopedDisabled& )            = delete;
    /**
     * @brief Not copyable: the guard owns one balanced BeginDisabled/EndDisabled pair.
     */
    ScopedDisabled& operator=( const ScopedDisabled& ) = delete;

private:
    bool on_; ///< True when BeginDisabled() was called and EndDisabled() is still owed.
};

/**
 * @brief Draws the themed ON/OFF switch and returns true on click.
 * @param[in] id [const char*] ImGui id of the switch.
 * @param[in,out] v [bool&] State toggled on click.
 * @param[in] label [const char*] Optional text drawn right of the switch, or nullptr.
 * @param[in] tooltip [const char*] Optional hover text, or nullptr.
 * @return [bool] True when the state changed this frame.
 * @note @p v already reflects the new state when this returns true. With @p label the
 * switch is drawn first and the text follows, baseline-aligned.
 */
[[nodiscard]] bool switchControl( const char* id, bool& v, const char* label = nullptr,
                                  const char* tooltip = nullptr );

/**
 * @brief Form-row convenience: switch on the left, @p label text to its right.
 * @param[in] label [const char*] Row label.
 * @param[in,out] v [bool&] State toggled on click.
 * @param[in] id [const char*] Optional ImGui id of the switch; derived from @p label when nullptr.
 * @param[in] tooltip [const char*] Optional hover text, or nullptr.
 * @return [bool] True when the state changed this frame.
 */
[[nodiscard]] bool labeledSwitch( const char* label, bool& v, const char* id = nullptr,
                                  const char* tooltip = nullptr );

/**
 * @brief Single on/off pill ("chip"). @p label may carry a "##id" suffix; only the
 * visible part is drawn. @p active_color is the fill when ON. Returns true on click;
 * use attachTooltip() right after for a tooltip.
 * @param[in] label [const char*] Chip text, optionally with a "##id" suffix.
 * @param[in,out] v [bool&] State toggled on click.
 * @param[in] active_color [const ImVec4&] Fill colour when the chip is on.
 * @return [bool] True when the chip was clicked.
 */
[[nodiscard]] bool toggleChip( const char* label, bool& v, const ImVec4& active_color );

/**
 * @brief One entry of a segmented bar. @p label may carry a "##id" suffix.
 * @note The tooltip is per-segment on purpose: attachTooltip() after the bar would only
 * see the last segment's InvisibleButton.
 */
struct SegmentItem {
    const char* label;            ///< display text.
    ImVec4      color;            ///< highlight colour when the segment is active.
    const char* tooltip = nullptr; ///< hover text for this segment (optional).
};

/**
 * @brief Multi-select segmented bar: one rounded container split into @p count
 * segments, any number of which may be active.
 *
 * Active segments are tinted with their own SegmentItem::color, so a component row
 * (|z| Re Im arg) keeps the curve colours. Bits above @p count in @p allowed_mask
 * hide the corresponding segment. Returns true when @p mask changed.
 * @param[in] id [const char*] ImGui id of the bar.
 * @param[in] items [const SegmentItem*] Array of @p count segments.
 * @param[in] count [int] Number of segments.
 * @param[in,out] mask [unsigned&] Bit mask of the active segments (bit i for segment i); updated on click.
 * @param[in] allowed_mask [unsigned] Bit mask of the selectable segments; cleared bits hide the segment.
 * @return [bool] true when @p mask changed.
 */
[[nodiscard]] bool segmentedMulti( const char* id, const SegmentItem* items, int count,
                                   unsigned& mask, unsigned allowed_mask = 0xFFFFFFFFu );

/**
 * @brief Single-select segmented bar (radio): clicking a segment sets @p idx.
 * @param[in] id [const char*] ImGui id of the bar.
 * @param[in] items [const SegmentItem*] Array of @p count segments.
 * @param[in] count [int] Number of segments.
 * @param[in,out] idx [int&] Index of the active segment; updated on click.
 * @return [bool] True when the active segment changed.
 */
[[nodiscard]] bool segmentedSingle( const char* id, const SegmentItem* items, int count, int& idx );

/**
 * @brief Large single-choice card for the Setup pickers (system / backend).
 *
 * Draws a bordered card with @p title on the first line and @p description (word
 * wrapped to at most three lines) beneath it. @p selected fills the card with
 * A @p width or @p height at or below zero auto-sizes to the title and the content. The live
 * choice, when a different one is staged, keeps a heavier colour border so active reads apart from
 * staged.
 * @param[in] title [const char*] Card heading.
 * @param[in] description [const char*] Body text under the heading, word-wrapped.
 * @param[in] selected [bool] True when this card is the staged choice (filled).
 * @param[in] current [bool] True when this card is the live choice (heavier border).
 * @param[in] color [const ImVec4&] Accent colour of the card.
 * @param[in] tooltip [const char*] Optional hover text, or nullptr.
 * @param[in] width [float] Card width in pixels; zero or less auto-sizes.
 * @param[in] height [float] Card height in pixels; zero or less auto-sizes.
 * @return [bool] True when the card was clicked.
 * @p color; @p current (a different live choice) tints it lightly but keeps the
 * colour border, so active, staged and idle are distinguishable at a glance.
 * @p width <= 0 auto-sizes to the title, @p height <= 0 to the content.
 * Returns true when clicked.
 */
[[nodiscard]] bool selectCard( const char* title, const char* description, bool selected,
                               bool current, const ImVec4& color, const char* tooltip = nullptr,
                               float width = 0.f, float height = 0.f );

/**
 * @brief Compact labelled numeric field for toolbars/tables: the label, then a
 * drag-or-edit field sized to @p width.
 * @param[in] label [const char*] Text drawn before the field.
 * @param[in] id [const char*] ImGui id of the field.
 * @param[in,out] v [float*] Edited value.
 * @param[in] width [float] Field width in pixels.
 * @param[in] fmt [const char*] printf-style display format.
 * @return [bool] True when the value changed.
 * @note Delegates to dragOrEdit*(), so drag, double-click-to-type and shift-fine behave
 * exactly as elsewhere.
 */
[[nodiscard]] bool inlineFloat( const char* label, const char* id, float* v, float width = 90.f,
                                const char* fmt = "%.3f" );
/**
 * @brief Compact labelled numeric field for toolbars/tables: the label, then a
 * drag-or-edit field sized to @p width.
 * @param[in] label [const char*] Text drawn before the field.
 * @param[in] id [const char*] ImGui id of the field.
 * @param[in,out] v [double*] Edited value.
 * @param[in] width [float] Field width in pixels.
 * @param[in] fmt [const char*] printf-style display format.
 * @return [bool] True when the value changed.
 * @note Delegates to dragOrEdit*(), so drag, double-click-to-type and shift-fine behave
 * exactly as elsewhere.
 */
[[nodiscard]] bool inlineDouble( const char* label, const char* id, double* v, float width = 90.f,
                                 const char* fmt = "%.3e" );
/**
 * @brief Compact labelled numeric field for toolbars/tables: the label, then a
 * drag-or-edit field sized to @p width.
 * @param[in] label [const char*] Text drawn before the field.
 * @param[in] id [const char*] ImGui id of the field.
 * @param[in,out] v [int*] Edited value.
 * @param[in] min [int] Minimum accepted value.
 * @param[in] max [int] Maximum accepted value.
 * @param[in] width [float] Field width in pixels.
 * @param[in] fmt [const char*] printf-style display format.
 * @return [bool] True when the value changed.
 * @note Delegates to dragOrEdit*(), so drag, double-click-to-type and shift-fine behave
 * exactly as elsewhere.
 */
[[nodiscard]] bool inlineInt( const char* label, const char* id, int* v, int min, int max,
                              float width = 70.f, const char* fmt = "%d" );

/**
 * @brief Quiet, secondary action button (Reset view, etc.), sized to its label.
 * @param[in] label [const char*] Button text.
 * @param[in] size [const ImVec2&] Button size in pixels; a zero component sizes to the label.
 * @return [bool] True when the button was clicked.
 */
[[nodiscard]] bool ghostButton( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );

/**
 * @brief Begin a rounded "section card": a full-width, auto-height child window
 * filled with Theme::cardBg() and a 1px border, with inner padding. Pair with
 * sectionCardEnd() unconditionally, as with BeginChild.
 * @param[in] id [const char*] ImGui id of the card's child window.
 * @param[in] pad_x [float] Horizontal inner padding in pixels.
 * @param[in] pad_y [float] Vertical inner padding in pixels.
 * @param[in] height [float] Fixed inner height in pixels; 0 auto-sizes.
 * @return [bool] Return value of the underlying BeginChild; sectionCardEnd() is required regardless.
 * @note Pass a positive @p height to force a fixed inner height (to line up paired
 * cards); 0 leaves it auto-sized.
 * @note A positive @p height forces a fixed card so paired cards line up; zero leaves it
 * auto-sized. BeginChild may report false when clipped, but EndChild must still be called, so
 * callers always pair this with sectionCardEnd().
 */
bool sectionCardBegin( const char* id, float pad_x = 14.f, float pad_y = 12.f, float height = 0.f );

/**
 * @brief End the card begun with sectionCardBegin().
 */
void sectionCardEnd();

/**
 * @brief Result of collapsibleSection(): the section's (new) open state plus
 * whether its optional right-aligned action button was pressed.
 */
struct SectionHeaderResult {
    bool open           = true;  ///< section body visible?
    bool action_clicked = false; ///< the trailing action button was pressed
};

/**
 * @brief A collapsible section header: a chevron, a semi-bold label and a rule
 * filling the remaining width, plus an optional right-aligned action button.
 *
 * Clicking anywhere on the header row except the action toggles the section; render
 * the body only when @c result.open is true. @p action_enabled dims and blocks just
 * the action button (the header stays clickable).
 * The action button reserves its width on the right and the header's click and draw area is
 * everything to its left, so the header stays clickable while only the action can be disabled.
 * @param[in] id [const char*] ImGui id of the header.
 * @param[in] label [const char*] Header label.
 * @param[in] open [bool] Current open state.
 * @param[in] action_label [const char*] Text of the optional action button, or nullptr for none.
 * @param[in] action_tooltip [const char*] Hover text of the action button, or nullptr.
 * @param[in] action_enabled [bool] False dims and blocks the action button only.
 * @return [SectionHeaderResult] New open state and whether the action was clicked.
 */
[[nodiscard]] SectionHeaderResult collapsibleSection( const char* id, const char* label, bool open,
                                                      const char* action_label     = nullptr,
                                                      const char* action_tooltip   = nullptr,
                                                      bool        action_enabled   = true );

/**
 * @brief Form-row switch with a two-line label: the switch on the left, a bright
 * title over a dim subtitle to its right. @p v already reflects the new state.
 * @param[in] id [const char*] ImGui id of the switch.
 * @param[in,out] v [bool&] State toggled on click.
 * @param[in] title [const char*] Bright first-line label.
 * @param[in] subtitle [const char*] Dimmer second-line label.
 * @param[in] tooltip [const char*] Optional hover text, or nullptr.
 * @return [bool] True when the state changed this frame.
 */
[[nodiscard]] bool switchControlTitled( const char* id, bool& v, const char* title,
                                        const char* subtitle, const char* tooltip = nullptr );

/**
 * @brief How clicking a bubble reveals its group.
 *
 *   - InlineOriginal – the group expands in place with its controls on one row.
 *   - Inline         – the group expands in place with its controls stacked.
 *   - FloatingPanel  – the group opens as a detached, draggable panel that stays
 *                      open while the user interacts with the view.
 */
enum class ToolbarExpandMode { InlineOriginal, Inline, FloatingPanel };

/**
 * @brief Begin a row of collapsed toolbar bubbles. Bubbles are icon-over-label so
 * the bar keeps a constant height whether or not any group is expanded.
 * @param[in] mode [ToolbarExpandMode] How a bubble's group is revealed.
 */
void toolbarBubbleBarBegin( ToolbarExpandMode mode = ToolbarExpandMode::InlineOriginal );

/**
 * @brief The mode the current bubble bar was begun with.
 * @return [ToolbarExpandMode] The mode passed to toolbarBubbleBarBegin().
 */
[[nodiscard]] ToolbarExpandMode toolbarBubbleMode();

/**
 * @brief One collapsed group bubble: icon on top, label beneath. @p label may
 * carry a "##id" suffix. @p active tints the bubble with the theme accent, to flag
 * a group whose settings differ from the defaults or that is open.
 *
 * Returns true when clicked; the caller toggles its group flag and then renders the
 * group inline or as a floating panel, per toolbarBubbleMode().
 * @param[in] icon [const char*] Icon glyph drawn above the label.
 * @param[in] label [const char*] Bubble label; may carry a "##id" suffix.
 * @param[in] active [bool] True draws the bubble highlighted.
 * @return [bool] True when the bubble was clicked.
 */
[[nodiscard]] bool toolbarBubble( const char* icon, const char* label, bool active = false );

/**
 * @brief End the bubble row started with toolbarBubbleBarBegin().
 */
void toolbarBubbleBarEnd();

/**
 * @brief Screen position just below the last rendered bubble (for placing its panel).
 * @return [ImVec2] Screen-space position below the bubble.
 */
[[nodiscard]] ImVec2 toolbarLastBubblePos();

/**
 * @brief Begin the small floating panel for a group, toggled by its bubble.
 *
 * Styled to match the card look (no docking, no saved settings, auto-resizing).
 * Returns false when the panel is closed via its close button; in that case still
 * call endToolbarPanel(), as with ImGui::Begin. @p p_open is the group's open flag.
 * @param[in] id [const char*] ImGui id of the panel.
 * @param[in,out] p_open [bool*] Open flag of the group; cleared by the panel's close button.
 * @return [bool] False when the panel is closed, true while it is shown.
 * @note Several panels may be open at once, and unlike a popup a panel stays open
 * while the user interacts with the matrix.
 */
[[nodiscard]] bool beginToolbarPanel( const char* id, bool* p_open );

/**
 * @brief End the panel begun with beginToolbarPanel().
 */
void endToolbarPanel();

/**
 * @brief Begin a toolbar row of bordered cards. Pushes the tighter inline
 * ItemSpacing used inside the cards; pair with toolbarEnd().
 */
void toolbarBegin();

/**
 * @brief Begin a bordered card group with an optional leading icon glyph.
 * @param[in] icon [const char*] Optional leading icon glyph, or nullptr.
 * @param[in] title [const char*] Card title.
 */
void toolbarCard( const char* icon, const char* title );

/**
 * @brief End the current card, draw its background + border behind the content,
 * and return true when the header close button was clicked (so the caller can
 * clear the group's open flag).
 * The close button is handled after the content because only then is the card's width known.
 * @return [bool] true when the close button was clicked.
 */
[[nodiscard]] bool toolbarCardEnd();

/**
 * @brief End the toolbar row started with toolbarBegin().
 */
void toolbarEnd();

}

#endif
