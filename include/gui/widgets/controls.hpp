#pragma once

#ifdef SFML_RENDER

/**
 * @file controls.hpp
 * @brief The PHOENIX GUI control library: themed, DRY replacements for the
 *        checkbox / button / radio patterns that appear across every window.
 *
 * Design rules (see also gui/core/theme_palette.hpp):
 *   - No hardcoded colours here or at the call sites. Every component pulls its
 *     colours from Theme::, which reads the active ImGui style, so controls
 *     follow the theme.
 *   - ON/off use the chip; multi-select uses the segmented bar; the switch is
 *     the form-row variant (switch left, text right).
 *   - Every function is declared here and defined in widgets/controls.cpp;
 *     convention matches gui_widgets.hpp: a change returns true.
 */

#include "imgui.h"

namespace PHOENIX::Gui {

/**
 * @brief RAII guard around ImGui::BeginDisabled/EndDisabled.
 *
 * `ScopedDisabled lock( cond );` dims and blocks the controls that follow until
 * it goes out of scope. Replaces the repeated `if ( x ) ImGui::BeginDisabled();`
 * ... `if ( x ) ImGui::EndDisabled();` pairs and guarantees they stay balanced.
 */
struct ScopedDisabled {
    explicit ScopedDisabled( bool cond ) : on_( cond ) { if ( on_ ) ImGui::BeginDisabled(); }
    ~ScopedDisabled() { if ( on_ ) ImGui::EndDisabled(); }
    ScopedDisabled( const ScopedDisabled& )            = delete;
    ScopedDisabled& operator=( const ScopedDisabled& ) = delete;

private:
    bool on_;
};

/**
 * @brief Themed ON/OFF switch (drawn, not a checkbox). @p v already reflects the
 * new state when this returns true.
 *
 * When @p label is non-null the switch is drawn first and the text follows to its
 * right (the chosen convention), baseline-aligned. @p tooltip (if any) is shown
 * on hover. Follows ImGui disabled state (dimmed, non-interactive).
 */
[[nodiscard]] bool switchControl( const char* id, bool& v, const char* label = nullptr,
                                  const char* tooltip = nullptr );

/** @brief Form-row convenience: switch on the left, @p label text to its right. */
[[nodiscard]] bool labeledSwitch( const char* label, bool& v, const char* id = nullptr,
                                  const char* tooltip = nullptr );

/**
 * @brief Single on/off pill ("chip"). @p label may carry a "##id" suffix; only the
 * visible part is drawn. @p active_color is the fill when ON (pass an explicit
 * colour for data-semantic chips, otherwise Theme::accent()). Returns true on click.
 * Use attachTooltip() right after for a tooltip.
 */
[[nodiscard]] bool toggleChip( const char* label, bool& v, const ImVec4& active_color );

/**
 * @brief One entry of a segmented bar. @p label may carry a "##id" suffix.
 * @p tooltip is shown while this segment is hovered (may be null). It is
 * per-segment on purpose: a plain attachTooltip() after the bar would only ever
 * see the last segment's InvisibleButton and so showed only for that one.
 */
struct SegmentItem {
    const char* label;            ///< display text.
    ImVec4      color;            ///< highlight colour when the segment is active.
    const char* tooltip = nullptr; ///< hover text for this segment (optional).
};

/**
 * @brief Multi-select segmented bar: one rounded container split into @p count
 * segments, any number of which may be active (the iPhone-menu-bar pattern).
 *
 * Active segments are tinted with their own SegmentItem::color, so a component
 * row (|z| Re Im arg) keeps the curve colours. Bits above @p count in
 * @p allowed_mask hide the corresponding segment (for a real matrix, say).
 * Returns true when @p mask changed.
 */
[[nodiscard]] bool segmentedMulti( const char* id, const SegmentItem* items, int count,
                                   unsigned& mask, unsigned allowed_mask = 0xFFFFFFFFu );

/** @brief Single-select segmented bar (radio): clicking a segment sets @p idx. */
[[nodiscard]] bool segmentedSingle( const char* id, const SegmentItem* items, int count, int& idx );

/**
 * @brief Large single-choice card for the Setup pickers (system / backend).
 *
 * Draws a bordered card with @p title on the first line and @p description (word
 * wrapped to at most three lines) beneath it. @p selected fills the card with
 * @p color; @p current (the live choice when a different one is staged) tints it
 * lightly but keeps the colour border, so the three states — active, staged,
 * idle — are all distinguishable at a glance. Idle cards keep a faint tint of
 * @p color so e.g. cuda reads green and vulkan red even when not selected.
 * @p width <= 0 auto-sizes to the title, @p height <= 0 to the content.
 * @p tooltip shows on hover. Returns true when clicked.
 */
[[nodiscard]] bool selectCard( const char* title, const char* description, bool selected,
                               bool current, const ImVec4& color, const char* tooltip = nullptr,
                               float width = 0.f, float height = 0.f );

/**
 * @brief Compact labelled numeric field for toolbars/tables: the label, then a
 * drag-or-edit field sized to @p width. Delegates to dragOrEdit*() so the drag /
 * double-click-to-type / shift-fine behaviour is identical to the rest of the UI.
 */
[[nodiscard]] bool inlineFloat( const char* label, const char* id, float* v, float width = 90.f,
                                const char* fmt = "%.3f" );
[[nodiscard]] bool inlineDouble( const char* label, const char* id, double* v, float width = 90.f,
                                 const char* fmt = "%.3e" );
[[nodiscard]] bool inlineInt( const char* label, const char* id, int* v, int min, int max,
                              float width = 70.f, const char* fmt = "%d" );

/** @brief Quiet, secondary action button (Reset view, etc.), sized to its label. */
[[nodiscard]] bool ghostButton( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );

// --- section cards + collapsible headers ----------------------------------------

/**
 * @brief Begin a rounded "section card": a full-width, auto-height child window
 * filled with Theme::cardBg() and a 1px border, with inner padding. Pair with
 * sectionCardEnd() unconditionally (as with BeginChild). Cards are the grouping
 * surface for whole sections of a window. Pass a positive @p height to force a
 * fixed inner height (used to line up paired cards); 0 leaves it auto-sized.
 */
bool sectionCardBegin( const char* id, float pad_x = 14.f, float pad_y = 12.f, float height = 0.f );

/** @brief End the card begun with sectionCardBegin(). */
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
 * @brief A collapsible section header: a chevron, a (semi-bold) label and a rule
 * filling the remaining width, plus an optional right-aligned action button (its
 * label may carry an icon, e.g. ICON_DOWNLOAD " Save"). Clicking anywhere on the
 * header row except the action toggles the section. Returns the new open state;
 * the caller renders the body only when @c result.open is true. @p action_enabled
 * dims and blocks just the action button (the header stays clickable).
 */
[[nodiscard]] SectionHeaderResult collapsibleSection( const char* id, const char* label, bool open,
                                                      const char* action_label     = nullptr,
                                                      const char* action_tooltip   = nullptr,
                                                      bool        action_enabled   = true );

/**
 * @brief Form-row switch with a two-line label: the switch on the left, a bright
 * title over a dim subtitle to its right. Returns true on switch click; @p v
 * already reflects the new state.
 */
[[nodiscard]] bool switchControlTitled( const char* id, bool& v, const char* title,
                                        const char* subtitle, const char* tooltip = nullptr );

// --- collapsible toolbar (bubbles + expand) -------------------------------------

/**
 * @brief How clicking a bubble reveals its group.
 *
 *   - InlineOriginal – the group's ORIGINAL card expands in place in the toolbar
 *                      (controls laid out on one row exactly as the first card
 *                      design). The default for toolbars.
 *   - Inline         – the group's card expands in place with its controls stacked
 *                      vertically (the compact/narrow layout).
 *   - FloatingPanel  – the group opens as a small detached, draggable panel that
 *                      stays open while the user interacts with the view.
 */
enum class ToolbarExpandMode { InlineOriginal, Inline, FloatingPanel };

/**
 * @brief Begin a row of collapsed toolbar bubbles. Bubbles are icon-over-label
 * so the bar keeps a constant height whether or not any group is expanded.
 * @p mode selects how a clicked bubble reveals its group (see ToolbarExpandMode).
 */
void toolbarBubbleBarBegin( ToolbarExpandMode mode = ToolbarExpandMode::InlineOriginal );

/** @brief The mode the current bubble bar was begun with. */
[[nodiscard]] ToolbarExpandMode toolbarBubbleMode();

/**
 * @brief One collapsed group bubble: icon on top, label beneath. @p label may
 * carry a "##id" suffix. @p active tints the bubble with the theme accent (use
 * it to flag a group whose settings differ from the defaults, or that is open).
 * Returns true when clicked; the caller toggles its group flag and then renders
 * the group either inline or as a floating panel (see toolbarBubbleMode()).
 */
[[nodiscard]] bool toolbarBubble( const char* icon, const char* label, bool active = false );

/** @brief End the bubble row started with toolbarBubbleBarBegin(). */
void toolbarBubbleBarEnd();

/** @brief Screen position just below the last rendered bubble (for placing its panel). */
[[nodiscard]] ImVec2 toolbarLastBubblePos();

/**
 * @brief Begin the small floating panel for a group (toggled by its bubble). Styled
 * to match the card look (no docking, no saved settings, auto-resizing). Returns
 * false when the panel is closed via its close button (in that case still call
 * endToolbarPanel(), as with ImGui::Begin). @p p_open is the group's open flag.
 * Several panels may be open at once; unlike a popup a panel does not close when
 * the user clicks elsewhere, so it survives interacting with the matrix.
 */
[[nodiscard]] bool beginToolbarPanel( const char* id, bool* p_open );

/** @brief End the panel begun with beginToolbarPanel(). */
void endToolbarPanel();

// --- card toolbar (kept for inline layouts) -------------------------------------

/**
 * @brief Begin a toolbar row of bordered cards. Pushes the tighter inline
 * ItemSpacing used inside the cards; pair with toolbarEnd().
 */
void toolbarBegin();

/** @brief Begin a bordered card group with an optional leading icon glyph. */
void toolbarCard( const char* icon, const char* title );

/**
 * @brief End the current card, draw its background + border behind the content,
 * and return true when the header close button was clicked (so the caller can
 * clear the group's open flag).
 */
[[nodiscard]] bool toolbarCardEnd();

/** @brief End the toolbar row started with toolbarBegin(). */
void toolbarEnd();

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
