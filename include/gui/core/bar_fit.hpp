#pragma once

/**
 * @file bar_fit.hpp
 * @brief How the editor header and the top bar shrink when their content does not fit: an ordered list of layouts,
 * of which the first that fits is drawn. Pure arithmetic on measured widths, without ImGui.
 */

namespace PHOENIX::Gui {

/**
 * @brief Measured widths of the parts of an editor header, in pixels.
 */
struct EditorHeaderWidths {
    float chip         = 0.f; ///< Type chip with icon, name and chevron.
    float chip_icon    = 0.f; ///< Type chip with icon and chevron only.
    float data         = 0.f; ///< All data-slot items in one row; 0 without a data slot.
    float actions      = 0.f; ///< Header actions with their labels, including the space after them; 0 without actions.
    float action_icons = 0.f; ///< The same as icon buttons only.
    float buttons      = 0.f; ///< Gear, split, pop-out and close.
    float menu         = 0.f; ///< Gear and the "More" button that replaces the actions and the other buttons.
    float gap          = 0.f; ///< Space between the chip, the data slot and the right-hand buttons.
};

/**
 * @brief Layout of an editor header.
 */
struct EditorHeaderFit {
    bool chip_name     = true;  ///< The type chip shows the name of the type.
    bool data_inline   = true;  ///< The data slot is in the header row; otherwise it wraps into rows below it.
    bool action_labels = true;  ///< Header actions show their labels.
    bool menu          = false; ///< Actions, split, pop-out and close are in the "More" menu.
};

/**
 * @brief Width of the right-hand buttons of an editor header in a layout.
 * @param[in] w [const EditorHeaderWidths&] Measured widths.
 * @param[in] f [const EditorHeaderFit&] Layout.
 * @return [float] Width in pixels.
 */
inline float editorHeaderRightWidth( const EditorHeaderWidths& w, const EditorHeaderFit& f ) {
    return f.menu ? w.menu : ( f.action_labels ? w.actions : w.action_icons ) + w.buttons;
}

/**
 * @brief Width of the header row in a layout.
 * @param[in] w [const EditorHeaderWidths&] Measured widths.
 * @param[in] f [const EditorHeaderFit&] Layout.
 * @return [float] Width in pixels, including the gaps.
 */
inline float editorHeaderWidth( const EditorHeaderWidths& w, const EditorHeaderFit& f ) {
    const float data = f.data_inline && w.data > 0.f ? w.gap + w.data : 0.f;
    return ( f.chip_name ? w.chip : w.chip_icon ) + data + w.gap + editorHeaderRightWidth( w, f );
}

/**
 * @brief The first editor header layout that fits.
 * Action labels go first, then the type name, then the data slot moves below the row, and last the buttons
 * collapse into the "More" menu. A step that frees enough room brings the earlier parts back.
 * @param[in] w [const EditorHeaderWidths&] Measured widths.
 * @param[in] avail [float] Width of the header row in pixels.
 * @return [EditorHeaderFit] The layout; the narrowest one when none fits.
 */
inline EditorHeaderFit fitEditorHeader( const EditorHeaderWidths& w, float avail ) {
    constexpr EditorHeaderFit kLayouts[] = {
        { true, true, true, false },  { true, true, false, false },  { false, true, false, false },
        { true, false, true, false }, { true, false, false, false }, { false, false, false, false },
        { true, false, false, true },
    };
    for ( const EditorHeaderFit& f : kLayouts )
        if ( editorHeaderWidth( w, f ) <= avail ) return f;
    return { false, false, false, true };
}

/**
 * @brief How the workbench tabs of the top bar are drawn.
 */
enum class TabsFit {
    Full,  ///< Every tab with its normal padding.
    Tight, ///< Every tab with half the padding.
    List,  ///< Only the active tab; a click lists all workbenches.
};

/**
 * @brief Measured widths of the parts of the top bar right of the menus, in pixels.
 */
struct TopBarWidths {
    float tabs            = 0.f; ///< Workbench tabs and the add button.
    float tabs_tight      = 0.f; ///< The same with half the tab padding.
    float tabs_list       = 0.f; ///< The active tab with a chevron, and the add button.
    float state           = 0.f; ///< Run-state readout, including the space after it.
    float transport       = 0.f; ///< Launch, Pause and Stop with their labels.
    float transport_icons = 0.f; ///< The same as icon buttons.
    float gap             = 0.f; ///< Space between the tabs and the right-hand block.
};

/**
 * @brief Layout of the top bar right of the menus.
 */
struct TopBarFit {
    TabsFit tabs             = TabsFit::Full; ///< How the workbench tabs are drawn.
    bool    state            = true;          ///< The run state is shown; the status bar always shows it as well.
    bool    transport_labels = true;          ///< The transport buttons show their labels.
};

/**
 * @brief Width of the run state and the transport buttons in a layout.
 * @param[in] w [const TopBarWidths&] Measured widths.
 * @param[in] f [const TopBarFit&] Layout.
 * @return [float] Width in pixels.
 */
inline float topBarRightWidth( const TopBarWidths& w, const TopBarFit& f ) {
    return ( f.state ? w.state : 0.f ) + ( f.transport_labels ? w.transport : w.transport_icons );
}

/**
 * @brief Width of the workbench tabs and the add button in a layout.
 * @param[in] w [const TopBarWidths&] Measured widths.
 * @param[in] f [const TopBarFit&] Layout.
 * @return [float] Width in pixels.
 */
inline float topBarTabsWidth( const TopBarWidths& w, const TopBarFit& f ) {
    return f.tabs == TabsFit::Full ? w.tabs : f.tabs == TabsFit::Tight ? w.tabs_tight : w.tabs_list;
}

/**
 * @brief The first top bar layout that fits.
 * The run state goes first, then the tab padding, then the transport labels, and last the tabs collapse into a list,
 * which brings the labels back when they fit again.
 * @param[in] w [const TopBarWidths&] Measured widths.
 * @param[in] avail [float] Width between the menus and the right edge in pixels.
 * @return [TopBarFit] The layout; the narrowest one when none fits.
 */
inline TopBarFit fitTopBar( const TopBarWidths& w, float avail ) {
    constexpr TopBarFit kLayouts[] = {
        { TabsFit::Full, true, true },    { TabsFit::Full, false, true }, { TabsFit::Tight, false, true },
        { TabsFit::Tight, false, false }, { TabsFit::List, false, true },
    };
    for ( const TopBarFit& f : kLayouts )
        if ( topBarTabsWidth( w, f ) + w.gap + topBarRightWidth( w, f ) <= avail ) return f;
    return { TabsFit::List, false, false };
}

}
