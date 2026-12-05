#pragma once

/**
 * @file properties_window.hpp
 * @brief The Properties window: the column the left rail drives, showing the sections of the active rail tab.
 */
#ifdef SFML_RENDER

#include <filesystem>
#include <string>
#include <vector>

#include "gui/core/property_spec.hpp"
#include "gui/core/rail_tabs.hpp"
#include "gui/core/window_frame.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief The Properties window (ImGui id `Properties##props`).
 *
 * One normal, dockable and pop-out-able window that replaces the former Setup, Control and Parameters windows.
 * It shows the tab chosen on the rail: the staged-edit bar while running, a filter field, the tab title with a
 * state hint, then the tab's section cards. The registry-driven tabs (Run, System, Grid, Initial state,
 * Time & solver, Output, Hardware) are drawn from the declarative spec of property_spec.hpp: one row
 * pattern for setup, live and launch-only values. Sources, Analysis, Data and Developer are hosted content.
 * The same tab list is exposed through tabs(), so the screenshot batch captures every rail tab as a tab of this window.
 */
class PropertiesWindow {
   public:
    bool    open = true;          ///< Whether the window is shown; persisted in layouts. Reopened from the Window menu.
    RailTab tab  = RailTab::Run;  ///< Active rail tab; persisted in layouts.
    int     developer_tab = -1;   ///< One-shot Developer sub-tab to select (for example the Widgets gallery); -1 for none. Held while a capture runs, cleared on the first normal frame.

    /**
     * @brief Draws the window: filter field, tab title and the active tab's sections.
     * During a screenshot capture ctx.screenshot_force_tab selects the tab instead of @ref tab, and the
     * scrolling child is skipped so the capture grows to the whole content.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

    /**
     * @brief The rail tabs as tab pages (label + body), in rail order. The single source of the tab content.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @return [std::vector<TabPage>] One page per RailTab.
     */
    std::vector<TabPage> tabs( GuiContext& ctx );

    /**
     * @brief Shows a rail tab and makes sure the window is open.
     * @param[in] t [RailTab] Tab to show.
     */
    void show( RailTab t ) {
        tab  = t;
        open = true;
    }

   private:
    /**
     * @brief Draws a registry-driven tab from its spec: the sections, sub-sections and rows that are offered now and match the filter.
     * A section whose system requirement is not met is drawn greyed with its hint. While a filter is active every matching section is open.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in] tab [const SpecTab&] Spec of the tab.
     */
    void renderSpecTab( GuiContext& ctx, const SpecTab& tab );

    /**
     * @brief Draws one spec row: a registry parameter row or a custom widget.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in] row [const SpecRow&] Row to draw.
     * @param[in] section [const SpecSection&] Section the row sits in (supplies the greyed-out hint).
     * @param[in] needle [const std::string&] Lower-case filter text, used to narrow the rows of a generated group.
     */
    void renderRow( GuiContext& ctx, const SpecRow& row, const SpecSection& section, const std::string& needle );

    /**
     * @brief Whether any row of a tab is shown for the current filter.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in] t [RailTab] Tab to test; hosted tabs match by their title.
     * @return [bool] true when the tab has a matching row.
     */
    bool tabMatches( GuiContext& ctx, RailTab t ) const;

    /**
     * @brief The "N staged edits" bar with Apply and Discard, drawn at the top of the column while staged edits exist.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the parameter editor.
     */
    void renderStagedBar( GuiContext& ctx );

    /**
     * @brief Body of one rail tab.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in] t [RailTab] Tab to draw.
     */
    void renderTab( GuiContext& ctx, RailTab t );

    /**
     * @brief Sources tab: where envelopes are edited.
     * @param[in,out] ctx [GuiContext&] GUI context.
     */
    void renderSources( GuiContext& ctx );

    /**
     * @brief Analysis tab: one kit list per kind of analysis entity (tracked points, cuts, topology tracks, observables, mode tracks) with add, remove and open-view actions.
     * Creation forms live in the editor views the "+" and "Open view" buttons open.
     * @param[in,out] ctx [GuiContext&] GUI context.
     */
    void renderAnalysis( GuiContext& ctx );

    /**
     * @brief Data tab: the Runs list with rename, snapshots, timeline recording and the project import/export section.
     * @param[in,out] ctx [GuiContext&] GUI context.
     */
    void renderData( GuiContext& ctx );

    /**
     * @brief Developer tab: one section per page of the developer window (JIT, autotune, debug, widget gallery, ...).
     * @param[in,out] ctx [GuiContext&] GUI context supplying the developer window.
     */
    void renderDeveloper( GuiContext& ctx );

    char        filter_[128] = {};        ///< Text of the filter field.
    std::string run_rename_target_;       ///< Run folder selected in the Data tab's Runs list.
    std::string run_rename_text_;         ///< Name field of the Runs rename row.
    std::string run_status_;              ///< Result line of the last rename.
    bool        run_status_error_ = false; ///< Whether the last rename failed.
    std::vector<std::string> run_list_;    ///< Cached sorted run folder names of the workspace.
    std::filesystem::path    run_list_workspace_; ///< Workspace the cached run list was read from.
    double                   run_list_time_ = -1e9; ///< ImGui time of the last run list refresh.

    /**
     * @brief Returns the run folders of the workspace, re-reading the directory only when the workspace
     * changed, the cache was invalidated by a rename, or the refresh interval elapsed.
     * @param[in] workspace [const std::filesystem::path&] Workspace directory to list.
     * @return [const std::vector<std::string>&] Sorted `run_*` folder names, oldest first.
     */
    const std::vector<std::string>& runList( const std::filesystem::path& workspace );
};

}

#endif
