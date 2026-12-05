#pragma once

#ifdef SFML_RENDER

/**
 * @file workbench.hpp
 * @brief Workbenches: named editor arrangements the top bar switches between.
 *
 * A workbench is the part of a LayoutState that belongs to the editor area: which editors are open
 * (matrix views and singleton window flags) and the dock tree and geometry of the editor dockspace.
 * The left rail and the Properties column are sticky: they are stripped from every workbench's ini
 * snapshot and re-attached from the live state when a workbench is applied, so they look the same in
 * all workbenches. The set is built on top of captureLayout()/applyLayoutState(); there is no second
 * layout system.
 */

#include <string>
#include <vector>

#include "gui/core/layout_io.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

constexpr const char* kPropsHostWindow  = "PropsDock##host";  ///< ImGui name of the window that hosts the sticky Properties dockspace.
constexpr const char* kPropertiesWindowId = "Properties##props"; ///< ImGui id of the Properties window (sticky: never part of a workbench).

/**
 * @brief The ordered set of workbenches and the pending operations on it.
 *
 * The top bar raises requests (switch, add, duplicate, delete, reset); process() executes them at
 * the frame boundary before ImGui::NewFrame, where the ini snapshot may be loaded.
 */
class WorkbenchSet {
   public:
    /**
     * @brief Creates the three built-in workbenches Setup, Run and Analysis; Run is active.
     */
    WorkbenchSet();

    /**
     * @brief The workbenches in tab order. The active entry holds the arrangement captured at the last switch; the live arrangement is merged in by snapshot().
     * @return [const std::vector<WorkbenchState>&] The workbenches.
     */
    const std::vector<WorkbenchState>& items() const { return items_; }

    /**
     * @brief Index of the active workbench.
     * @return [int] Index into items().
     */
    int active() const { return active_; }

    /**
     * @brief Requests switching to a workbench at the next frame boundary.
     * @param[in] index [int] Target workbench.
     */
    void requestSwitch( int index );

    /**
     * @brief Requests a new workbench that becomes active.
     * @param[in] copy_current [bool] true: starts as a copy of the live arrangement; false: empty with one matrix view.
     */
    void requestAdd( bool copy_current );

    /**
     * @brief Requests a duplicate of a workbench, inserted after it and made active.
     * @param[in] index [int] Workbench to duplicate; the active one is captured live first.
     */
    void requestDuplicate( int index );

    /**
     * @brief Requests deleting a workbench; ignored when it is the last one.
     * @param[in] index [int] Workbench to delete.
     */
    void requestDelete( int index );

    /**
     * @brief Requests resetting a workbench to the default arrangement of its built-in preset (or the empty one).
     * @param[in] index [int] Workbench to reset.
     */
    void requestReset( int index );

    /**
     * @brief Renames a workbench immediately; the name is made unique among the workbenches.
     * @param[in] index [int] Workbench to rename.
     * @param[in] name [std::string] New name; empty names are ignored.
     */
    void rename( int index, std::string name );

    /**
     * @brief Executes the pending requests. Call at the frame boundary, before ImGui::SFML::Update.
     * @param[in,out] ctx [GuiContext&] Context whose panels, window flags and ini are rebuilt.
     */
    void process( GuiContext& ctx );

    /**
     * @brief The workbenches with the active entry replaced by the live arrangement, sticky parts stripped; this is what a layout file stores.
     * @param[in] live [const LayoutState&] Live workspace as returned by captureLayout().
     * @return [std::vector<WorkbenchState>] The workbenches to persist.
     */
    std::vector<WorkbenchState> snapshot( const LayoutState& live ) const;

    /**
     * @brief Replaces the set with persisted workbenches (a layout load). An empty list keeps the built-ins.
     * @param[in] items [std::vector<WorkbenchState>] Persisted workbenches.
     * @param[in] active [int] Persisted active index, clamped.
     */
    void adopt( std::vector<WorkbenchState> items, int active );

    /**
     * @brief Splits an ini snapshot into the editor part and the sticky part (Properties window and its dockspace).
     * @param[in] ini [const std::string&] Full imgui.ini text.
     * @param[out] sticky [std::string*] Receives the removed sticky sections when not null.
     * @return [std::string] The ini without the sticky sections.
     */
    static std::string stripSticky( const std::string& ini, std::string* sticky = nullptr );

   private:
    /**
     * @brief Kind of a pending operation.
     */
    enum class Op { Switch, AddCopy, AddEmpty, Duplicate, Delete, Reset };

    /**
     * @brief One queued request.
     */
    struct Request {
        Op  op;    ///< What to do.
        int index; ///< Workbench it applies to.
    };

    /**
     * @brief Makes @p name unique among the workbenches other than @p skip.
     * @param[in] name [std::string] Wanted name.
     * @param[in] skip [int] Index to ignore, or -1.
     * @return [std::string] The name, suffixed with a number when taken.
     */
    std::string uniqueName( std::string name, int skip ) const;

    /**
     * @brief Writes the live arrangement into the active entry.
     * @param[in] live [const LayoutState&] Live workspace.
     */
    void storeLive( const LayoutState& live );

    /**
     * @brief Applies workbench @p index to the live workspace and makes it active.
     * @param[in,out] ctx [GuiContext&] Context to rebuild.
     * @param[in] index [int] Workbench to apply.
     * @param[in] live [const LayoutState&] Live workspace captured before the switch; supplies the sticky ini and the global state.
     */
    void apply( GuiContext& ctx, int index, const LayoutState& live );

    std::vector<WorkbenchState> items_;   ///< The workbenches in tab order.
    int                         active_ = 1; ///< Active workbench.
    std::vector<Request>        pending_; ///< Requests queued by the top bar.
};

}

#endif
