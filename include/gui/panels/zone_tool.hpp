#pragma once

#ifdef SFML_RENDER

/**
 * @file zone_tool.hpp
 * @brief The 2D matrix panel's Zone tool: draw, select, move, resize and delete the staged refinement zones on the image.
 *
 * The tool edits the zone list that the Properties section edits too (SetupWindow::zoneStaging()), so the two views
 * cannot diverge. Rectangles snap to base cells; created and resized zones are clamped to the region Zones::AllowedRegion allows for the picked level.
 * A drag only shows a dashed preview outline; the change is made on the mouse release by SetupWindow::commitZones(), which applies it to the running
 * simulation and keeps its state. A moved zone takes the finer zones completely inside it along (planZoneMove()); an impossible move is rejected with a notification.
 * Staged zones that the running simulation did not take are outlined dashed; running zones keep the solid outlines of the refinement overlay.
 */

#include <string>

#include "gui/core/zone_staging.hpp"
#include "imgui.h"
#include "system/zone_spec.hpp"

namespace PHOENIX::Gui {

struct GuiContext;
struct MatrixPanel;

/**
 * @brief State of the Zone tool of one panel.
 */
struct ZoneToolState {
    /**
     * @brief What a drag in progress does.
     */
    enum class Drag { None, Create, Move, Resize };

    int        level = 1;        ///< Level of the zones the tool draws, selects and edits (1 = x2).
    int        selected = -1;    ///< Index of the selected zone in the staged list, or -1. Kept in step with `selected_zone` by syncZoneSelection().
    Zones::Zone selected_zone;   ///< The selected zone as last seen, so the selection follows it when the list is edited elsewhere.
    Drag       drag = Drag::None; ///< The drag in progress.
    Zones::Zone start;           ///< The zone as it was when the drag began (Create: the anchor cell).
    int        grab_x = 0;       ///< Column under the pointer when a Move began.
    int        grab_y = 0;       ///< Row under the pointer when a Move began.
    int        edges = 0;        ///< Resize: bit 0 first column edge, 1 end column edge, 2 first row edge, 3 end row edge.
    Zones::Zone preview;         ///< The rectangle the drag would commit (Move: the dragged zone shifted by the pointer displacement, unclamped).
    ZoneMovePlan move_plan;      ///< Move: the list the release would apply, or why the move is rejected; follows the displacement `(move_dx, move_dy)`.
    int        move_dx = 0;      ///< Move: displacement in base cells `move_plan` was computed for.
    int        move_dy = 0;      ///< Move: displacement in base cells `move_plan` was computed for.
    ImVec2     press{ 0.f, 0.f }; ///< Pointer position at the press that began the drag.
    bool       scripted = false; ///< Capture hook: a Create drag from `start` to the cell `(target_x, target_y)` that follows no pointer and is never committed.
    int        target_x = 0;     ///< Scripted drag: column of the pointer.
    int        target_y = 0;     ///< Scripted drag: row of the pointer.
    std::string script_stage;    ///< Capture hook: staged `--zone` text written into the setup model by the first zoneTool() call that runs, then cleared.
    bool       script_commit = false; ///< Capture hook: `script_stage` is applied through SetupWindow::commitZones() instead of being staged.
    int        script_move_index = -1; ///< Capture hook: index of the zone the first zoneTool() call after `script_stage` moves through the live apply path, or -1.
    int        script_move_dx = 0; ///< Capture hook: displacement of that move along x in base cells.
    int        script_move_dy = 0; ///< Capture hook: displacement of that move along y in base cells.
};

/**
 * @brief Geometry and pointer state of one frame of the 2D image, as far as the Zone tool needs it.
 */
struct ZoneToolView {
    GuiContext&  ctx;        ///< GUI context supplying the staged zones and the run.
    MatrixPanel& p;          ///< Panel whose image is drawn and whose tool state is edited.
    ImDrawList*  dl;         ///< Draw list of the panel window.
    ImVec2       img_cursor; ///< Screen position of the image's top-left corner.
    ImVec2       img_p1;     ///< Screen position of the image's bottom-right corner.
    ImVec2       img_size;   ///< Screen size of the drawn image.
    ImVec2       mouse;      ///< Mouse position.
    float        uv_size;    ///< Visible fraction of the texture along one axis (1 / zoom).
    bool         hovered;    ///< The canvas item is hovered.
    bool         in_image;   ///< The mouse is inside the image quad.
};

/**
 * @brief Selects a zone of the staged list.
 * @param[in,out] state [ZoneToolState&] Tool state receiving the selection.
 * @param[in] list [const std::vector<Zones::Zone>&] The staged list.
 * @param[in] index [int] Index to select, or -1 to clear.
 */
void selectZone( ZoneToolState& state, const std::vector<Zones::Zone>& list, int index );

/**
 * @brief Re-resolves the selection against the staged list, which the Properties section or a Restart may have reordered, shortened or replaced.
 * @param[in,out] state [ZoneToolState&] Tool state whose selection is followed to the zone's new index, or cleared when the zone is gone.
 * @param[in] list [const std::vector<Zones::Zone>&] The staged list.
 */
void syncZoneSelection( ZoneToolState& state, const std::vector<Zones::Zone>& list );

/**
 * @brief Abandons a drag in progress and lets the staged zones validate again.
 * Called whenever the tool stops running mid-drag: disarmed, another tool armed, or unavailable.
 * @param[in,out] ctx [GuiContext&] GUI context owning the staging model.
 * @param[in,out] state [ZoneToolState&] Tool state whose drag is cancelled.
 */
void cancelZoneDrag( GuiContext& ctx, ZoneToolState& state );

/**
 * @brief Whether the Zone tool can be used on a panel, and why not.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the run and the staged zones.
 * @param[in] p [const MatrixPanel&] Panel the tool would act on.
 * @param[out] why [const char*&] Receives the reason when the tool is unavailable; untouched otherwise.
 * @return [bool] true for a live panel without FFT shift, with no system switch staged, whose run has the staged grid and whose staged configuration parses.
 */
bool zoneToolAvailable( GuiContext& ctx, const MatrixPanel& p, const char*& why );

/**
 * @brief Draws the staged zones that do not run yet as dashed outlines, plus the selection handles of an armed tool.
 * Does nothing for a result panel or an FFT-shifted view, and nothing unless the tool is armed or the staged list differs from the running one.
 * @param[in] view [const ZoneToolView&] Frame geometry.
 */
void drawStagedZones( const ZoneToolView& view );

/**
 * @brief Runs the Zone tool for one frame: pointer input, the highlighted allowed region, the dashed drag preview and, on the mouse release, the commit through SetupWindow::commitZones().
 * Must be called while the tool is armed and the panel is live; cancels a drag in progress and does nothing when the tool is unavailable. Press on a zone of the picked level selects it and starts a move, press on its
 * edges or corners starts a resize, press elsewhere starts a new zone, the Delete key removes the selection.
 * @param[in] view [const ZoneToolView&] Frame geometry.
 */
void zoneTool( const ZoneToolView& view );

/**
 * @brief Removes the selected zone of a panel, from the running simulation while one runs (SetupWindow::commitZones()).
 * @param[in,out] ctx [GuiContext&] GUI context owning the zone list.
 * @param[in,out] state [ZoneToolState&] Tool state whose selection is removed and cleared.
 * @return [bool] true when a zone was removed.
 */
bool deleteSelectedZone( GuiContext& ctx, ZoneToolState& state );

}

#endif
