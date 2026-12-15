#pragma once

/**
 * @file plot_controls.hpp
 * @brief Shared plot-window controls, so they cannot drift apart between windows.
 */

#ifdef SFML_RENDER

#include <chrono>
#include <span>
#include <string>

#include "analysis/csv.hpp"
#include "imgui.h"
#include "implot.h"
#include "gui/widgets/gui_widgets.hpp"
#include "system/filehandler.hpp"

namespace PHOENIX {
struct SystemParameters;
}

namespace PHOENIX::Gui {

class ColormapStore;

/**
 * @brief Per-axis autoscale ("Auto X" / "Auto Y").
 *
 * A single flag cannot express "follow the scrolling time axis but let me zoom the
 * value axis": any manual zoom would be overwritten, or turning follow off would
 * freeze both axes.
 */
struct AxisFollow {
    bool x = true; ///< follow the X axis.
    bool y = true; ///< follow the Y axis.
};

/**
 * @brief Two small toggle buttons, "Auto X" and "Auto Y", drawn with toggleButton().
 * Returns true if either changed. @p id must be unique per plot.
 * @param[in] id [const char*] ImGui id prefix of the two buttons.
 * @param[in,out] f [AxisFollow&] Per-axis follow flags toggled by the buttons.
 * @return [bool] True when either flag changed.
 */
[[nodiscard]] bool autoscaleButtons( const char* id, AxisFollow& f );

/**
 * @brief OR the ImPlotAxisFlags_AutoFit bit into the flags for each following axis.
 * @param[in] f [const AxisFollow&] Per-axis follow flags.
 * @param[in,out] x_flags [ImPlotAxisFlags&] X axis flags, with AutoFit added when @p f.x is set.
 * @param[in,out] y_flags [ImPlotAxisFlags&] Y axis flags, with AutoFit added when @p f.y is set.
 * @note Never autoscale with SetupAxisLimits(..., ImPlotCond_Always): it fights the
 * user's zoom. Use ImPlotAxisFlags_AutoFit.
 */
void applyAxisFollow( const AxisFollow& f, ImPlotAxisFlags& x_flags, ImPlotAxisFlags& y_flags );

/**
 * @brief Clears f.x and/or f.y when the user actually manipulated that axis this frame.
 * Call INSIDE BeginPlot/EndPlot, after the plot content.
 *
 * Dragging or wheeling over the X-axis region clears only f.x, over the Y-axis region
 * only f.y, and over the plot body clears both. A double-click on the body re-enables
 * both, matching ImPlot's own view reset.
 * A wheel or drag over one axis region clears only that axis and over the plot body clears both; a
 * double-click on the body re-arms both, matching ImPlot's own view reset.
 * @param[in,out] f [AxisFollow&] Follow flags cleared for any axis the user zoomed or panned this frame.
 */
void breakFollowOnInteraction( AxisFollow& f );

/**
 * @brief Scale controls: log / fixed range / colormap.
 */
struct ScaleControls {
    bool  log       = false; ///< log10 display transform.
    bool  fix_range = false; ///< use a fixed value range.
    float vmin      = 0.f;   ///< fixed range lower bound.
    float vmax      = 1.f;   ///< fixed range upper bound.
    int   colormap  = -1;    ///< -1 = auto (matches ColormapStore convention)
};

/**
 * @brief Which controls scaleControlsRow() shows.
 */
enum ScaleControlBits : unsigned {
    ScaleShowLog      = 1u << 0,     ///< show the log toggle.
    ScaleShowFixRange = 1u << 1,     ///< show the fix-range toggle (implies the min/max inputs).
    ScaleShowColormap = 1u << 2,     ///< show the colormap combo.
    ScaleShowAll      = 0xFFFFFFFFu, ///< show every control.
};

/**
 * @brief One horizontal row: Log | Fix range [min max] | colormap combo. The min/max
 * inputs appear only while fix_range is true and use dragOrEditFloat (below).
 * The colormap combo delegates to ColormapStore::combo() — the same selector
 * the existing windows use — never a local copy.
 * @param[in] id [const char*] ImGui id prefix of the row's widgets.
 * @param[in] colormaps [const ColormapStore&] Palette store used by the colormap combo.
 * @param[in,out] s [ScaleControls&] Scale settings edited in place.
 * @param[in] show_mask [unsigned] ScaleControlBits mask of the controls to show; defaults to all.
 * @return [bool] True when any setting changed.
 */
[[nodiscard]] bool scaleControlsRow( const char* id, const ColormapStore& colormaps,
                                     ScaleControls& s, unsigned show_mask = ScaleShowAll );

/**
 * @brief History-window control: buffer sizing with ×2 / ÷2.
 */
struct HistoryWindowControl {
    int window = 1024; ///< samples shown / fed to the FFT ("Window: N", or "All" at max)
    int max    = 1024; ///< ring-buffer capacity
};

/**
 * @brief Renders:  [====== Window: 512 ======]  [ Max: 1024 ]  [ ×2 ]  [ ÷2 ]
 * There is no absolute ceiling — capacity is bounded only by memory and the int range.
 * The ×2 button saturates at INT_MAX, and the Window slider's range is
 * [kMinHistoryWindow, max]. The capacity widget moves to a second line when it does not fit beside the
 * slider (narrow sidebars).
 *
 * A reader who was at "All" stays at "All" when the capacity changes, which is the intuitive
 * behaviour when doubling.
 * @param[in] id [const char*] ImGui id prefix of the row's widgets.
 * @param[in,out] h [HistoryWindowControl&] Window and capacity settings edited in place.
 * @param[in] slider_width [float] Slider width in pixels; zero selects Layout::fieldXl(); negative values reserve that much space on the right.
 * @return [bool] True when the window or capacity changed.
 * @p slider_width goes straight to SetNextItemWidth: negative means "fill to the
 * right edge minus that amount"; a positive value pins the slider to a fixed width.
 */
[[nodiscard]] bool historyWindowRow( const char* id, HistoryWindowControl& h,
                                     float slider_width = 0.f );

/**
 * @brief The "Max: N  [×2]  [÷2]" capacity widget of historyWindowRow, isolated so a
 * ring buffer whose capacity is independent of a display window can reuse it.
 *
 * Renders under the caller's current PushID scope. @p cap has no hard ceiling: ×2
 * saturates at INT_MAX and ÷2 floors at the shared min/2 floor.
 * There is no hard ceiling: capacity is bounded only by memory and the int range, so ×2 saturates at
 * INT_MAX and ÷2 floors at kMinMaxDiv2.
 * @param[in,out] cap [int&] Ring-buffer capacity, doubled or halved by the buttons.
 * @return [bool] True when the capacity changed.
 */
[[nodiscard]] bool bufferCapRow( int& cap );

/**
 * @brief "<used>/<cap> elements · ≈ <size>" memory text for a ring-buffer readout.
 * @param[in] elements [std::size_t] Number of elements held.
 * @param[in] bytes [std::size_t] Memory used by the elements, in bytes.
 * @param[in] cap [int] Buffer capacity in elements.
 * @return [std::string] Text of the form "used/cap elements" followed by the approximate size.
 * @p elements is the stored element count, @p cap the per-series capacity and
 * @p bytes the total stored bytes.
 */
std::string bufferMemoryText( std::size_t elements, std::size_t bytes, int cap );

/**
 * @brief FFT recompute cadence.
 */
struct FftCadence {
    float interval_s  = 0.5f;  ///< wall-clock seconds between recomputes
    bool  every_frame = false; ///< ignore interval_s, recompute every frame
};

/**
 * @brief Clock the FFT cadence is measured on.
 */
using FftClock     = std::chrono::steady_clock; ///< clock used for FFT cadence.
/**
 * @brief Time point type of FftClock.
 */
using FftTimePoint = FftClock::time_point;      ///< a point on FftClock.

/**
 * @brief Renders:  [ ] Every frame   [==== Recompute: 0.50 s ====]
 * @param[in] id [const char*] ImGui id prefix of the row's widgets.
 * @param[in,out] c [FftCadence&] Cadence edited in place.
 * @return [bool] True when the cadence changed.
 */
[[nodiscard]] bool fftCadenceRow( const char* id, FftCadence& c );

/**
 * @brief Returns true when the FFT should be recomputed now, updating @p last when it
 * does. @p force covers "the data window moved" and "the cache is empty".
 * @param[in] c [const FftCadence&] Cadence settings.
 * @param[in,out] last [FftTimePoint&] Time of the last recompute; set to now when this returns true.
 * @param[in] force [bool] True to force a recompute regardless of the cadence.
 * @return [bool] True when the FFT should be recomputed now.
 */
[[nodiscard]] bool fftCadenceDue( const FftCadence& c, FftTimePoint& last, bool force );

/**
 * @brief One component toggle's label and colour.
 */
struct CompInfo {
    const char* suffix; ///< "|z|", "|z|²", "Re", "Im", "arg", "z"
    ImVec4      col;    ///< the component's curve colour.
};

/**
 * @brief Backwards-compatible alias for CompInfo.
 */
using CompDesc = CompInfo;

/**
 * @brief Bitset of the selectable components, in the order of standardComponents().
 */
enum CompBits : unsigned {
    CompAbs  = 1u << 0, ///< |z|
    CompAbs2 = 1u << 1, ///< |z|^2
    CompRe   = 1u << 2, ///< Re(z)
    CompIm   = 1u << 3, ///< Im(z)
    CompArg  = 1u << 4, ///< arg(z)
    CompZ    = 1u << 5, ///< complex-input FFT; only meaningful for complex matrices
};

/**
 * @brief The canonical component table, in CompBits order, defined once in
 * plot_controls.cpp. Colours are white, gray, green, orange, cyan, gold.
 * @return [std::span<const CompInfo>] Table of the six standard components, indexed by CompBits order.
 */
std::span<const CompInfo> standardComponents();

/**
 * @brief Component row with an optional leading label such as "FFT:", drawn with tight segment padding.
 * @param[in] id [const char*] ImGui id prefix of the row's widgets.
 * @param[in,out] mask [unsigned&] Bit mask of the active components (CompBits); updated on click.
 * @param[in] allowed_mask [unsigned] hides bits that do not apply (e.g. CompZ for a real matrix).
 * @param[in] prefix [const char*] optional leading label such as "FFT:".
 * @return [bool] True when the mask changed.
 */
[[nodiscard]] bool componentToggleRow( const char* id, unsigned& mask,
                                       unsigned allowed_mask = 0xFFFFFFFFu,
                                       const char* prefix   = nullptr );

/**
 * @brief Width in pixels of componentToggleRow() without a prefix, so a caller can decide to wrap before drawing it.
 * @param[in] allowed_mask [unsigned] Bit mask of the offered components, as passed to componentToggleRow().
 * @return [float] Width of the segmented bar.
 */
[[nodiscard]] float componentToggleRowWidth( unsigned allowed_mask = 0xFFFFFFFFu );

/**
 * @brief Begins a labelled toolbar group: a small dimmed caption (ImGui::TextDisabled
 * at normal size — the project has no small-font helper) with the controls on
 * one line beneath it. Must be paired with endToolbarGroup().
 * The first group of a row defines the row top; wrapping is owned by toolbarSeparator(), which runs
 * before this and leaves the cursor on the next row's first line.
 * @param[in] label [const char*] Group caption.
 */
void beginToolbarGroup( const char* label );

/**
 * @brief Ends the group, filing its measured width for next frame's wrap decision.
 * EndGroup leaves the cursor on the line below the group at the row's left edge, which is exactly
 * where a wrap belongs.
 */
void endToolbarGroup();

/**
 * @brief Vertical divider between two toolbar groups; wraps to a new row when the next lacks room.
 * After endToolbarGroup() the cursor sits at the row's left edge, so the last group's right edge is
 * recovered from the content-region width. Wrapping is decided on the next group's measured width.
 * @param[in] next_label [const char*] label of the NEXT group, so the separator can wrap to a new row
 * first when that group would not fit; nullptr disables wrapping.
 */
void toolbarSeparator( const char* next_label = nullptr );

/**
 * @brief Draggable horizontal splitter between a pane above and a pane below.
 *
 * Draws a full-width 6px grab strip with an NS-resize cursor and a divider line.
 * @param[in] id [const char*] ImGui id of the splitter.
 * @param[in,out] pane_h [float&] Height of the controlled pane in pixels; updated while dragging.
 * @param[in] min_h [float] Lower bound of @p pane_h.
 * @param[in] max_h [float] Upper bound of @p pane_h; at or below @p min_h only the lower bound applies.
 * @param[in] pane_below [bool] True when the controlled pane is the one below the splitter.
 * @return [bool] True when @p pane_h changed.
 * @p pane_h is the height of the pane on the far side of the line: the pane ABOVE by
 * default (dragging down grows it), or the pane BELOW when @p pane_below is true.
 * Clamped to [min_h, max_h]; max_h <= min_h means only the lower bound applies.
 * @note The hit box is clamped to at least 1 px wide: ImGui asserts on a zero-size item, and the
 * content width is zero for a frame when the host pane is squeezed shut.
 */
[[nodiscard]] bool draggableSplitterV( const char* id, float& pane_h, float min_h, float max_h,
                                       bool pane_below = false );

/**
 * @brief Drag-or-edit float field: drag to change, click or double-click to type.
 * The drag is a function of the value at the press, never accumulated per frame: each pixel of
 * horizontal travel moves it by 1 % of that press value, constant for the whole
 * drag. Shift makes the step ten times finer; Ctrl snaps to integer multiples of the press value and
 * Alt to the press value times a power of ten, one step per 40 design pixels. Escape restores the
 * press value exactly and ends the drag. Larger changes come from repeated drags. Bounds clamp the
 * drag and the typed value; @p min >= @p max (equal or, as in ImGui, reversed) means unbounded. See dragValue() for the exact rules.
 * @param[in] label [const char*] Field label, optionally with a "##id" suffix.
 * @param[in,out] v [float*] Edited value.
 * @param[in] speed [float] Per-pixel step used only when the press value is zero; zero selects 0.01.
 * @param[in] min [float] Lower bound.
 * @param[in] max [float] Upper bound.
 * @param[in] fmt [const char*] printf-style display format.
 * @return [bool] True when the value changed this frame, including the restore on Escape.
 * @note Do NOT convert fields where dragging is meaningless or dangerous: text and
 * path fields, structural values (grid size --N, system size --L, --solver subgrid),
 * anything the parameter registry marks structural or requires_restart, and seeds or
 * combo-backed integers.
 */
[[nodiscard]] bool dragOrEditFloat ( const char* label, float*  v, float speed, float  min, float  max,
                                     const char* fmt = "%.4f" );
/**
 * @brief Drag-or-edit double field: drag to change, click or double-click to type.
 * The drag is a function of the value at the press, never accumulated per frame: each pixel of
 * horizontal travel moves it by 1 % of that press value, constant for the whole
 * drag. Shift makes the step ten times finer; Ctrl snaps to integer multiples of the press value and
 * Alt to the press value times a power of ten, one step per 40 design pixels. Escape restores the
 * press value exactly and ends the drag. Larger changes come from repeated drags. Bounds clamp the
 * drag and the typed value; @p min >= @p max (equal or, as in ImGui, reversed) means unbounded. See dragValue() for the exact rules.
 * @param[in] label [const char*] Field label, optionally with a "##id" suffix.
 * @param[in,out] v [double*] Edited value.
 * @param[in] speed [float] Per-pixel step used only when the press value is zero; zero selects 0.01.
 * @param[in] min [double] Lower bound.
 * @param[in] max [double] Upper bound.
 * @param[in] fmt [const char*] printf-style display format.
 * @return [bool] True when the value changed this frame, including the restore on Escape.
 * @note Do NOT convert fields where dragging is meaningless or dangerous: text and
 * path fields, structural values (grid size --N, system size --L, --solver subgrid),
 * anything the parameter registry marks structural or requires_restart, and seeds or
 * combo-backed integers.
 */
[[nodiscard]] bool dragOrEditDouble( const char* label, double* v, float speed, double min, double max,
                                     const char* fmt = "%.4f" );
/**
 * @brief Drag-or-edit int field: drag to change, click or double-click to type.
 * The drag is a function of the value at the press, never accumulated per frame: each pixel of
 * horizontal travel moves it by 1 % of that press value, at least 0.05 so small integers still move, constant for the whole
 * drag. Shift makes the step ten times finer; Ctrl snaps to integer multiples of the press value and
 * Alt to the press value times a power of ten, one step per 40 design pixels. Escape restores the
 * press value exactly and ends the drag. Larger changes come from repeated drags. Bounds clamp the
 * drag and the typed value; @p min >= @p max (equal or, as in ImGui, reversed) means unbounded. See dragValue() for the exact rules.
 * @param[in] label [const char*] Field label, optionally with a "##id" suffix.
 * @param[in,out] v [int*] Edited value.
 * @param[in] speed [float] Per-pixel step used only when the press value is zero; zero selects 0.01.
 * @param[in] min [int] Lower bound.
 * @param[in] max [int] Upper bound.
 * @param[in] fmt [const char*] printf-style display format.
 * @return [bool] True when the value changed this frame, including the restore on Escape.
 * @note Do NOT convert fields where dragging is meaningless or dangerous: text and
 * path fields, structural values (grid size --N, system size --L, --solver subgrid),
 * anything the parameter registry marks structural or requires_restart, and seeds or
 * combo-backed integers.
 */
[[nodiscard]] bool dragOrEditInt   ( const char* label, int*    v, float speed, int    min, int    max,
                                     const char* fmt = "%d" );

/**
 * @brief Whether the last submitted dragOrEdit* field had its drag cancelled with Escape this frame.
 * The field already restored the press value and returned true; a caller that coalesces a drag
 * into one recorded change uses this to drop that change instead of recording the restore.
 * @return [bool] True only in the frame of the cancel and only for the last submitted item.
 */
[[nodiscard]] bool dragCancelled();

/**
 * @brief Emit ONE two-column table row: the label in column 0, a full-width field in
 * column 1 (drag-or-edit unless noted).
 *
 * The caller owns the BeginTable/EndTable and calls the helpers in row order. @p id is
 * the field's ImGui id and must be unique within the window; the helpers do NOT push an
 * id stack.
 * @param[in] label [const char*] Text shown in column 0.
 * @param[in] id [const char*] ImGui id of the field; unique within the window.
 * @param[in,out] v [float&] Edited value.
 * @param[in] fmt [const char*] printf-style display format.
 * @return [bool] True when the value changed.
 * @note The label is plain TextUnformatted in column 0. A field that needs extra widgets
 * in the label column renders its own row instead of using these.
 */
[[nodiscard]] bool tableFloatRow( const char* label, const char* id, float& v,
                                  const char* fmt = "%.4f" );

/**
 * @brief Int table row; see tableFloatRow().
 * @param[in] label [const char*] Text shown in column 0.
 * @param[in] id [const char*] ImGui id of the field; unique within the window.
 * @param[in,out] v [int&] Edited value.
 * @return [bool] True when the value changed.
 */
[[nodiscard]] bool tableIntRow( const char* label, const char* id, int& v );

/**
 * @brief Combo table row; `idx` is the selected entry.
 * @param[in] label [const char*] Text shown in column 0.
 * @param[in] id [const char*] ImGui id of the combo; unique within the window.
 * @param[in] items [const char* const*] Array of @p count entry labels.
 * @param[in] count [int] Number of entries.
 * @param[in,out] idx [int&] Index of the selected entry; updated on selection.
 * @return [bool] True when the selection changed.
 */
[[nodiscard]] bool tableComboRow( const char* label, const char* id,
                                  const char* const* items, int count, int& idx );

/**
 * @brief Radio-button table row; `names`/`count`/`idx` passed straight to radioRow().
 * @param[in] label [const char*] Text shown in column 0.
 * @param[in] id [const char*] ImGui id of the radio row; unique within the window.
 * @param[in] names [const char* const*] Array of @p count radio labels.
 * @param[in] count [int] Number of radio buttons.
 * @param[in,out] idx [int&] Index of the selected entry; updated on click.
 * @param[in] disabled_mask [unsigned] Bit mask; bit i set disables entry i.
 * @return [bool] True when the selection changed.
 */
[[nodiscard]] bool tableRadioRow( const char* label, const char* id,
                                  const char* const* names, int count, int& idx,
                                  unsigned disabled_mask = 0 );

/**
 * @brief Exposes FileHandler's export-purpose enum inside the GUI namespace, so the
 * existing ExportKind::Screenshot / Plot / Csv spellings keep working.
 */
using PHOENIX::ExportKind;

/**
 * @brief Thin forwarder to FileHandler::exportDir; creates the purpose subfolder
 * (<outputPath>/{screenshots,plots,csv}/) lazily on first call.
 * @param[in] sys [const PHOENIX::SystemParameters&] Parameters supplying the output path.
 * @param[in] kind [ExportKind] Purpose of the export, which selects the subfolder.
 * @return [std::string] Absolute directory path.
 */
std::string exportDir( const PHOENIX::SystemParameters& sys, ExportKind kind );

/**
 * @brief "<window>_<matrix>_t<sim-time>_<kind>.<ext>", with @p t formatted "%.1f".
 * @param[in] window [const std::string&] Window family, for example "matrix".
 * @param[in] matrix [const std::string&] Matrix or series label.
 * @param[in] t [double] Simulation time, formatted with "%.1f".
 * @param[in] kind [const char*] Export kind, for example "heatmap".
 * @param[in] ext [const char*] File extension without the dot.
 * @return [std::string] The file name, without a directory.
 * @note Every component runs through stripImGuiId() then is sanitised to
 * [A-Za-z0-9+._-], so |, @, :, ( ) and spaces never reach a Windows filename.
 */
std::string exportFileName( const std::string& window, const std::string& matrix,
                            double t, const char* kind, const char* ext );

using PHOENIX::Analysis::uniqueExportPath; ///< "<dir>/<name>" with "_2", "_3", ... inserted before the extension while the target exists; defined once in analysis/csv.hpp.

/**
 * @brief Short-lived export-status line: set it when an export finishes, draw it every frame.
 * The message clears itself after about 5 s. One member per window replaces the former message and age pair.
 */
struct ExportStatus {
    std::string message; ///< Text shown under the export controls; empty when nothing is pending.
    float       age = 0.f; ///< Seconds since the message was set.

    /**
     * @brief Replaces the message and restarts its display time.
     * @param[in] text [std::string] New message.
     */
    void set( std::string text ) {
        message = std::move( text );
        age     = 0.f;
    }

    /**
     * @brief Draws the message as dim text and expires it after about 5 s; call once per frame.
     */
    void draw();
};

using PHOENIX::Analysis::writeCsvFile; ///< The single shared RFC-4180 CSV writer, defined in analysis/csv.hpp.

}

#endif
