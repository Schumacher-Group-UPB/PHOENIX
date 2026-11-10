#pragma once

/**
 * @file plot_controls.hpp
 * @brief Shared plot-window controls, so they cannot drift apart between windows.
 */

#ifdef SFML_RENDER

#include <chrono>
#include <span>
#include <string>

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
 * @param[in] id [const char*] TODO
 * @param[in,out] f [AxisFollow&] TODO
 * @return [bool] TODO
 */
[[nodiscard]] bool autoscaleButtons( const char* id, AxisFollow& f );

/**
 * @brief OR the ImPlotAxisFlags_AutoFit bit into the flags for each following axis.
 * @param[in] f [const AxisFollow&] TODO
 * @param[in,out] x_flags [ImPlotAxisFlags&] TODO
 * @param[in,out] y_flags [ImPlotAxisFlags&] TODO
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
 * @param[in,out] f [AxisFollow&] TODO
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
 * @param[in] id [const char*] TODO
 * @param[in] colormaps [const ColormapStore&] TODO
 * @param[in,out] s [ScaleControls&] TODO
 * @param[in] ScaleShowAll [unsigned show_mask =] TODO
 * @return [bool] TODO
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
 * [kMinHistoryWindow, max].
 *
 * A reader who was at "All" stays at "All" when the capacity changes, which is the intuitive
 * behaviour when doubling.
 * @param[in] id [const char*] TODO
 * @param[in,out] h [HistoryWindowControl&] TODO
 * @param[in] slider_width [float] TODO
 * @return [bool] TODO
 * @p slider_width goes straight to SetNextItemWidth: negative means "fill to the
 * right edge minus that amount"; a positive value pins the slider to a fixed width.
 */
[[nodiscard]] bool historyWindowRow( const char* id, HistoryWindowControl& h,
                                     float slider_width = -205.f );

/**
 * @brief The "Max: N  [×2]  [÷2]" capacity widget of historyWindowRow, isolated so a
 * ring buffer whose capacity is independent of a display window can reuse it.
 *
 * Renders under the caller's current PushID scope. @p cap has no hard ceiling: ×2
 * saturates at INT_MAX and ÷2 floors at the shared min/2 floor.
 * There is no hard ceiling: capacity is bounded only by memory and the int range, so ×2 saturates at
 * INT_MAX and ÷2 floors at kMinMaxDiv2.
 * @param[in,out] cap [int&] TODO
 * @return [bool] TODO
 */
[[nodiscard]] bool bufferCapRow( int& cap );

/**
 * @brief "<used>/<cap> elements · ≈ <size>" memory text for a ring-buffer readout.
 * @param[in] elements [std::size_t] TODO
 * @param[in] bytes [std::size_t] TODO
 * @param[in] cap [int] TODO
 * @return [std::string] TODO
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
 * @brief TODO
 */
using FftClock     = std::chrono::steady_clock; ///< clock used for FFT cadence.
/**
 * @brief TODO
 */
using FftTimePoint = FftClock::time_point;      ///< a point on FftClock.

/**
 * @brief Renders:  [ ] Every frame   [==== Recompute: 0.50 s ====]
 * @param[in] id [const char*] TODO
 * @param[in,out] c [FftCadence&] TODO
 * @return [bool] TODO
 */
[[nodiscard]] bool fftCadenceRow( const char* id, FftCadence& c );

/**
 * @brief Returns true when the FFT should be recomputed now, updating @p last when it
 * does. @p force covers "the data window moved" and "the cache is empty".
 * @param[in] c [const FftCadence&] TODO
 * @param[in,out] last [FftTimePoint&] TODO
 * @param[in] force [bool] TODO
 * @return [bool] TODO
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
 * @return [std::span<const CompInfo>] TODO
 */
std::span<const CompInfo> standardComponents();

/**
 * @brief Component row with an optional leading label such as "FFT:".
 * @param[in] id [const char*] TODO
 * @param[in,out] mask [unsigned&] TODO
 * @param[in] allowed_mask [unsigned] hides bits that do not apply (e.g. CompZ for a real matrix).
 * @param[in] prefix [const char*] optional leading label such as "FFT:".
 * @return [bool] TODO
 */
[[nodiscard]] bool componentToggleRow( const char* id, unsigned& mask,
                                       unsigned allowed_mask = 0xFFFFFFFFu,
                                       const char* prefix   = nullptr );

/**
 * @brief Single-letter toggles (a, ², R, I, φ, z) with the same colours and full-word
 * tooltips, for the collapsed point cards.
 * @param[in] id [const char*] TODO
 * @param[in,out] mask [unsigned&] TODO
 * @param[in] allowed_mask [unsigned] TODO
 * @return [bool] TODO
 */
[[nodiscard]] bool componentToggleRowCompact( const char* id, unsigned& mask,
                                              unsigned allowed_mask = 0xFFFFFFFFu );

/**
 * @brief Begins a labelled toolbar group: a small dimmed caption (ImGui::TextDisabled
 * at normal size — the project has no small-font helper) with the controls on
 * one line beneath it. Must be paired with endToolbarGroup().
 * The first group of a row defines the row top; wrapping is owned by toolbarSeparator(), which runs
 * before this and leaves the cursor on the next row's first line.
 * @param[in] label [const char*] TODO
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
 * @brief Starts a new toolbar row if the group would not fit in the remaining width.
 * @param[in] estimated_width [float] TODO
 * @note Only for callers that already know the group's width; normal flow precedes each
 * group with toolbarSeparator(next_label), which wraps on the measured width.
 */
void toolbarGroupBreakIfNeeded( float estimated_width );

/**
 * @brief Draggable horizontal splitter between a pane above and a pane below.
 *
 * Draws a full-width 6px grab strip with an NS-resize cursor and a divider line.
 * @param[in] id [const char*] TODO
 * @param[in,out] pane_h [float&] TODO
 * @param[in] min_h [float] TODO
 * @param[in] max_h [float] TODO
 * @param[in] pane_below [bool] TODO
 * @return [bool] TODO
 * @p pane_h is the height of the pane on the far side of the line: the pane ABOVE by
 * default (dragging down grows it), or the pane BELOW when @p pane_below is true.
 * Clamped to [min_h, max_h]; max_h <= min_h means only the lower bound applies.
 * @note The hit box is clamped to at least 1 px wide: ImGui asserts on a zero-size item, and the
 * content width is zero for a frame when the host pane is squeezed shut.
 */
[[nodiscard]] bool draggableSplitterV( const char* id, float& pane_h, float min_h, float max_h,
                                       bool pane_below = false );

/**
 * @brief Drag-or-edit float field; a zero @p speed picks max(|*v|, 1) * 0.01.
 * Unbounded uses the widest representable range rather than (0,0)+AlwaysClamp, which
 * vendored ImGui folds into ClampZeroRange and would lock the value at 0.
 * @param[in] label [const char*] TODO
 * @param[in,out] v [float*] TODO
 * @param[in] speed [float] TODO
 * @param[in] min [float] TODO
 * @param[in] max [float] TODO
 * @param[in] fmt [const char*] TODO
 * @return [bool] TODO
 * @p speed = 0.f picks max(|*v|, 1) * 0.01 for the starting speed, so amplitudes drag
 * sensibly regardless of magnitude. @p min == @p max means unbounded. The per-pixel
 * step ramps up with total mouse travel while dragging, and Shift divides it by ten
 * for precise edits.
 * @note Do NOT convert fields where dragging is meaningless or dangerous: text and
 * path fields, structural values (grid size --N, system size --L, --solver subgrid),
 * anything the parameter registry marks structural or requires_restart, and seeds or
 * combo-backed integers.
 * @note @p min == @p max means unbounded.
 */
[[nodiscard]] bool dragOrEditFloat ( const char* label, float*  v, float speed, float  min, float  max,
                                     const char* fmt = "%.4f" );
/**
 * @brief Drag-or-edit float field; a zero @p speed picks max(|*v|, 1) * 0.01.
 * Unbounded uses the widest representable range rather than (0,0)+AlwaysClamp, which
 * vendored ImGui folds into ClampZeroRange and would lock the value at 0.
 * @param[in] label [const char*] TODO
 * @param[in,out] v [double*] TODO
 * @param[in] speed [float] TODO
 * @param[in] min [double] TODO
 * @param[in] max [double] TODO
 * @param[in] fmt [const char*] TODO
 * @return [bool] TODO
 * @p speed = 0.f picks max(|*v|, 1) * 0.01 for the starting speed, so amplitudes drag
 * sensibly regardless of magnitude. @p min == @p max means unbounded. The per-pixel
 * step ramps up with total mouse travel while dragging, and Shift divides it by ten
 * for precise edits.
 * @note Do NOT convert fields where dragging is meaningless or dangerous: text and
 * path fields, structural values (grid size --N, system size --L, --solver subgrid),
 * anything the parameter registry marks structural or requires_restart, and seeds or
 * combo-backed integers.
 * @note @p min == @p max means unbounded.
 */
[[nodiscard]] bool dragOrEditDouble( const char* label, double* v, float speed, double min, double max,
                                     const char* fmt = "%.4f" );
/**
 * @brief Drag-or-edit float field; a zero @p speed picks max(|*v|, 1) * 0.01.
 * Unbounded uses the widest representable range rather than (0,0)+AlwaysClamp, which
 * vendored ImGui folds into ClampZeroRange and would lock the value at 0.
 * @param[in] label [const char*] TODO
 * @param[in,out] v [int*] TODO
 * @param[in] speed [float] TODO
 * @param[in] min [int] TODO
 * @param[in] max [int] TODO
 * @param[in] fmt [const char*] TODO
 * @return [bool] TODO
 * @p speed = 0.f picks max(|*v|, 1) * 0.01 for the starting speed, so amplitudes drag
 * sensibly regardless of magnitude. @p min == @p max means unbounded. The per-pixel
 * step ramps up with total mouse travel while dragging, and Shift divides it by ten
 * for precise edits.
 * @note Do NOT convert fields where dragging is meaningless or dangerous: text and
 * path fields, structural values (grid size --N, system size --L, --solver subgrid),
 * anything the parameter registry marks structural or requires_restart, and seeds or
 * combo-backed integers.
 * @note @p min == @p max means unbounded.
 */
[[nodiscard]] bool dragOrEditInt   ( const char* label, int*    v, float speed, int    min, int    max,
                                     const char* fmt = "%d" );

/**
 * @brief Emit ONE two-column table row: the label in column 0, a full-width field in
 * column 1 (drag-or-edit unless noted).
 *
 * The caller owns the BeginTable/EndTable and calls the helpers in row order. @p id is
 * the field's ImGui id and must be unique within the window; the helpers do NOT push an
 * id stack.
 * @param[in] label [const char*] TODO
 * @param[in] id [const char*] TODO
 * @param[in,out] v [float&] TODO
 * @param[in] fmt [const char*] TODO
 * @return [bool] TODO
 * @note The label is plain TextUnformatted in column 0. A field that needs extra widgets
 * in the label column renders its own row instead of using these.
 */
[[nodiscard]] bool tableFloatRow( const char* label, const char* id, float& v,
                                  const char* fmt = "%.4f" );

/**
 * @brief Int table row; see tableFloatRow().
 * @param[in] label [const char*] TODO
 * @param[in] id [const char*] TODO
 * @param[in,out] v [int&] TODO
 * @return [bool] TODO
 */
[[nodiscard]] bool tableIntRow( const char* label, const char* id, int& v );

/**
 * @brief Combo table row; `idx` is the selected entry.
 * @param[in] label [const char*] TODO
 * @param[in] id [const char*] TODO
 * @param[in] items [const char* const*] TODO
 * @param[in] count [int] TODO
 * @param[in,out] idx [int&] TODO
 * @return [bool] TODO
 */
[[nodiscard]] bool tableComboRow( const char* label, const char* id,
                                  const char* const* items, int count, int& idx );

/**
 * @brief Radio-button table row; `names`/`count`/`idx` passed straight to radioRow().
 * @param[in] label [const char*] TODO
 * @param[in] id [const char*] TODO
 * @param[in] names [const char* const*] TODO
 * @param[in] count [int] TODO
 * @param[in,out] idx [int&] TODO
 * @param[in] disabled_mask [unsigned] TODO
 * @return [bool] TODO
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
 * @param[in] sys [const PHOENIX::SystemParameters&] TODO
 * @param[in] kind [ExportKind] TODO
 * @return [std::string] TODO
 */
std::string exportDir( const PHOENIX::SystemParameters& sys, ExportKind kind );

/**
 * @brief "<window>_<matrix>_t<sim-time>_<kind>.<ext>", with @p t formatted "%.1f".
 * @param[in] window [const std::string&] TODO
 * @param[in] matrix [const std::string&] TODO
 * @param[in] t [double] TODO
 * @param[in] kind [const char*] TODO
 * @param[in] ext [const char*] TODO
 * @return [std::string] TODO
 * @note Every component runs through stripImGuiId() then is sanitised to
 * [A-Za-z0-9+._-], so |, @, :, ( ) and spaces never reach a Windows filename.
 */
std::string exportFileName( const std::string& window, const std::string& matrix,
                            double t, const char* kind, const char* ext );

/**
 * @brief "<dir>/<name>" with collision avoidance: "_2", "_3", … are inserted before the
 * extension when the target exists, so two exports at the same simulation time never
 * overwrite one another.
 * @param[in] dir [const std::string&] TODO
 * @param[in] fname [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string uniqueExportPath( const std::string& dir, const std::string& fname );

/**
 * @brief Render a short-lived export-status line under the enclosing control.
 * @param[in,out] msg [std::string&] per-window message, kept by the caller.
 * @param[in,out] age [float&] per-window float kept by the caller; advanced here each frame.
 * The message clears itself after ~5 s.
 */
void exportStatusLine( std::string& msg, float& age );

/**
 * @brief Write a CSV table (@p header then one line per @p rows entry) to @p path.
 *
 * The single shared CSV byte-writer, so every export gets consistent RFC-4180 quoting:
 * a field is quoted when it contains a comma, quote, newline or CR, and embedded quotes
 * are doubled.
 * @param[in] path [const std::string&] TODO
 * @param[in] header [const std::vector<std::string>&] TODO
 * @param[in] rows [const std::vector<std::vector<std::string>>&] TODO
 * @return [bool] false when the file cannot be opened.
 */
bool writeCsvFile( const std::string& path,
                   const std::vector<std::string>& header,
                   const std::vector<std::vector<std::string>>& rows );

}

#endif
