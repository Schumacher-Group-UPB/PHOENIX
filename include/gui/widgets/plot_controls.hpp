#pragma once

/**
 * @file plot_controls.hpp
 * @brief Shared plot-window controls for the PHOENIX GUI.
 *
 * Every plot window (Matrix View, Time Evolution, Kymograph, the FFT popouts)
 * shares one implementation of its colormap combo, log/fix-range group,
 * autoscale toggle, history-window slider and FFT-recompute gate, so the
 * controls cannot drift apart between windows.
 *
 * Convention: every function returns true when the user changed something this
 * frame, matching gui_widgets.hpp. The `id` arguments scope ImGui widget ids
 * (ImGui::PushID) and must be unique per plot/window; callers that render the
 * same widget for several plots wrap each call in ImGui::PushID(plot_index).
 */

#ifdef SFML_RENDER

#include <chrono>
#include <span>
#include <string>

#include "imgui.h"
#include "implot.h"
#include "gui/widgets/gui_widgets.hpp"
#include "system/filehandler.hpp" // ExportKind — the definition of record

namespace PHOENIX {
struct SystemParameters;
}

namespace PHOENIX::Gui {

class ColormapStore;

/**
 * @brief Per-axis autoscale ("Auto X" / "Auto Y").
 *
 * A single flag cannot express "follow the scrolling time axis but let me zoom
 * the value axis": any manual zoom would be overwritten, or turning follow off
 * would freeze both axes.
 */
struct AxisFollow {
    bool x = true; ///< follow the X axis.
    bool y = true; ///< follow the Y axis.
};

/**
 * @brief Two small toggle buttons, "Auto X" and "Auto Y", drawn with toggleButton().
 * Returns true if either changed. `id` must be unique per plot.
 */
[[nodiscard]] bool autoscaleButtons( const char* id, AxisFollow& f );

/** @brief OR the ImPlotAxisFlags_AutoFit bit into the flags for each following axis. */
void applyAxisFollow( const AxisFollow& f, ImPlotAxisFlags& x_flags, ImPlotAxisFlags& y_flags );

/**
 * @brief Call INSIDE BeginPlot/EndPlot, after the plot content.
 * Clears f.x and/or f.y when the user actually manipulated that axis this frame.
 *
 * Rules:
 *   - drag or wheel while only the X-axis region is hovered  -> clear f.x
 *   - drag or wheel while only the Y-axis region is hovered  -> clear f.y
 *   - drag or wheel over the plot body                       -> clear both (2-D pan/zoom)
 *   - double-click on the plot body re-enables both (ImPlot already resets the
 *     view on double-click; re-arming follow matches that)
 */
void breakFollowOnInteraction( AxisFollow& f );

// Usage pattern:
//
//   ImPlotAxisFlags xf = 0, yf = 0;
//   applyAxisFollow( follow, xf, yf );
//   if ( ImPlot::BeginPlot( "##id", size ) ) {
//       ImPlot::SetupAxes( "x (um)", "value", xf, yf );
//       /* ... plot content ... */
//       breakFollowOnInteraction( follow );
//       ImPlot::EndPlot();
//   }
//
// Do NOT use SetupAxisLimits(..., ImPlotCond_Always) for autoscale — that
// fights the user's zoom. Use ImPlotAxisFlags_AutoFit.

/** @brief Scale controls: log / fixed range / colormap. */
struct ScaleControls {
    bool  log       = false; ///< log10 display transform.
    bool  fix_range = false; ///< use a fixed value range.
    float vmin      = 0.f;   ///< fixed range lower bound.
    float vmax      = 1.f;   ///< fixed range upper bound.
    int   colormap  = -1;    ///< -1 = auto (matches ColormapStore convention)
};

/** @brief Which controls scaleControlsRow() shows. */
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
 */
[[nodiscard]] bool scaleControlsRow( const char* id, const ColormapStore& colormaps,
                                     ScaleControls& s, unsigned show_mask = ScaleShowAll );

/** @brief History-window control: buffer sizing with ×2 / ÷2. */
struct HistoryWindowControl {
    int window = 1024; ///< samples shown / fed to the FFT ("Window: N", or "All" at max)
    int max    = 1024; ///< ring-buffer capacity
};

/**
 * @brief Renders:  [====== Window: 512 ======]  [ Max: 1024 ]  [ ×2 ]  [ ÷2 ]
 * There is NO absolute ceiling: the capacity is bounded only by memory / the
 * int range. The ×2 button saturates at INT_MAX (guard against overflow) so it
 * never runs out; the display Window slider's range is [kMinHistoryWindow, max].
 * The lower clamp is kMinHistoryWindow (10). Returns true if window or max changed.
 *
 * @p slider_width is passed straight to SetNextItemWidth: negative means "fill to
 * the right edge minus that amount" (the default, greedy behaviour); a positive
 * value pins the slider to a fixed width, which a compact card wants so the row
 * does not stretch across the window.
 */
[[nodiscard]] bool historyWindowRow( const char* id, HistoryWindowControl& h,
                                     float slider_width = -205.f );

/**
 * @brief The "Max: N  [×2]  [÷2]" capacity widget of historyWindowRow, isolated so a
 * ring buffer whose capacity is independent of a display window — e.g. the
 * envelope histories — reuses the exact drag-or-edit + ×2/÷2 behaviour.
 * Renders under the CALLER's current PushID scope, exactly as it appears inside
 * historyWindowRow: `cap` has no hard ceiling (only the int overflow guard, so
 * the ×2 button saturates at INT_MAX and the ÷2 button floors at the shared
 * min/2 floor). Returns true if `cap` changed.
 */
[[nodiscard]] bool bufferCapRow( int& cap );

/**
 * @brief "<used>/<cap> elements · ≈ <size>" memory text for a ring-buffer readout.
 * `elements` is the stored element count, `cap` the configured per-series
 * capacity, `bytes` the total stored bytes (summed over the profiled buffers).
 */
std::string bufferMemoryText( std::size_t elements, std::size_t bytes, int cap );

/** @brief FFT recompute cadence. */
struct FftCadence {
    float interval_s  = 0.5f;  ///< wall-clock seconds between recomputes
    bool  every_frame = false; ///< ignore interval_s, recompute every frame
};

using FftClock     = std::chrono::steady_clock; ///< clock used for FFT cadence.
using FftTimePoint = FftClock::time_point;      ///< a point on FftClock.

/** @brief Renders:  [ ] Every frame   [==== Recompute: 0.50 s ====] */
[[nodiscard]] bool fftCadenceRow( const char* id, FftCadence& c );

/**
 * @brief Returns true when the FFT should be recomputed now, and updates `last` when
 * it does. `force` covers "the underlying data window moved" and "the cache is
 * empty".
 */
[[nodiscard]] bool fftCadenceDue( const FftCadence& c, FftTimePoint& last, bool force );

/** @brief One component toggle's label and colour. */
struct CompInfo {
    const char* suffix; ///< "|z|", "|z|²", "Re", "Im", "arg", "z"
    ImVec4      col;    ///< the component's curve colour.
};

/** @brief Backwards-compatible alias for CompInfo. */
using CompDesc = CompInfo;

/** @brief Bitset of the selectable components, in the order of standardComponents(). */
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
 */
std::span<const CompInfo> standardComponents();

/**
 * @brief Horizontal row of colour-coded checkboxes.
 * @param allowed_mask hides bits that do not apply (e.g. CompZ / CompArg for a
 *                     real matrix).
 * @param prefix       optional leading label such as "FFT:".
 */
[[nodiscard]] bool componentToggleRow( const char* id, unsigned& mask,
                                       unsigned allowed_mask = 0xFFFFFFFFu,
                                       const char* prefix   = nullptr );

/**
 * @brief Single-letter toggles (a, ², R, I, φ, z) with the same colours and full-word
 * tooltips, for the collapsed point cards.
 */
[[nodiscard]] bool componentToggleRowCompact( const char* id, unsigned& mask,
                                              unsigned allowed_mask = 0xFFFFFFFFu );

/**
 * @brief Begins a labelled toolbar group: a small dimmed caption (ImGui::TextDisabled
 * at normal size — the project has no small-font helper) with the controls on
 * one line beneath it. Must be paired with endToolbarGroup().
 */
void beginToolbarGroup( const char* label );

/** @brief Ends a group opened with beginToolbarGroup(). */
void endToolbarGroup();

/**
 * @brief Vertical separator between two groups, with symmetric ItemSpacing
 * padding. Pass the label of the NEXT group so the separator can wrap to a new
 * row first when that group would not fit (instead of letting it clip); pass
 * nullptr when no wrap should be considered.
 */
void toolbarSeparator( const char* next_label = nullptr );

/**
 * @brief Call BEFORE a group when you know its width: starts a new toolbar row if the
 * group would not fit in the remaining content width. Normal toolbar flow does
 * not need this — precede each group with toolbarSeparator(next_label), which
 * wraps using the group's measured width — but exact-width callers may use it.
 */
void toolbarGroupBreakIfNeeded( float estimated_width );

/**
 * @brief Draggable horizontal splitter between a pane above and a pane below.
 *
 * Draws a full-width 6px grab strip with an NS-resize cursor and a divider line.
 * @p pane_h is the height of the pane on the far side of the line: the pane
 * ABOVE by default (dragging down grows it), or the pane BELOW when
 * @p pane_below is true (dragging down shrinks it). Clamped to [min_h, max_h]
 * (max_h <= min_h means only the lower bound applies). Returns true while the
 * splitter is being dragged.
 */
[[nodiscard]] bool draggableSplitterV( const char* id, float& pane_h, float min_h, float max_h,
                                       bool pane_below = false );

/**
 * @brief Drag-or-edit numeric input. `speed = 0.f` picks automatically:
 * max(|*v|, 1) * 0.01, so amplitudes drag sensibly regardless of magnitude.
 * `min == max` means unbounded. (Unbounded uses the widest representable range
 * rather than a (0,0)+AlwaysClamp, which vendored ImGui would fold into
 * ClampZeroRange and lock the value at 0.)
 *
 * The per-pixel speed ramps up with the total mouse travel while dragging, so a
 * small nudge is fine and a long sweep covers ground; holding Shift divides the
 * speed by ten for precise edits. Parameter rows pass an explicit speed derived
 * from the descriptor (see ParameterDescriptor::step), which overrides the auto
 * fallback for the starting speed.
 *
 * EXCLUSION LIST — where plain typed input stays correct, because dragging is
 * meaningless or dangerous. Do NOT convert these (editParameterValue() in
 * gui_widgets.cpp enforces the first three):
 *   - text and path fields (workspace path, file names, labels);
 *   - grid size --N, system size --L, --solver subgrid (exact structural values;
 *     marked structural / requires_restart in the parameter registry);
 *   - anything the parameter registry marks structural == true or
 *     requires_restart == true;
 *   - seeds (--seed) and enum-like integers (combo-backed choices).
 */
[[nodiscard]] bool dragOrEditFloat ( const char* label, float*  v, float speed, float  min, float  max,
                                     const char* fmt = "%.4f" );
[[nodiscard]] bool dragOrEditDouble( const char* label, double* v, float speed, double min, double max,
                                     const char* fmt = "%.4f" );
[[nodiscard]] bool dragOrEditInt   ( const char* label, int*    v, float speed, int    min, int    max,
                                     const char* fmt = "%d" );

/**
 * @brief Emit ONE two-column table row: the label in column 0, a full-width field in
 * column 1 (drag-or-edit unless noted). The caller owns the BeginTable/EndTable
 * — use ImGuiTableFlags_SizingStretchProp plus a fixed-width label column — and
 * calls the helpers in row order. The `id` argument is the field's ImGui id and
 * must be unique within the window (the helpers do NOT push an id stack), so
 * pre-existing ids like "##amp" keep working byte-for-byte.
 *
 * The label is plain TextUnformatted in column 0 (the caller may right-align by
 * choosing the column width); a field that needs extra widgets in the label
 * column (e.g. a link toggle) renders its own row instead of using these.
 */
[[nodiscard]] bool tableFloatRow( const char* label, const char* id, float& v,
                                  const char* fmt = "%.4f" );

/** @brief Int table row; see tableFloatRow(). */
[[nodiscard]] bool tableIntRow( const char* label, const char* id, int& v );

/** @brief Combo table row; `idx` is the selected entry. */
[[nodiscard]] bool tableComboRow( const char* label, const char* id,
                                  const char* const* items, int count, int& idx );

/** @brief Radio-button table row; `names`/`count`/`idx` passed straight to radioRow(). */
[[nodiscard]] bool tableRadioRow( const char* label, const char* id,
                                  const char* const* names, int count, int& idx,
                                  unsigned disabled_mask = 0 );

/**
 * @brief The export-purpose enum is defined once, on FileHandler
 * (system/filehandler.hpp); this using-declaration exposes it inside the GUI
 * namespace so the existing ExportKind::Screenshot / Plot / Csv spellings keep
 * working unchanged.
 */
using PHOENIX::ExportKind;

/**
 * @brief Thin forwarder to FileHandler::exportDir; creates the purpose
 * subfolder (<outputPath>/{screenshots,plots,csv}/) lazily on first call.
 */
std::string exportDir( const PHOENIX::SystemParameters& sys, ExportKind kind );

/**
 * @brief "<window>_<matrix>_t<sim-time>_<kind>.<ext>", every component run through
 * stripImGuiId() then sanitised to [A-Za-z0-9+._-], so characters like |, @,
 * :, ( ) and spaces never reach a Windows filename. `t` is formatted "%.1f".
 */
std::string exportFileName( const std::string& window, const std::string& matrix,
                            double t, const char* kind, const char* ext );

/**
 * @brief "<dir>/<name>" with collision avoidance: if the target exists, "_2", "_3", …
 * is inserted before the extension, so two exports at the same simulation time
 * never silently overwrite one another.
 */
std::string uniqueExportPath( const std::string& dir, const std::string& fname );

/**
 * @brief Render a short-lived export-status line under the enclosing control. `age` is
 * a per-window float kept by the caller; it is advanced here each frame and the
 * message clears itself after ~5 s.
 */
void exportStatusLine( std::string& msg, float& age );

/**
 * @brief Write a CSV table (`header` then one line per `rows` entry) to `path`.
 * The single shared CSV byte-writer: every GUI export routes through this to
 * avoid hand-rolled fopen/fprintf/fclose and to get consistent RFC-4180 quoting
 * (a field is wrapped in quotes when it contains a comma, quote, newline or CR;
 * embedded quotes are doubled). Returns false when the file cannot be opened.
 */
bool writeCsvFile( const std::string& path,
                   const std::vector<std::string>& header,
                   const std::vector<std::vector<std::string>>& rows );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
