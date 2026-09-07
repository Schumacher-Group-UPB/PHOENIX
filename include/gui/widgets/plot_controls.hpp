#pragma once

// Shared plot-window controls for the PHOENIX GUI.
//
// Every plot window (Matrix View, Time Evolution, Kymograph, the FFT popouts)
// used to re-implement its own colormap combo, log/fix-range group, autoscale
// toggle, history-window slider and FFT-recompute gate, and they drifted apart:
// the line cut has no autoscale and no axes, the Kymograph has a single
// combined "Auto-Axes" that makes zooming impossible, Time Evolution has an
// inline FFT while the Kymograph pops its FFTs out, and the ×2/÷2 buffer
// buttons exist nowhere. This module is the single source for all of them;
// subplans 02-05 migrate the windows onto it.
//
// Convention: every function returns true when the user changed something this
// frame, matching gui_widgets.hpp. The `id` arguments scope ImGui widget ids
// (ImGui::PushID) and must be unique per plot/window; callers that render the
// same widget for several plots wrap each call in ImGui::PushID(plot_index).

#ifdef SFML_RENDER

#include <chrono>
#include <span>
#include <string>

#include "imgui.h"
#include "implot.h"
#include "gui/widgets/gui_widgets.hpp"
#include "system/filehandler.hpp" // ExportKind (subplan 10) — the definition of record

namespace PHOENIX {
struct SystemParameters;
}

namespace PHOENIX::Gui {

class ColormapStore;

// ---------------------------------------------------------------------------
// 1. Per-axis autoscale ("Auto X" / "Auto Y")
// ---------------------------------------------------------------------------
// Replaces the single `follow` bool that TrackedCut::main_follow /
// sfft_follow / tfft_follow and TrackedPointsWindow::autoscale_ts_ /
// autoscale_fft_ use today. A single flag is why the user cannot zoom into a
// Kymo FFT: any manual zoom immediately gets overwritten, or turning follow
// off freezes both axes including the scrolling time axis.
struct AxisFollow {
    bool x = true;
    bool y = true;
};

// Two small toggle buttons, "Auto X" and "Auto Y", drawn with toggleButton().
// Returns true if either changed. `id` must be unique per plot.
[[nodiscard]] bool autoscaleButtons( const char* id, AxisFollow& f );

// OR the ImPlotAxisFlags_AutoFit bit into the flags for each following axis.
void applyAxisFollow( const AxisFollow& f, ImPlotAxisFlags& x_flags, ImPlotAxisFlags& y_flags );

// Call INSIDE BeginPlot/EndPlot, after the plot content.
// Clears f.x and/or f.y when the user actually manipulated that axis this frame.
//
// Rules:
//   - drag or wheel while only the X-axis region is hovered  -> clear f.x
//   - drag or wheel while only the Y-axis region is hovered  -> clear f.y
//   - drag or wheel over the plot body                       -> clear both (2-D pan/zoom)
//   - double-click on the plot body re-enables both (ImPlot already resets the
//     view on double-click; re-arming follow matches that)
void breakFollowOnInteraction( AxisFollow& f );

// Usage pattern (copy into subplans 02-04):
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

// ---------------------------------------------------------------------------
// 2. Scale controls: log / fixed range / colormap
// ---------------------------------------------------------------------------
struct ScaleControls {
    bool  log       = false;
    bool  fix_range = false;
    float vmin      = 0.f;
    float vmax      = 1.f;
    int   colormap  = -1; // -1 = auto (matches ColormapStore convention)
};

enum ScaleControlBits : unsigned {
    ScaleShowLog      = 1u << 0,
    ScaleShowFixRange = 1u << 1, // implies the min/max inputs when fix_range is on
    ScaleShowColormap = 1u << 2,
    ScaleShowAll      = 0xFFFFFFFFu,
};

// One horizontal row: Log | Fix range [min max] | colormap combo. The min/max
// inputs appear only while fix_range is true and use dragOrEditFloat (below).
// The colormap combo delegates to ColormapStore::combo() — the same selector
// the existing windows use — never a local copy.
[[nodiscard]] bool scaleControlsRow( const char* id, const ColormapStore& colormaps,
                                     ScaleControls& s, unsigned show_mask = ScaleShowAll );

// ---------------------------------------------------------------------------
// 3. History-window control: buffer sizing with ×2 / ÷2
// ---------------------------------------------------------------------------
struct HistoryWindowControl {
    int window = 1024; // samples shown / fed to the FFT ("Window: N", or "All" at max)
    int max    = 1024; // ring-buffer capacity
};

// Renders:  [====== Window: 512 ======]  [ Max: 1024 ]  [ ×2 ]  [ ÷2 ]
// There is NO absolute ceiling: the capacity is bounded only by memory / the
// int range. The ×2 button saturates at INT_MAX (guard against overflow) so it
// never runs out; the display Window slider's range is [kMinHistoryWindow, max].
// The lower clamp is kMinHistoryWindow (10). Returns true if window or max changed.
[[nodiscard]] bool historyWindowRow( const char* id, HistoryWindowControl& h );

// The "Max: N  [×2]  [÷2]" capacity widget of historyWindowRow, isolated so a
// ring buffer whose capacity is independent of a display window — e.g. the
// envelope histories — reuses the exact drag-or-edit + ×2/÷2 behaviour (D-A2-17).
// Renders under the CALLER's current PushID scope, exactly as it appears inside
// historyWindowRow: `cap` has no hard ceiling (only the int overflow guard, so
// the ×2 button saturates at INT_MAX and the ÷2 button floors at the shared
// min/2 floor). Returns true if `cap` changed.
[[nodiscard]] bool bufferCapRow( int& cap );

// "<used>/<cap> elements · ≈ <size>" memory text for a ring-buffer readout.
// `elements` is the stored element count, `cap` the configured per-series
// capacity, `bytes` the total stored bytes (summed over the profiled buffers).
std::string bufferMemoryText( std::size_t elements, std::size_t bytes, int cap );

// Note for subplans 03/04: histWindowSlider() in gui_widgets.hpp is NOT
// deleted as part of this migration — the Overview window still calls it
// (source/gui/windows/overview_window.cpp:187,259). It can be retired only
// when every remaining caller is gone.

// ---------------------------------------------------------------------------
// 4. FFT recompute cadence
// ---------------------------------------------------------------------------
struct FftCadence {
    float interval_s  = 0.5f;  // wall-clock seconds between recomputes
    bool  every_frame = false; // ignore interval_s, recompute every frame
};

using FftClock     = std::chrono::steady_clock;
using FftTimePoint = FftClock::time_point;

// Renders:  [ ] Every frame   [==== Recompute: 0.50 s ====]
[[nodiscard]] bool fftCadenceRow( const char* id, FftCadence& c );

// Returns true when the FFT should be recomputed now, and updates `last` when
// it does. `force` covers "the underlying data window moved" and "the cache is
// empty".
[[nodiscard]] bool fftCadenceDue( const FftCadence& c, FftTimePoint& last, bool force );

// ---------------------------------------------------------------------------
// 5. Colour-coded component toggles
// ---------------------------------------------------------------------------
// The component table currently duplicated between
// tracked_points_window.cpp (kComps, six entries) and the line-cut checkboxes
// in matrix_panel_window.cpp. CompInfo keeps the exact field set of the legacy
// struct so subplan 04's migration is an include change, not a rename.
struct CompInfo {
    const char* suffix; // "|z|", "|z|²", "Re", "Im", "arg", "z"
    ImVec4      col;
};
using CompDesc = CompInfo;

enum CompBits : unsigned {
    CompAbs  = 1u << 0,
    CompAbs2 = 1u << 1,
    CompRe   = 1u << 2,
    CompIm   = 1u << 3,
    CompArg  = 1u << 4,
    CompZ    = 1u << 5, // complex-input FFT; only meaningful for complex matrices
};

// The canonical table, in CompBits order, defined once in plot_controls.cpp.
// Colours match the legacy kComps table exactly (white, gray, green, orange,
// cyan, gold) so nothing changes visually.
std::span<const CompInfo> standardComponents();

// Horizontal row of colour-coded checkboxes.
// `allowed_mask` hides bits that do not apply (e.g. CompZ / CompArg for a real
// matrix). `prefix` is an optional leading label such as "FFT:".
[[nodiscard]] bool componentToggleRow( const char* id, unsigned& mask,
                                       unsigned allowed_mask = 0xFFFFFFFFu,
                                       const char* prefix   = nullptr );

// Single-letter toggles (a, ², R, I, φ, z) with the same colours and full-word
// tooltips. Used by subplan 04's collapsed point cards.
[[nodiscard]] bool componentToggleRowCompact( const char* id, unsigned& mask,
                                              unsigned allowed_mask = 0xFFFFFFFFu );

// ---------------------------------------------------------------------------
// 6. Toolbar grouping (used by subplan 02's Matrix View toolbar)
// ---------------------------------------------------------------------------
// Begins a labelled group: a small dimmed caption (ImGui::TextDisabled at
// normal size — the project has no small-font helper) with the controls on one
// line beneath it. Must be paired with endToolbarGroup().
void beginToolbarGroup( const char* label );
void endToolbarGroup();

// Vertical separator between two groups, with symmetric ItemSpacing padding.
void toolbarSeparator();

// Call BEFORE a group when you know its width: starts a new toolbar row if the
// group would not fit in the remaining content width. beginToolbarGroup calls
// this internally with a caption-width estimate; exact-width callers use this
// directly.
void toolbarGroupBreakIfNeeded( float estimated_width );

// ---------------------------------------------------------------------------
// 7. Drag-or-edit numeric inputs
// ---------------------------------------------------------------------------
// The behaviour the user asked to spread across the GUI: drag to change,
// double-click to edit. ImGui's DragXxx already supports double-click text
// entry natively, and setting ImGui::GetIO().ConfigDragClickToInputText = true
// once at GUI init additionally turns a plain click-release (without moving)
// into the text-entry gesture. These wrappers keep the drag widget uniform.
//
// `speed = 0.f` picks automatically: max(|*v|, 1) * 0.01, so amplitudes drag
// sensibly regardless of magnitude.
// `min == max` means unbounded. (The plan's original "pass 0,0" is NOT used:
// vendored ImGui's ImGuiSliderFlags_AlwaysClamp folds in ClampZeroRange, so
// (0,0)+AlwaysClamp locks the value at 0. Unbounded uses the widest representable
// range instead, which is indistinguishable from no clamp.)
//
// EXCLUSION LIST — where plain typed input stays correct, because dragging is
// meaningless or dangerous. Do NOT convert these (editParameterValue() in
// gui_widgets.cpp enforces the first three):
//   - text and path fields (workspace path, file names, labels);
//   - grid size --N, system size --L, --subgrids (exact structural values;
//     marked structural / requires_restart in the parameter registry);
//   - anything the parameter registry marks structural == true or
//     requires_restart == true;
//   - seeds (--seed) and enum-like integers (combo-backed choices).
[[nodiscard]] bool dragOrEditFloat ( const char* label, float*  v, float speed, float  min, float  max,
                                     const char* fmt = "%.4f" );
[[nodiscard]] bool dragOrEditDouble( const char* label, double* v, float speed, double min, double max,
                                     const char* fmt = "%.4f" );
[[nodiscard]] bool dragOrEditInt   ( const char* label, int*    v, float speed, int    min, int    max,
                                     const char* fmt = "%d" );

// ---------------------------------------------------------------------------
// 8. Two-column table rows (label | field) for dense editors
// ---------------------------------------------------------------------------
// Each helper emits ONE table row: the label in column 0, a full-width field in
// column 1 (drag-or-edit unless noted). The caller owns the BeginTable/EndTable
// — use ImGuiTableFlags_SizingStretchProp plus a fixed-width label column — and
// calls the helpers in row order. The `id` argument is the field's ImGui id and
// must be unique within the window (the helpers do NOT push an id stack), so
// pre-existing ids like "##amp" keep working byte-for-byte.
//
// The label is plain TextUnformatted in column 0 (the caller may right-align by
// choosing the column width); a field that needs extra widgets in the label
// column (e.g. a link toggle) renders its own row instead of using these.
[[nodiscard]] bool tableFloatRow( const char* label, const char* id, float& v,
                                  const char* fmt = "%.4f" );
[[nodiscard]] bool tableIntRow( const char* label, const char* id, int& v );
// Combo field; `idx` is the selected entry.
[[nodiscard]] bool tableComboRow( const char* label, const char* id,
                                  const char* const* items, int count, int& idx );
// Radio-button row; `names`/`count`/`idx` passed straight to radioRow().
[[nodiscard]] bool tableRadioRow( const char* label, const char* id,
                                  const char* const* names, int count, int& idx,
                                  unsigned disabled_mask = 0 );

// ---------------------------------------------------------------------------
// 9. Export path helper (shared with subplan 10)
// ---------------------------------------------------------------------------
// The enum is defined once, on FileHandler (system/filehandler.hpp); this
// using-declaration exposes it inside the GUI namespace so the existing
// ExportKind::Screenshot / Plot / Csv spellings keep working unchanged.
using PHOENIX::ExportKind;

// Thin forwarder to FileHandler::exportDir (subplan 10); creates the purpose
// subfolder (<outputPath>/{screenshots,plots,csv}/) lazily on first call.
std::string exportDir( const PHOENIX::SystemParameters& sys, ExportKind kind );

// "<window>_<matrix>_t<sim-time>_<kind>.<ext>", every component run through
// stripImGuiId() then sanitised to [A-Za-z0-9+._-], so characters like |, @,
// :, ( ) and spaces never reach a Windows filename. `t` is formatted "%.1f".
std::string exportFileName( const std::string& window, const std::string& matrix,
                            double t, const char* kind, const char* ext );

// "<dir>/<name>" with collision avoidance: if the target exists, "_2", "_3", …
// is inserted before the extension, so two exports at the same simulation time
// never silently overwrite one another.
std::string uniqueExportPath( const std::string& dir, const std::string& fname );

// Render a short-lived export-status line under the enclosing control. `age` is
// a per-window float kept by the caller; it is advanced here each frame and the
// message clears itself after ~5 s.
void exportStatusLine( std::string& msg, float& age );

// Write a CSV table (`header` then one line per `rows` entry) to `path`.
// The single shared CSV byte-writer: every GUI export routes through this to
// avoid hand-rolled fopen/fprintf/fclose and to get consistent RFC-4180 quoting
// (a field is wrapped in quotes when it contains a comma, quote, newline or CR;
// embedded quotes are doubled). Returns false when the file cannot be opened.
bool writeCsvFile( const std::string& path,
                   const std::vector<std::string>& header,
                   const std::vector<std::vector<std::string>>& rows );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
