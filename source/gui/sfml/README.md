# PHOENIX SFML GUI

Real-time visualization and steering UI for a running PHOENIX simulation,
built on **SFML** (window/input/textures), **Dear ImGui** (docking branch),
**ImPlot** (2D plots/heatmaps) and **ImPlot3D** (surface plots). It is only
compiled when configuring with `-DSFML=ON`, which defines `SFML_RENDER`
target-wide; without it every file in this tree compiles to nothing and the
solver runs headless.

## Layout

The GUI follows the repo's headers-in-`include/` convention. Headers live
under `include/gui/`, sources under `source/gui/`. The `source/gui/sfml/`
subtree is reserved for the code that is **directly** SFML/ImGui-SFML
dependent (window, events, textures); everything else — ImGui/ImPlot widgets,
windows, panels, models — is backend-agnostic and lives directly under the
category folders in `source/gui/`.

```
include/gui/                      headers (all categories, mirrors source/gui)
  phoenix_gui.hpp                 public facade (pimpl)
  core/ envelope/ panels/ render/ widgets/ windows/

source/gui/                       backend-agnostic sources (ImGui/ImPlot + solver)
  core/ envelope/ panels/ widgets/ windows/

source/gui/sfml/                  SFML-specific sources
  gui_app.cu                      application shell (SFML window, events, ImGui::SFML)
  panels/matrix_panel_window.cu   snapshot capture via sf::Image/sf::Texture
  windows/snapshot_preview_window.cu  pixel preview via sf::Vertex
  README.md
```

## Architecture

```
harness.cu
  └── PhoenixGUI                      include/gui/phoenix_gui.hpp (public facade, pimpl)
        └── GuiApp                    source/gui/sfml/gui_app.cu (application shell)
              ├── GuiContext          include/gui/core/gui_context.hpp (reference aggregate)
              │     ├── services      RenderWindow, SolverControl, ColormapStore,
              │     │                 MatrixRegistry, EnvelopeRegistry, DockLayout
              │     ├── models        PanelManager, EnvelopeEditorManager,
              │     │                 TrackedPointSeries, TrackedCutSeries,
              │     │                 EnvelopeHistorySet, SnapshotManager
              │     └── windows       WindowRegistry (all singleton windows)
              └── frame loop          events → shortcuts → sample → dockspace → render
```

Design rules:

- **No inheritance.** Every window is a plain class with a `bool open` flag
  and a `render( GuiContext& )` method. `GuiContext&` is the only coupling;
  windows never hold references to each other.
- **Use `beginWindow`/`endWindow`, never `ImGui::Begin`/`End`.**
  `core/window_frame.hpp` is the shared window frame: it adds the "pop out"
  button to the title bar (or dock tab bar) and, when the window is popped out,
  expands it to fill its own OS window. The only exceptions are the dockspace
  host and the notification toasts, which are not dockable subwindows.
- **A new window must be registered in `core/window_dispatch.cpp`.** The
  `WindowTable` built there is the single list of poppable subwindows, and its
  id string must match the one passed to `beginWindow` exactly. Every entry is
  invoked exactly **once** per frame, on the main surface or on the popout that
  hosts it — several windows do work before their `beginWindow` (GPU applies,
  history sampling, queued `SetNextWindow*` state), so rendering one twice
  duplicates side effects.
- **A window's tabs are declared once, in its own `tabs()` method.** The same
  method is called by `tabBar()` (which draws them) and by `buildWindowTable()`
  (which records their labels on the `WindowEntry`), so a tab can never be drawn
  without also being a Developer → Screenshot candidate. The entry's `open` flag
  is recorded the same way; there is no separate id→flag map.
- **One OS window = one `ImGuiSurface`.** `core/imgui_surface.hpp` owns the
  per-context state (ImGui, ImPlot, ImPlot3D, fonts, style, colormaps) and its
  `makeCurrent()` is the only place those contexts are switched. Never call
  `ImGui::SetCurrentContext` / `ImPlot::SetCurrentContext` directly, and never
  use the no-argument `ImGui::SFML::Shutdown()` — it destroys every context,
  popouts included.
- **Cross-window interaction goes through the context.** A matrix panel
  spawning a tracked point does `ctx.tracked_points.add(...)` and flips
  `ctx.windows.tracked_points.open` — it knows nothing about how the Time
  Evolution window renders.
- **Everything lives in `namespace PHOENIX::Gui`**, except the `PhoenixGUI`
  facade in `namespace PHOENIX`.
- Internal includes use the `include/`-relative form
  (`#include "gui/core/gui_context.hpp"`), which matches the rest of the
  repo (`#include "gui/phoenix_gui.hpp"`).

## Directory map

### Headers: `include/gui/`

| Path | Contents |
|---|---|
| `phoenix_gui.hpp` | `PhoenixGUI` public facade (pimpl), implemented in `source/gui/sfml/gui_app.cu` |
| `core/gui_context.hpp` | `GuiContext`: references to all services/models/windows |
| `core/render_window.hpp` | Slim SFML window wrapper (window, clock, fps) — SFML-specific |
| `core/solver_control.hpp` | Pause/resume protocol, `ScopedSolverPause`, `displayLock()` |
| `core/colormap_store.hpp` | Compiled-in palettes + ImPlot/ImPlot3D registration + combo |
| `core/matrix_registry.hpp` | All displayable matrices (`MatrixDescriptor`) |
| `core/dock_layout.hpp` | Dockspace host, initial split, view tiling |
| `core/gui_fonts.hpp` | Font loading/merging (calls `ImGui::SFML::UpdateFontTexture`) — SFML-specific |
| `core/phoenix_theme.hpp` | Active GUI theme (`applyGuiTheme`); CMake `-DTHEME=PHOENIX` (default) or `-DTHEME=spectrum` |
| `core/imgui_spectrum.h` | Vendored Adobe Spectrum theme (used when `-DTHEME=spectrum`) |
| `core/parameter_registry.hpp` | Editable runtime parameter table |
| `core/timeline_recorder.hpp` | Change-recording timeline (`ChangeTimeline`) |
| `render/value_transform.hpp` | `DisplayMode`, complex→scalar reduction, log transform, FFT-shift indexing, colormap range |
| `render/pixel_image.hpp` | `PixelImage`: CPU pixel grid → SFML texture → ImGui image — SFML-specific |
| `widgets/gui_widgets.hpp` | Small shared widgets: tooltips, radio rows, labeled inputs, toggle buttons, history slider, display-mode combo |
| `widgets/controls.hpp` | Themed control library: themed switch, toggle chips, segmented selectors, compact labelled fields, ghost button, bordered card toolbar |
| `core/theme_palette.hpp` | Semantic palette read live from the active ImGui style (accent, surfaces, semantic signals) — no widget hardcodes a colour |
| `core/icons.hpp` | FontAwesome 6 glyph codepoints (embedded solid font merged into the UI font) |
| `widgets/zoom_pan.hpp` | Scroll-zoom/drag-pan interaction + letterbox layout |
| `widgets/mini_plot.hpp` | Compact polyline mini-plot |
| `widgets/image_overlays.hpp` | Minimap, colorbar, physical axis ticks |
| `panels/matrix_panel_state.hpp` | `MatrixPanel` per-viewer state |
| `panels/panel_manager.hpp` | Panel lifecycle + per-frame matrix→texture blit |
| `panels/matrix_panel_window.hpp` | Viewer window frame + toolbar + view dispatch |
| `envelope/envelope_edit_state.hpp` | Editor state structs (spatial/temporal/noise/panel) |
| `envelope/envelope_registry.hpp` | Targetable matrix slots (`EnvelopeDescriptor`) |
| `envelope/envelope_model.hpp` | UI state ↔ `Envelope` conversion, noise application |
| `envelope/envelope_editor_window.hpp` | `EnvelopeEditorManager` + window frame + left column |
| `windows/window_registry.hpp` | `WindowRegistry`: all singleton windows |
| `windows/control_window.hpp` | Run control only: state + spinner, stats/ETA, pause/stop, retained-result memory |
| `windows/snapshots_window.hpp` | Snapshot take/rename/delete/restore/reset (`"Snapshots##snap"`) |
| `windows/recording_window.hpp` | Change-timeline recording toggle + event count (`"Recording##rec"`) |
| `windows/output_window.hpp` | Manual matrix write + `--output every` cadence (`"Output##out"`) |
| `windows/menu_bar.hpp` | Top menu bar: Views, grouped window menus (Configure / Analysis / Envelopes / Data / Diagnostics), Project, Layout (+ Pop out) |
| `windows/parameters_window.hpp` | Live physics/time parameter editing |
| `windows/overview_window.hpp` | Merged "Overview": envelope temporal histories, per-panel max/min histories, per-matrix max/min/mean stats (`EnvelopeHistorySet`, `MatrixStatsSeries`) |
| `windows/tracked_points.hpp` | `TrackedPoint` data + per-frame sampling |
| `windows/tracked_points_window.hpp` | Time Evolution window (series, FFT, peaks, CSV) |
| `windows/tracked_cuts.hpp` | `TrackedCut` data + per-frame sampling |
| `windows/tracked_cuts_window.hpp` | Kymograph window (heatmaps, per-cut Auto-Axes, minimap, max-track + now-cursor overlays) + poppable k-FFT/f-FFT sub-windows (abs/abs²/re/im filters, log scale) |
| `windows/benchmark_window.hpp` | Kernel timing breakdown (TimeIt) |
| `windows/developer_window.hpp` | `--jit` / `--autotune` / `--debug kernels` config + structural parameters |
| `windows/runstring_window.hpp` | Read-only runstring viewer |
| `windows/project_dialog.hpp` | `.phoenix` project save/load modals + config.txt quick save |
| `windows/snapshot_manager.hpp` | Wavefunction snapshots (take/restore/reset) |
| `windows/snapshot_preview_window.hpp` | Snapshot thumbnail preview |

### Sources: `source/gui/`

| Path | Contents |
|---|---|
| `core/colormap_store.cu` | Colormap registration + ImPlot/ImPlot3D bindings |
| `core/dock_layout.cu` | Dockspace host implementation |
| `core/matrix_registry.cu` | Displayable matrix registration |
| `core/imgui_spectrum.cpp` | Vendored Spectrum theme implementation (used when `-DTHEME=spectrum`) |
| `panels/panel_manager.cu` | Panel lifecycle + per-frame matrix→texture blit |
| `panels/matrix_panel_image2d.cu` | 2D image view (zoom/pan, hover readout, tracking, overlays) |
| `panels/matrix_panel_linecut.cu` | 1D line-cut view + cut tracking |
| `panels/matrix_panel_surface3d.cu` | 3D surface view (ImPlot3D) |
| `envelope/envelope_registry.cu` | Targetable envelope matrix slots |
| `envelope/envelope_model.cu` | UI state ↔ `Envelope` conversion, noise application |
| `envelope/envelope_editor_window.cu` | Editor window frame + left column |
| `envelope/envelope_preview.cu` | Right column: spatial drag canvas + temporal plot |
| `envelope/envelope_apply.cu` | CPU preview rebuild + apply-to-GPU-matrix |
| `widgets/gui_widgets.cu` | Shared widget implementations |
| `widgets/controls.cpp` | Themed control library + bordered card toolbar implementations (`controls.hpp`) |
| `windows/*.cu` | One implementation per window (see headers above) |

### Sources: `source/gui/sfml/` (SFML-specific)

| Path | Contents |
|---|---|
| `gui_app.cu` | `GuiApp` shell (init, event loop, frame sequence, pause loop) + `PhoenixGUI` facade impl + headless stubs |
| `panels/matrix_panel_window.cu` | Viewer window frame + toolbar + view dispatch (snapshot capture via `sf::Image`/`sf::Texture`) |
| `windows/snapshot_preview_window.cu` | Snapshot thumbnail preview (pixel buffer via `sf::Vertex`) |

## Threading model

The solver runs on its own `std::thread` (see `source/harness.cu`); the GUI owns
the main thread. They communicate exclusively through `SolverThreadState`
(`include/misc/solver_thread.hpp`):

- **`display_mutex`** guards the host mirrors of the GPU matrices. The solver
  writes them in `syncDisplayMatrices()/cacheValues()/cacheMatrices()` under
  the lock; the GUI samples them under the same lock (`PanelManager::updateAll`,
  `TrackedPointSeries::sample`, `TrackedCutSeries::sample` — via
  `SolverControl::displayLock()`). Some pure render paths (line cut, 3D
  surface, hover readout) intentionally read without the lock: they reuse data
  blitted earlier in the frame and a torn read only affects one displayed frame.
- **Pause handshake:** the GUI sets `paused` and waits for the solver to
  confirm idleness via `solver_actually_paused`; `pause_cv` wakes the solver
  on resume. Any mutation of kernel parameters or matrices must happen inside
  a `ScopedSolverPause` (see `source/gui/envelope/envelope_apply.cu`,
  `source/gui/windows/parameters_window.cu`, `source/gui/windows/config_dialogs.cu`)
  — pause, mutate, `markParametersDirty()`, resume.

## Frame sequence (`GuiApp::doFrame`)

1. Poll SFML events (close, keyboard shortcuts when ImGui doesn't capture).
2. `ImGui::SFML::Update` with the frame delta.
3. Apply shortcuts: `Space` pause/resume, `S` snapshot, `T` tile views,
   `N` new view, `E` envelope editor.
4. Sample models (skipped while paused): panel blits, envelope histories,
   tracked points/cuts.
5. Drop closed panels/editors, render the dockspace host, update the title.
6. Render every window (`menu_bar`, `control`, panels, envelope editors, all
   registry windows).
7. `ImGui::SFML::Render` + display.

While paused, `GuiApp::update` keeps calling `doFrame` at ~16 ms so the UI
stays responsive while the solver thread blocks on `pause_cv`.

## How to add a new window

1. Create `include/gui/windows/my_window.hpp` and
   `source/gui/windows/my_window.cu` with a class holding `bool open` and
   `void render( GuiContext& ctx )`. Guard both files with `#ifdef SFML_RENDER`.
2. Add a member to `WindowRegistry` (`include/gui/windows/window_registry.hpp`).
3. Add a row to `buildWindowTable()` in `source/gui/core/window_dispatch.cpp`:
   `table.push_back( { "My Title##myid", "My Title", []( GuiContext& c ) { c.windows.my_window.render( c ); },
                       &c.windows.my_window.open } );`
   That table — **not** `GuiApp::doFrame` — is what invokes windows, exactly once
   per frame, on the main surface or on the popout hosting them. The id string
   must match the one passed to `beginWindow` character for character. Pass the
   window's `open` flag (omit it for a non-closable window) and, if it has tabs,
   the labels from its `tabs()` method — both are used by the screenshot capture.
4. Add a toggle in `MenuBar::render`.
5. Give the ImGui window a **stable ID** (`"My Title##myid"`). Never rename
   existing IDs — `imgui.ini` persists the dock layout by title string.
6. **Tabs:** implement `std::vector<TabPage> MyWindow::tabs( GuiContext& )`
   (label + body per tab) and draw them with `tabBar( ctx, "##my_tabs", tabs( ctx ) )`;
   never hand-roll `BeginTabBar`/`BeginTabItem`, or the tab will not be a
   screenshot candidate. Force a tab programmatically with `tabBar()`'s `force`
   argument (used by e.g. Setup's Project tab); the offscreen capture forces each
   tab in turn via `ctx.screenshot_force_tab`.

Widgets belong in `include/gui/widgets/` + `source/gui/widgets/`, overlay
drawing in `include/gui/widgets/image_overlays.hpp`. General math/analysis
helpers are not part of the GUI tree — they live in `include/analysis/` +
`source/analysis/` (e.g. `analysis/spectrum.hpp`, `PHOENIX::Analysis`) and
FFT primitives in `include/compute/host/fft.hpp` (`PHOENIX::Compute::Host::FFT`,
FFTW-backed). Prefer free functions and plain structs over class hierarchies.
SFML-only code (window, events, textures) goes under `source/gui/sfml/`.

## Build notes

- All implementation files are **`.cu`** because they include solver headers
  that need CUDA types on GPU builds. On CPU builds the wrapper system
  (`cmake/sources.cmake`) compiles each `.cu` through a generated `.cpp`.
- Wrapper names are derived from the **file base name only** — every `.cu`
  base name must be unique across the whole `source/` tree (hence prefixes
  like `gui_widgets.cu`, `imgui_spectrum.cpp`).
- The gui tree is globbed by `cmake/sources.cmake`
  (`source/gui/*.cu`, `CONFIGURE_DEPENDS`) — new files are picked up
  automatically on the next build. The `.cpp` in the tree
  (`source/gui/core/imgui_spectrum.cpp`) is added explicitly under `if(SFML)`.
- Dependencies are fetched by CMake (`cmake/dependencies.cmake`):
  SFML 3.1.0, Dear ImGui v1.91.9-docking, ImGui-SFML 3.0, ImPlot, ImPlot3D.
