---
type: Architecture
title: GUI design system and layout
description: The Phase B tokens and widgets every window is built from, the scale and theme stores, the colormap store and the default dock layout with layout I/O.
resource: include/gui/core
tags: [gui, theme, layout, docking, widgets]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-25T00:00:00Z }
---

# What

Every GUI window is built from the same tokens and widgets, so one change to a token changes
the whole interface: scale-aware sizes, theme roles, one unit scheme, the compact toolbar, data
tables, empty states and banners. This concept also holds the default dock tree, the layout files
and the colormap store, because they decide where and how the windows appear.

# How

## Themes and colormaps

`applyGuiTheme()` (`include/gui/core/phoenix_theme.hpp`) is chosen at compile time
by the CMake option `THEME` (`PHOENIX` default, or the vendored `spectrum`). It
resets and rebuilds `ImGuiStyle` per ImGui context, so every surface applies it in
its own `create()`. No widget names a colour: `PHOENIX::Gui::Theme`
(`theme_palette.hpp`) reads the live `ImGuiStyle::Colors` and derives roles
(`accent()`, `surface()`, `cardBg()`, `trackOff()`, `contrastOn()`), so a control
follows whichever theme is active. Success / warning / danger are the only
constants, because ImGui has no semantic names for them.

`ColormapStore` owns the compiled-in palettes and registers them with ImPlot
(heatmaps) and ImPlot3D (surfaces); each popout re-registers them into its own
plot contexts. The index convention is uniform across the GUI: `-1` means auto
(`vik` for amplitude, `viko` for phase), `>= 0` an explicit palette.

## Design system

Every window is built from the same tokens and widgets, so a change to one of them changes the whole GUI.

* **Tokens.** The dark palette and the metrics are the tokens of the GUI restructure mockup: app background `#0d1017` (`Theme::appBg()`, the clear colour), editor `#10131b` (`WindowBg`), card `#141822` (`Theme::cardBg()`), field `#1d2130`, button `#2b3046`, accent `#7a6ff0`, text `#e4e7ee`, muted `#8b92a5`; radius 10 for cards and windows, 8 for fields; the light palette is derived from the same roles. `layout_tokens.hpp` adds the shell metrics (`kTopBarH` 52, `kStatusH` 32, `kRailW` 56, `kPropsW` 520, `kSidebarW` 320, `kRowH` 48, `kFieldH` 34, `kLabelW` 150, `kUnitW` 72, `kDecoW` 18, with `rowH()`, `fieldH()`, ...). Fonts (`gui_fonts.hpp`, `uiFont( UiFont )` / `ScopedUiFont`): Segoe UI regular 18 / 15 / 13 px and semi-bold 18 / 22 px (`seguisb.ttf`, falling back to bold, then to regular); FontAwesome 6 solid is merged into the regular and small faces. Icons: the `ICON_*` macros keep working; new code uses the semantic table `Icon::k*` in `icons.hpp` (one meaning per icon: rail tabs, section icons, editor types, actions).
* **Widget kit.** Sections, property rows with their states, fields, buttons, lists and callouts are described in [the widget kit](/architecture/gui-widget-kit.md).
* **Scale.** `GuiAppearance::scale` (`phoenix_theme.hpp`) is the UI scale in effect; the fonts are rasterised at it and the style is scaled by it on every surface, see [UI scale](#ui-scale). `--theme` picks the dark or light colour table. `Layout::px()` and `Theme::em()` convert design pixels to the current font size, so they follow a scale change without caching anything.
* **Size tokens** (`include/gui/core/layout_tokens.hpp`). Widths are `Layout::fieldXs/Sm/Md/Lg/Xl/Xxl()` (72, 96, 120, 160, 224, 280 px at scale 1), buttons `Layout::buttonSm..Xxl()`, vertical gaps `Layout::Space::Xs..Lg` through `Layout::gap()`. A window must not write a pixel literal for a width, a button or a gap.
* **Window classes.** `beginWindow( ctx, id, &open, flags, WindowSize )` takes `Small` (440x600, min 340x240), `Medium` (720x520, min 480x320: matrix views, Time Evolution, Overview, Keyboard Shortcuts, Run Summary, Timeline, Δt Schedule, Runstring) or `Large` (900x700, min 640x420: Kymograph, Topology, Benchmarking, Envelope Editor) and sets first-use size and minimum size, scaled. Windows no longer call `SetNextWindowSize`. A popout host ignores the class. Ids are unchanged; use `###` when a visible title changes.
* **Colours** (`theme_palette.hpp`). Roles come from the style: `accent()`, `surface()`, `textDim()`, `border()`. `success()`, `warning()` and `danger()` have a dark and a light variant (`isLight()`). `seriesColor( i )` is the eight-colour plot palette. `Theme::Overlay` (`overlay()`, `overlayU32()`) names the marks drawn over image data (selection, probe, anchor, vortex charge, scrim, guide, frame); `zoneLevelColor( level )` is the outline colour of a refinement level (four colours, cycling). Windows contain no `IM_COL32` or `ImVec4` colour literals. Availability is never shown with `danger()`: the backend cards in the Hardware tab are all accent cards.
* **Units and numbers** (`widgets/value_format.hpp`). `Units::kPs`, `kPerPs`, `kUm`, `kPerUm`; `axisLabel( "Time", Units::Kind::Time )` gives `Time (ps)`; `formatValue( v, Kind )` prints four significant digits, scientific notation for extreme amplitudes, fs below 0.1 ps, percentages for fractions; a time printed with its unit (`formatValue( v, Kind::Time )`) is auto-scaled fs/ps/ns/µs/ms/s by `timeScaleFor()` (the unit is chosen after rounding to four digits: "1 ns", never "1000 ps"), and `timeScaleFor()` + `formatTimeIn()` / `formatTimeProgress()` give several times one shared unit (status bar `17.39 / 51.04 ns`, the Run tab's t / t_max, the window title). Axis labels, table headers and hover readouts use them.
* **Widgets** (`widgets/layout_widgets.hpp`): `sectionHeader()` (the only heading), `emptyState( icon, sentence, action )`, the compact toolbar (`windowToolbarBegin()`, `toolbarButton()`, `toolbarPopover()`, `windowToolbarEnd()`: primary actions left, `ToolbarSide::Right` for export and settings; a popover holds the settings group of what used to be a tile), `beginDataTable()` / `endDataTable()` (rows use the compact `Layout::tableCellPadY()`), and `statusBanner()`. Tooltips go through `attachTooltip()` / `showTooltipf()`, which wrap at 35 em. Icons are `ICON_*` macros only.
* **Shared helpers.** `SolverControl::scopedDisplay()` (RAII display lock), `cellCentre()`, `fitGrid()` and `downsampleNearest()` (`render/grid_sampling.hpp`), `ExportStatus` (the export message line).
* **Divergence banner.** While `SimulationSession::diverged()` holds, `statusBanner()` shows "Run stopped: the state became non-finite" with the solver message in a strip directly under the top bar; its button opens the Run Summary. The strip is an ImGui viewport side bar, so it shrinks the dockspace instead of floating over docked windows (its height follows the wrapped message and takes effect on the next frame). It stays until the next launch and is the only place the divergence message is shown outside the Run Summary: no toast repeats it.
* **Toasts** (`renderNotifications()`). Warning and Error notifications (Info goes to the status bar only) are auto-sized windows (340 design px wrap width, no scrollbar, a Dismiss button) stacked upward from the bottom-right corner of the work area, so they never cover a window toolbar. They expire after six seconds.
* **Toolbar overflow.** A `ToolbarSide::Right` item that would overlap the last Left item (a narrow window or a large `--ui-scale`) starts a second row instead of being drawn over it.
* **Capture flags.** `--ui-scale`, `--theme` and `--screenshot ... open <windows>` (see [CLI](/usage/cli.md)) make a window reproducible at any scale and theme; see [GUI capture](/architecture/gui-capture.md).

## UI scale

The scale is a per-user preference, changeable at run time in **File > Preferences** (`PreferencesWindow`,
`include/gui/windows/preferences_window.hpp`): an Auto switch that shows what Auto picks for the display, a factor field
(0.5 to 3, `numberField`) and preset buttons 100 / 125 / 150 / 200 %. The rules live in `include/gui/core/ui_scale.hpp`
as pure functions (tested by `PHOENIX_ui_scale_test`):

* **Setting.** `UiScaleSetting` is Auto or a fixed factor, written `auto` or `1.5` (`formatUiScaleSetting()` /
  `parseUiScaleSetting()`, factors clamped to 0.5..3).
* **Auto** (`autoUiScale()`): the monitor DPI of the main window / 96 on Windows; elsewhere a positive `GDK_SCALE`, else
  `QT_SCALE_FACTOR`, else the desktop height (>= 2880 px: 2, >= 2160: 1.5, >= 1440: 1.25, else 1). `queryUiScaleEnv()`
  (`source/gui/sfml/ui_scale.cpp`) collects the inputs: on Windows it first makes the process per-monitor DPI aware
  (`SetProcessDpiAwareness( PROCESS_PER_MONITOR_DPI_AWARE )`, the call SFML itself makes when it creates the first
  window, so Windows never bitmap-stretches the window and never virtualises a DPI to 96), then reads
  `GetDpiForWindow` (looked up at run time) or, without a window or that function, the screen DC's `LOGPIXELSY` (the
  primary monitor's DPI); the desktop height (`sf::VideoMode::getDesktopMode()`) is read only when no DPI is known.
  `GuiApp` re-reads the display at most once per second of wall clock (`kUiScalePollPeriod`) while Auto is active or
  the Preferences window is open, so moving the window to a monitor with another DPI changes the scale within about a
  second (the GUI draws at least every 100 ms, also paused and idle), and Preferences shows the current pick. Switching
  between windowed and fullscreen does not change it.
* **Startup precedence** (`startupUiScaleSetting()`): an explicit `--ui-scale` (`SystemParameters::ui_scale_explicit`,
  set by the descriptor's setter) wins, then the setting persisted in `imgui.ini`, then Auto.
  `GuiApp::resolveStartupUiScale()` resolves it before the main surface exists (Auto from the window-less query), so
  the surface is created at that scale; the first frame re-reads the display with the window's own DPI and rebuilds only
  if that differs (a window opened on another monitor than the primary). The common case builds the main atlas once.
* **Persistence.** The cwd `imgui.ini` holds the section `[PHOENIX][Preferences]` with the line `UiScale=auto` or
  `UiScale=<factor>`. At startup `readPersistedUiScale()` (`layout_io.hpp`) reads it with a plain text parse
  (`parsePersistedUiScale()`), without ImGui, so ImGui's own loading of `imgui.ini` (on the first frame, or not at all
  when the boot `default.layout` is applied first) is exactly as without the preference. `registerUiScaleSettings()`
  adds an ImGui settings handler that only writes the section, from `UiScaleState::persisted`, whenever ImGui saves the
  ini; its read callback skips the section, so layout files, workbenches and projects, whose ini snapshots carry it,
  never change the preference. `--ui-scale` never changes the persisted value.
* **Projects.** `captureLayout()` stores the setting in effect as `ui_scale` in the `.phoenix` member `panels.json`
  (not in `.layout` files). When an import restores the layout, `projectUiScaleRequest()` requests it unless
  `--ui-scale` was given, so loading a project applies its scale and persists it like a Preferences change.
* **Runtime apply.** A change is never applied mid-frame: windows set `UiScaleState::pending` (in `GuiContext`), and
  `GuiApp::applyUiScale()` takes it at the start of the next frame, before `ImGui::NewFrame()`, makes it the setting
  and the persisted value and marks the ini dirty. When the resolved factor changed it sets `guiAppearance().scale`, and
  each surface follows through `ImGuiSurface::refreshAppearance()`: the main surface at once, every popout right before
  its next frame (`PopoutManager::pumpAll()`), the capture surface before its next capture (`PanelExporter`); a surface
  created later starts at the current scale because `create()` calls the same function. `refreshAppearance()` clears
  the surface's font atlas and reloads every face at its design size times the scale (`loadUiFont( scale )`, crisp
  glyphs, `FontGlobalScale` stays 1), re-uploads the texture (`ImGui::SFML::UpdateFontTexture()`), and reapplies the
  theme, which resets the style to the unscaled base and calls `ScaleAllSizes()` once, so repeated changes never
  compound. Window sizes stored in `imgui.ini` and the docking split ratios are kept, so docked windows keep their
  absolute size in pixels after a change. The scale field requests its value once no item is active, so a drag does
  not rebuild the atlas every frame.

## Docking and layout I/O

`DockLayout` owns the two transparent dockspace hosts, the default editor tree and the `WorkbenchSet`. Windows
are docked by title (`DockBuilderDockWindow`), so one that is closed now lands in its slot
when it is opened instead of floating. One tree serves both modes:

The work area is two dockspaces side by side: the **Properties column** (`PropsDock`, default 520 design px,
resized with a splitter, `DockLayout::props_width`) holds the Properties window and is sticky across workbenches;
the **editor area** (`PhoenixDock`) holds everything else:

| Node | Windows |
| --- | --- |
| Properties column | Properties |
| Editor centre (`default_dock_id`, 58 % of the editor area) | matrix views (the placeholder Matrix editor before a run) |
| Right of the editor area (42 %; Analysis preset: lower half, Spectrum above it) | tabbed analysis dock: Time Evolution (+FFT), Kymograph, Topology, Observables, Mode, Overview, Run Summary, Timeline, History Matrix, Snapshot Compare and Preview, Δt Schedule, Runstring, Benchmarking |

`renderDockspaceHost( panel_titles )` builds the editor tree on the first frame when the restored
`imgui.ini` has no node (a restored layout is left alone) and on `resetToDefault()` (File →
Layout → Reset Layout; the Properties column is created once and never rebuilt); it returns true after a rebuild so `GuiApp` re-points the cached
`saved_dock_id` of panels and editors. Without a rebuild it re-reads `default_dock_id` every frame
from the central node of the dockspace, so a layout restored from an `imgui.ini` written by another
run (for example one that never had a matrix view) still sends new matrix views into the centre
instead of leaving them floating. `tileViews()` re-tiles every open panel into a balanced
split of the centre node. New panels auto-dock there.

`LayoutState` (`include/gui/core/layout_io.hpp`) is everything a workspace has:

| Field | Contents |
| --- | --- |
| `imgui_ini_snapshot` | raw `imgui.ini` — window geometry and docking |
| `panels` | one `PanelLayoutState` per panel: matrix label, view/display mode, colormap, log scale, manual range, slice axis/index, curve visibility, zoom/pan, aspect, FFT shift, freeze, linked zoom, colorbar, ticks, zone outlines, fine levels, download cadence, 3D stride |
| `windows_open` | singleton-window open flags |
| `history` | `HistoryBufferState`: the retained-buffer caps and the per-plot display windows |
| `workbenches`, `active_workbench` | the `WorkbenchState` list (name, preset, ini without the sticky Properties sections, panels, open flags); the fields above mirror the active one |
| `rail_tab`, `properties_open`, `properties_width` | the sticky shell state |
| `ui_scale` | the UI scale setting (`auto` or a factor); written to `panels.json` only, see [UI scale](#ui-scale) |

`captureLayout()` runs after `ImGui::Render()` so the geometry is the finished
frame's; `applyLayoutState()` runs before the next `ImGui::NewFrame()`, because
`imgui.ini` is read there. `panelLayoutStateFrom` / `applyPanelLayoutState` are
the only field-by-field conversion, so adding a panel setting means touching one
pair of functions. A `.layout` file is JSON; inside a `.phoenix` project the same
data travels split: panel content, open flags and the UI scale as `panels.json`
(`serializePortableLayout` / `deserializePortableLayout`) and the ini as
`layout.ini`. File dialogs are NFD-backed helpers in the same header
(`pickLayoutSavePath`, `pickProjectOpenPath`, `pickMatrixSavePath`, …).

# Why

Windows name no pixel, colour or unit because those were the three sources of inconsistency in
the first GUI: a width written in pixels breaks at another UI scale, a colour literal breaks the
light theme, and a hand-written unit drifts from the backend's. Docking every window by title
instead of at first sight means a window opened later lands in its slot, so one default tree serves
setup and run mode.

# Related

- [The GUI](/architecture/gui.md) - the shell the windows run in.
- [GUI windows](/architecture/gui-windows.md) - the windows built from these widgets.
- [GUI capture](/architecture/gui-capture.md) - how a layout, scale or theme is reproduced in a screenshot.
