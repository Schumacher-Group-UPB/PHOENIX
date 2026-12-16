---
type: Architecture
title: GUI capture
description: Scripted screenshots: the CLI directive, per-window offscreen capture, readiness and settling rules, the workspace grab and the scenario script.
resource: source/gui/sfml/gui_app_screenshot.cpp
tags: [gui, screenshot, testing]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-25T00:00:00Z }
---

# What

`--screenshot` drives the GUI without a human: it waits until the run reaches a chosen point, renders every
window and tab offscreen to a PNG, optionally grabs the docked main window as `workspace.png`, writes a
`screenshots.json` manifest and can quit. The Developer Capture button runs the same code. It is how
the UX of a change is checked, at any `--ui-scale` and `--theme`.

# How

## The capture pipeline

`runPendingScreenshot()` renders every `WindowEntry` and each of its tabs
offscreen through `PanelExporter::captureWindow()` and writes `<dir>/<window>.png`
and `<dir>/<window>_<tab>.png` (names are unique), plus `screenshots.json`
(`t`, `iteration`, `dir`, `entries` with `id`, `title`, `tab`, `file`, `w`, `h`,
`content_w`, `content_h`, `truncated`, and `skipped` / `failed` lists). The
Developer Capture button and the CLI share it through `ScreenshotRequest`.

Setup, Control, Parameters, Snapshots and Developer are not windows any more; the rail tabs are the tabs of the
`Properties` window, so `Properties_<tab>.png` (for example `Properties_Grid.png`, `Properties_Time___solver.png`)
is the capture of a tab. The old names stay valid in `windows <names>` and `open <names>` as aliases:
`Setup` captures the System, Grid, Initial state, Time & solver, Output and Hardware tabs, `Control` the Run tab,
`Parameters` the System and Time & solver tabs,
`Snapshots` the Data tab and `Developer` the Developer tab. The Properties window is captured in the real
mode (the Run tab shows the Launch section when idle and the run state while a run exists; rows that cannot change while running are captured Locked). The workbench is
selected with `open "Workbench: <name>"` (default: the Run workbench).
`open "Replace Editor: <type>"` replaces the first matrix view in place by an editor of that type (the type switcher's request) and `open "Move Editor: <workbench>"` moves it to a workbench (`new`: a new one), the requests behind the header and the drag-and-drop.

The offscreen frames are drawn by a separate ImGui, ImPlot and ImPlot3D context set that `PanelExporter` creates
on the first capture (nothing is created at start-up), inside `captureWindow()` at the frame boundary where no frame is
open on any surface, and keeps until shutdown. Before every capture it is brought up to the current UI scale
(`ImGuiSurface::refreshAppearance()`), so a capture matches the main window after a scale change. imgui-SFML ties a context to an OS window, so the set needs a host
window, which is never shown: SFML shows every window it creates or adopts, so on Windows it adopts a native child of
a top-level tool window that is never shown (a child of a hidden parent does not appear, not even in the taskbar);
elsewhere SFML creates it and `setVisible(false)` hides it right after creation, before the contexts are set up. The frames render into an `sf::RenderTexture`, never into that window. `hidden` keeps the main
window out of sight differently: hidden on Windows, parked far off-screen elsewhere, so it stays mapped and the
whole-window fallback can still read its back buffer.

A capture never trusts a window's default size. The canvas is the GPU's maximum
texture size capped at 4096 px. Each window starts from the size it took on its
first capture, with scroll reset, and is drawn until its size and content size
are stable (3 to 12 frames); while `ScrollMax` is positive it is enlarged and
settled again (3 rounds). `truncated` is set when it still scrolls by more than
16 px afterwards: at the canvas limit, or because its content tracks the window
size (`overflow_w` / `overflow_h` in the manifest give the remainder). The mouse is parked off-canvas.
While a capture runs, `GuiContext::capturing` is set: windows that scroll inside a child region (Properties) skip that child, so the window itself grows to the whole content. A window that waits for asynchronous data (the History browser loading a frame) calls `GuiContext::notifyCaptureBusy()`; the capture then keeps drawing, 10 ms apart for at most 600 frames, until a frame passes without the flag.

`--screenshot` (see [CLI](/usage/cli.md)) is parsed into `SystemParameters::screenshot`
and copied into `GuiApp` at `init()`. `armCliScreenshot()` waits until the
`after` condition has held for 8 frames. For `after <T> ps` / `steps <N>`
`init()` arms `SolverThreadState::hold_at_t` / `hold_at_iteration` before the
solver thread starts; the thread refreshes the display mirrors at that step and
parks (`hold`) until the batch has been written, so the capture shows exactly
that point. A run without a solver, i.e. without `-start`, qualifies at once, so
it captures the idle Properties tabs, grabs the docked main window
for `full`, then raises the request. With `exit` the batch sets
`exitCode()` (1 when nothing was captured or a file failed) and `doFrame()`
closes the window, so shutdown takes the normal path. `hidden` hides the main
window at `init()`.

Window titles are the text before `###`; the id after it is stable. Popout OS
windows are titled `PHOENIX | <title>`. Matrix views, Kymograph FFT windows,
envelope editors follow this rule; duplicate matrix views are
numbered (`psi_plus (2)`).

## Readiness

A capture is taken only when everything it shows is ready; four independent rules apply.

* **Trigger.** `cliShotConditionHolds()` is true at once without a solver, once the first
  mirror is published for `ready`, when the solver thread is parked at the requested time or step for
  `after <T> ps` and `after steps <N>`, and when the thread has finished for `after end`. The condition
  must keep holding for `kCliShotSettleFrames` (8) frames and no launch may be in flight, so panel textures and plots
  show the published state.
* **Window settle.** `PanelExporter::captureWindow()` draws a window until its size and content size are
  unchanged for a frame (at least 3 and at most 12 frames), grows it while it still scrolls (3 rounds,
  `kScrollTolerance` 16 px) and sets `truncated` when it still does, or when the canvas limit cut it.
* **Asynchronous data.** A window that is waiting for data calls `GuiContext::notifyCaptureBusy()` each frame
  (the History browser while a frame loads); the capture keeps drawing, 10 ms apart for at most 600
  frames, until a frame passes without the flag.
* **Capture mode.** While a capture runs `GuiContext::capturing` is set, so windows that scroll in an
  inner child (Properties) skip it and grow to their whole content, and every analysis FFT
  panel is forced on so each tab has something to draw.

A window whose content follows its own height (an item sized to the available height) keeps an overflow of
about ten pixels however far it grows; only more than `kScrollTolerance` counts. A window with items
after a fill-height item overflows by their height and shows up as `truncated`: reserve that space
before the fill item.

## The workspace grab

`full` makes `armCliScreenshot()` set `grab_workspace_` in the frame that stages the request. After
`ImGui::SFML::Render()` and before `display()` the back buffer holds the finished frame, so
`grabWindowImage()` copies it into `workspace_image_`, which `runPendingScreenshot()` writes as `workspace.png`.
With `hidden` the main window is never shown but still renders. The workspace shows the real dock layout,
including a layout restored from an `imgui.ini` in the working directory: a scripted run that is not started
from an empty directory inherits the layout of the previous run (see
[docking](/architecture/gui-design-system.md#docking-and-layout-io)).

## Scenarios

`tools/gui_ux_scenarios.sh [-o <dir>] [S1 ...]` runs the scenario set (idle Properties, a gpscalar pulse with all trackers,
gptetm, adaptive and Δt schedule, history, benchmark, envelopes, scale 1.5 and the light theme) with `full hidden exit`,
one directory per scenario; `RUN_DIR` holds the run outputs. Run it from an empty working directory, because
SFML writes `imgui.ini` there. Stage-dependent windows are opened with `open`: `Envelope Editor:<label>` opens the
editor on that target (for example `Envelope Editor:pulse`, so its component table is populated), `Mode Reference` and
`Time Evolution FFT` are on-demand windows. Properties is captured in the real mode, so an idle run shows the launch content of the Run tab.

Capture-only panel keys: a panel layout (`default.layout`, `panels` array) may carry `zone_tool` (arm the Zone tool), `zone_level`, `zone_selected` and `zone_stage` (staged `--zone` text, clauses separated by newlines, written once into the setup model by the first frame the armed tool runs on a live panel, to show staged-versus-running zones and validation errors) and `zone_drag` (`[ax, ay, tx, ty]`: a scripted draw drag from base cell `(ax, ay)` to `(tx, ty)` that is never committed), `zone_commit` (apply `zone_stage` to the running simulation through `SetupWindow::commitZones()` instead of staging it) and `zone_move` (`[index, dx, dy]`: move that zone through the same live path once, in the first frame after any `zone_stage`). They are read, never written, and exist to screenshot the tool without a pointer.

# Why

Readiness is a set of rules rather than a delay because a fixed sleep either misses a slow frame load or
wastes the run; each rule waits on the thing it names. The scenarios start in a clean directory because a
restored layout makes the screenshot depend on earlier runs.

# Related

- [The GUI](/architecture/gui.md) - the frame the capture hooks into.
- [GUI design system](/architecture/gui-design-system.md) - the scale and theme flags.
- [Command line](/usage/cli.md) - the `--screenshot` grammar.
