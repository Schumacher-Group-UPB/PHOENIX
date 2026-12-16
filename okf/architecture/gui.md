---
type: Architecture
title: GUI
description: The SFML/ImGui application shell: the frame loop, the window table and panel model, the solver-pause contract, launch and stop, and the SFML/ImGui boundary.
resource: include/gui/phoenix_gui.hpp
tags: [gui, imgui, sfml, threading]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

`PHOENIX::PhoenixGUI` (`include/gui/phoenix_gui.hpp`) is the pimpl facade the
main loop drives; behind it sits `GuiApp` (declared in the private header
`include/gui/sfml/detail/gui_app.hpp`, defined across `source/gui/sfml/gui_app*.cpp`), which
owns every window, panel and model and runs the per-frame event / sample / render
sequence. The GUI is a *client* of a running simulation: it never steps the
solver, it samples host mirrors the solver publishes and mutates parameters only
while the solver thread is parked.

The whole tree compiles to nothing unless `SFML_RENDER` is defined
(`-DSFML=ON`); without it `PhoenixGUI::update()` returns true immediately and the
run is headless. Every header in `include/gui/` carries that guard.

The run itself, its thread and its files are [sessions and output](/architecture/session-and-output.md);
the pause handshake's solver side is [the solver](/architecture/solver.md); the
parameter table the windows edit is
[the parameter registry](/architecture/parameter-registry.md). This concept is the shell;
the rest of the GUI is split by concern: [shell and Properties](/architecture/gui-shell.md), [windows](/architecture/gui-windows.md) (editors, hub),
[widget kit](/architecture/gui-widget-kit.md),
[analysis and data windows](/architecture/gui-analysis.md), the
[design system and layout](/architecture/gui-design-system.md), [state](/architecture/gui-state.md)
(matrices, projects, snapshots) and [capture](/architecture/gui-capture.md).

# How

## The frame

`GuiApp::update()` runs `doFrame()` once, then — while paused — keeps calling it
at ~16 ms so the UI still repaints while the solver blocks on `pause_cv`.
`doFrame()` is a fixed sequence, and the order is load-bearing:

1. poll SFML events; feed them to `ImGui::SFML::ProcessEvent`; route key presses
   through `handleShortcut()` unless `ImGui::GetIO().WantTextInput`;
2. apply a pending layout load and the pending workbench operations
   (`DockLayout::workbenches.process()`) **before** `ImGui::SFML::Update`, because
   `imgui.ini` is consumed there;
3. run the shortcuts the event loops queued (`PendingShortcuts`: snapshot, tile,
   new panel, envelope editor) — they need a live ImGui frame and/or a pause;
4. read `FrameStats` off `SolverThreadState`'s atomics
   (`display_t`, `display_elapsed`, `display_iteration`, `display_mirror_serial`);
5. refresh `SolverControl::setThreadRunning()`;
6. sample the models — `panels_.updateAll()`, `env_histories_.sample()`,
   `tracked_points_/cuts_/topologies_`, `matrix_stats_.sample()` — but only when
   not paused and a solver exists; otherwise `panels_.updateDirty()` so a
   colorize change at a standstill still shows;
7. drop closed panels and editors, update the title;
8. build the window table, render the shell bars (top bar, status bar, rail: viewport side
   bars, submitted first so the work area is already reduced), then the dockspace hosts, then
   every entry of `buildWindowTable()` that is not popped out, then the project dialogs and
   the warning/error toasts;
9. service `structural_reconcile_requested` under a pause (see below);
10. `ImGui::SFML::Render()`, then grab the main window if a workspace or
    `saveWindowPng()` capture is pending (the only point where the back buffer
    holds the finished frame), then a pending layout save / project save;
11. `display()`, then `popouts_.pumpAll()` and `popouts_.processRequests()`, then
    `armCliScreenshot()` and `runPendingScreenshot()`; a finished capture with
    `exit` closes the window here;
12. consume `pending_stop`, poll the launch worker, consume `pending_launch`, then
    `pending_setup_import`.

Steps 11–12 exist because a stop or a launch destroys or replaces the
`SimulationSession` — and therefore the `SystemParameters` every window holds a
reference into — which may only happen with no ImGui frame open on any surface.

## Windows, panels and tabs

Two disjoint sets of things are drawn:

- **Singleton windows**, one instance each, aggregated in `WindowRegistry`
  (`include/gui/windows/window_registry.hpp`): `shell` (top bar, rail, status bar), `properties`,
  `shortcuts`, `parameters`, `dt_schedule`, `overview`, `run_summary`, `observables`,
  `topology`, `mode`, `tracked_points`, `tracked_cuts`, `benchmark`, `runstring`,
  `projects`, `timeline`, `snapshot_preview`, `snapshot_compare`, `history_matrix`.
  `control`, `setup`, `snapshots` and `developer` are not windows any more, and the
  Parameters window is gone: they are content providers whose rows the Properties window
  hosts in its rail tabs (`GuiContext::mode` selects whether a row writes the staged
  configuration, commits live or is Locked). `parameters` (a `ParameterEditor`) is the
  apply path of every registry edit, not a window.
- **Dynamic panels**, owned by models: `PanelManager::panels` (matrix viewers,
  each a `MatrixPanel`) and the envelope-editor manager. They are created and
  destroyed at run time and saved/restored as part of the layout.

The registration point is `buildWindowTable()` (`include/gui/core/window_dispatch.hpp`),
rebuilt every frame so the dynamic sets stay in sync. Each `WindowEntry` carries
the exact ImGui id, a menu label, the render call, the window's `open` flag and
its tab labels. The table is what renders a frame, what the popout menu offers,
and what the Developer → Screenshot capture iterates — so a window or tab can
never exist in one of those lists and not the others. Each entry is invoked
**exactly once per frame**, on the main surface or on the popout that hosts it,
because several windows do work before their `beginWindow` (GPU applies, history
sampling, queued `SetNextWindow*` state).

Windows never call `ImGui::Begin` directly. `beginWindow()` / `endWindow()`
(`include/gui/core/window_frame.hpp`) are the shared frame: they add the
pop-out affordance on the main surface, or expand the window to fill its own OS
window and offer "dock back". Editor windows (everything but Properties and the
dialogs; `editorTypeOf()`) additionally get the uniform editor header and the settings sidebar,
see [windows](/architecture/gui-windows.md#editor-frame-and-settings-sidebar). `tabBar()` draws a window's `TabPage` list as a user-reorderable tab bar (capture addresses pages by index, so order is irrelevant), and the
same `tabs()` method supplies the labels to `buildWindowTable()`. The only
exceptions are the dockspace host and the notification toasts, which are not
dockable subwindows.

`GuiContext` (`include/gui/core/gui_context.hpp`) is the sole coupling: a struct
of references to the services (`RenderWindow`, `SolverControl`, `ColormapStore`,
`MatrixRegistry`, `EnvelopeRegistry`, `DockLayout`, `PanelManager`,
`SnapshotManager`, `TimelineRecorder`, …), the session, and the per-frame
`FrameStats`, `PendingShortcuts` and the deferred request queue. Windows hold no
references to each other; cross-window interaction is a model call plus an open
flag.

`PopoutManager` hosts a popped-out window in its own OS window. It is not an
ImGui viewport: the window simply stops being submitted on the main surface and
starts being submitted, filling the viewport, on its own `ImGuiSurface`.

## The solver-pause contract

`SolverControl` (`include/gui/core/solver_control.hpp`) is the single seam to the
solver thread; the shared flags live in `SolverThreadState`
(`include/misc/solver_thread.hpp`): `paused`, `stop`, `solver_actually_paused`,
`pause_mutex` / `pause_cv`, `display_mutex`, the display atomics and
`display_mirror_serial`.

- **Pause**: `pauseForUpdate()` sets `paused`, then spins up to `kMaxWaitMs = 2000`
  waiting for `solver_actually_paused`, and reports idleness in
  `pauseConfirmed()`. `resumeAfterUpdate()` only resumes when this caller was the
  one that auto-paused.
- **Guard**: `ScopedSolverPause` is the RAII form. Anything about to mutate device
  storage must check `confirmed()` and abort otherwise. Every mutating window path
  is wrapped in one: parameter edits, envelope apply, snapshot take/restore, reset,
  structural reconcile.
- **Display lock**: `displayLock()` blocks and is for callers that must see a
  consistent frame (snapshot capture, project save, a mutation already parked);
  `lockDisplay()` is the non-blocking per-frame read the render thread uses,
  because the solver holds `display_mutex` across `syncDisplayMatrices()` and the
  analysis sampling, which on a large grid is far longer than a frame.
- **Dirty flags**: `markParametersDirty()` forces a plan re-record;
  `markParametersDirtyDebounced()` defers it by 250 ms while a baked parameter is
  being dragged, and `pollDebouncedDirty()` (called once per frame) fires it —
  otherwise a slider drag would be a recompile storm.
- **Structural deferral**: a timeline event can enable a matrix, which
  reallocates device storage. The solver thread only raises
  `structural_reconcile_requested`; `doFrame` consumes it under a pause and calls
  `Solver::refreshGuardsAndReconcile()`, after which `MatrixRegistry::build()` and
  `EnvelopeRegistry::build()` run in lockstep with the new storage.
- **No-thread case**: `setThreadRunning(false)` makes `pauseForUpdate()` report
  "safe to mutate, nothing to wait for", which covers the window between
  `initializeSolver()` and `startThread()` and the state after a stop.

## Launch and stop

`startLaunch()` kicks a worker that builds a `SimulationSession` and calls
`initializeSolver()` (device init, JIT warm-up, initial matrix dump) — formerly an
inline freeze of the whole window. `GuiContext::launch_busy` / `launch_stage`
let the Run tab paint a progress state and disable its button. `pollLaunchJob()`
adopts the finished session at the frame boundary, then `finishLaunch()` swaps,
rebuilds the registries and attaches the solver to `SolverControl`. A natural
end-of-run (`threadFinished()`) funnels into the same `pending_stop` request an
explicit Stop raises, so both leave the GUI in the same state: results retained,
window open. The frame joins the finished thread first, so a run stopped by the
non-finite guard (`SimulationSession::diverged()`) is already `Failed`: the divergence banner under
an error banner carries the message (there is no toast), its button opens the Run Summary window with
its "Run failed" card and the same text, and both stay until the next launch.

## The SFML / ImGui boundary

`source/gui/sfml/` holds only the code that is *directly* SFML- or
ImGui-SFML-dependent and structural:

| File | Why it cannot be backend-agnostic |
| --- | --- |
| `gui_app.cpp` | The application shell: owns `ImGuiSurface`, polls `sf::Event`s, drives `ImGui::SFML::Update` / `Render` / `display` |
| `gui_app_{session,project,screenshot}.cpp` | The rest of `GuiApp`: launch/stop, project save/import, batch capture |
| `../phoenix_gui.cpp` | Implements `PhoenixGUI`, including the headless stub (guarded by `SFML_RENDER`) |
| `imgui_surface.cpp` | Creates one OS window plus its ImGui, ImPlot and ImPlot3D contexts; `makeCurrent()` is the only place all three are switched together |
| `popout_manager.cpp` | Creates and destroys extra `sf::RenderWindow`s and their contexts |
| `app_icon.cpp` | Applies the embedded logo to an `sf::Window` |
| `panels/matrix_panel_window.cpp` | The matrix view window; its PNG export reads the texture back through `sf::Texture::copyToImage()` |

Everything else — ImGui/ImPlot widgets, windows, panels, models — is written
against ImGui alone and lives in `source/gui/{core,envelope,history,panels,render,widgets,windows}`.
The boundary is a convention, not a compiler check, and three files cross it:
`include/gui/core/render_window.hpp`, `include/gui/render/pixel_image.hpp`
(an `sf::Texture` behind an `ImTextureID`) and `source/gui/render/panel_export.cpp`
(offscreen `sf::RenderTexture` capture), plus `source/gui/core/shortcuts.cpp`,
which names `sf::Keyboard::Key` directly. All of them, like every file in the
tree, are inside `#ifdef SFML_RENDER`.

`ImGuiSurface` (`include/gui/core/imgui_surface.hpp`) is the reason the boundary
matters: ImGui-SFML gives every `sf::RenderWindow` its own `ImGuiContext`, which is
what makes a popout possible at all. All three library contexts must be switched
together, and `makeCurrent()` is the only place in the codebase that does so. For
the same reason the no-argument `ImGui::SFML::Shutdown()` is never used — it would
destroy the popouts' contexts too.

# Why

The GUI never steps the solver because two independent clocks would otherwise have
to agree: the solver runs as fast as the device allows while the UI repaints at
60–144 Hz, and a per-frame `iterate()` would either throttle the run to the frame
rate or make every panel's data an arbitrary mix of steps. Sampling published
mirrors under a generation counter separates the two rates without a second copy
of the state.

The pause handshake exists because the alternative — locking every solver data
structure for the GUI — would either stall the render thread inside a long step or
let an edit land mid-iteration. A park-and-confirm protocol makes the unsafe
window explicit and bounded, and `confirmed()` makes each caller decide what to do
when the park did not happen instead of assuming it did.

Frame-boundary deferral is the same argument applied to the object graph: a
launch or a stop replaces the session, and every window is holding a reference
into it, so those transitions are queued and executed where nothing is rendering.

# Related

- [GUI shell and Properties](/architecture/gui-shell.md) - top bar, rail, workbenches, Properties.
- [GUI windows](/architecture/gui-windows.md) - the editors, the hub and Runstring.
- [GUI widget kit](/architecture/gui-widget-kit.md) - sections, rows and buttons.
- [GUI analysis and data windows](/architecture/gui-analysis.md) - the tracker, snapshot, history and tool windows.
- [GUI design system and layout](/architecture/gui-design-system.md) - tokens, widgets, docking and layout files.
- [GUI state](/architecture/gui-state.md) - matrices and panels, projects, snapshots, the timeline recorder.
- [GUI capture](/architecture/gui-capture.md) - scripted screenshots.
- [Sessions and output](/architecture/session-and-output.md) - the session the GUI drives.
- [Solver](/architecture/solver.md) - the pause handshake's other side.
- [Parameter registry](/architecture/parameter-registry.md) - the table the editor renders.
- [Analysis](/architecture/analysis.md) - the series the windows plot.
- [Output files](/usage/output-files.md) - where snapshots and exports land.
