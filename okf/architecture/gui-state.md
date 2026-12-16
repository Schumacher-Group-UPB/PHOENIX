---
type: Architecture
title: GUI state: matrices, projects and snapshots
description: The matrix registry and panel manager, the .phoenix project reader and writer, the snapshot manager and the timeline recorder.
resource: include/gui/windows/snapshot_manager.hpp
tags: [gui, snapshots, projects, timeline]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-25T00:00:00Z }
---

# What

What the GUI keeps and persists besides the window layout: the descriptors that point at the
solver's matrices and the panels that colourise them, the `.phoenix` project archive, the in-memory
and on-disk snapshots, and the recorder that turns GUI edits into timeline events.

# How

## Matrices and panels

`MatrixRegistry` (`include/gui/core/matrix_registry.hpp`) holds one
`MatrixDescriptor` per displayable matrix, built from the active system
document's declared slots. A descriptor points **straight at** the solver's
`DeviceMatrix<Type::complex>` / `<Type::real>` objects. That is why `detach()` is
mandatory before the solver is destroyed: a dangling descriptor is a read of
freed memory, not a blank panel. `MatrixDescriptor::displayView()` returns a `DisplayView` (complex or real pointer plus size) over the host display mirror; callers hold the display lock while reading it. `PanelManager::updateAll()` refreshes textures
once per published frame, gated on `FrameStats::mirror_serial`, honours each
panel's freeze and `download_every`, and takes the display lock through
`SolverControl::lockDisplay()` — non-blocking, 1 ms budget, skip the frame on
failure. With refinement zones the same refresh also copies the level atlases of the panel's matrix under that lock (`Solver::levelDisplayData()`, filled by `Solver::syncLevelDisplay()` only while `SolverThreadState::level_display_wanted` is set; see [zones runtime](refinement-zones-runtime.md#display-in-the-gui)). After a stop the panels keep working from buffers they own
(`addResult`, `refreshResultIfDirty`, `retainedResultBytes`).

## Projects

`PhoenixProject` (`include/system/phoenix_project.hpp`) is the `.phoenix`
reader/writer and is deliberately GUI-free so a headless build can consume it.
The archive is a zip of manifest, `config.runstring`, `state.json`, `matrices/`,
and the optional `layout.ini`, `panels.json` (panel state, window flags and the UI scale setting, see
[UI scale](/architecture/gui-design-system.md#ui-scale)), `timeline.json`, `provenance.json`,
`snapshots/` and `system.definition`. `phoenix_project.cpp` holds `save()`,
`load()` and the single-member readers, `phoenix_manifest.cpp` the manifest and
provenance JSON codec, and `phoenix_matrix_members.cpp` the matrix and snapshot
member I/O; they share `include/system/detail/phoenix_project_internal.hpp` and
the zip wrapper `phoenix_archive.hpp`.

`PhoenixSaveData` is the whole input: the runstring (authoritative — the rest of
the manifest is provenance), version/git/host/backend/device/precision, iterator
and RNG engine, seed and step, grid and boundaries, the matrix container format,
optional resume state, the refinement-zone level cores (`patches/<name>.patches.npz`, one per state component, see [zones runtime](refinement-zones-runtime.md#capturing-and-restoring-the-level-state)), and the embedded system definition with its FNV-1a hash.
`PhoenixProfile` chooses how much of it is written: `ConfigOnly`, `ConfigState`
or `Full`. On the GUI side a save or load is a *request*, not a call:
`ProjectSaveRequest` / `SetupImportRequest` are queued and consumed at the frame
boundary, saves after `Render()` (accurate geometry) and loads at the
session-replacing boundary.

## Snapshots

`SnapshotManager` (`include/gui/windows/snapshot_manager.hpp`) captures the full
simulation state, not just the wavefunction: per-component host vectors keyed by
declared state name (`states`, or `state_paths` for disk-backed), the grid it was
taken on, the envelope runstrings, the `KernelParameters`, and the declared system
values, and with refinement zones the zone list and the owner cores of every refined level (`zones`, `levels`; restored with `Solver::setZones()` and `Solver::applyLevelCores()`, see [zones runtime](refinement-zones-runtime.md#capturing-and-restoring-the-level-state)). `SnapshotStorage` is `RAM`, `Disk` (under `<outputPath>/snapshots/`, written
by a background task) or `Both`; `max_snapshots` bounds the RAM set and drops the oldest.
The files are written by `Output::writeMatrixFile()` (`include/misc/matrix_io.hpp`)
at full round-trip precision with the `LX LY DX DY TIME` header the solver's own
matrix output uses, and read back through `probeMatrixFile()` / `loadMatrixFromFile()`.
The write tasks are `std::future`s owned by the manager: it joins them before
deleting a snapshot's files and when it is destroyed. `HistoryIndex` reads the
same header through `probeMatrixFile()` (`MatrixProbe::has_geometry`, `Lx`, `Ly`,
`dx`, `dy`, `t`), so no GUI file parses a matrix header by hand.
`restoreSelected()` refuses a grid of a different shape rather than resizing.
`restoreInitial()` is the Reset path and touches exactly what its
`SystemParameters::ResetFlag` bitmask names (matrices / params / envelopes).

The Snapshots window lists a snapshot that still carries its default time label as "Snapshot N" and shows the time only in its Time column; a renamed one keeps its name.

Snapshots are taken, restored and reset under a `ScopedSolverPause`; the `S`
shortcut, the Data tab and `snapshot_compare` all go through the same
calls. `toPhoenixSnapshot` / `fromPhoenixSnapshot` convert to and from the
project representation, whose snapshots carry a generic matrix list instead.

The `snapshot` processing channel (`--process snapshot at <t>... [exactly]`) takes the same
snapshot from the run. The solver thread calls the session's snapshot sink at the event;
`GuiApp::onSessionLaunched()` installs it, and it only runs the static
`SnapshotManager::capture()` (a host copy of the state, no manager state touched) and
queues the result with `enqueue()`. The GUI thread stores the queue once per frame through
`drainIncoming()` and `add()`, which apply the label, the storage mode and the RAM cap, so
the snapshot list is never touched from two threads. Without a GUI there is no sink and the
events are skipped with one warning.

## Timeline recorder

`TimelineRecorder` (`include/gui/core/timeline_recorder.hpp`) writes GUI-driven
changes into the backend-owned `ChangeTimeline` (`SystemParameters::timeline`), so
`--timeline` replay, the Timeline window and recording all share one instance.
`record()` appends a discrete event and marks it already applied, because a
live-recorded change *was* applied when it was made. `beginOrContinueGesture()` /
`endGesture()` coalesce a slider drag or a typed field into exactly one event by
overwriting the last entry while the gesture is held.

# Why

Descriptors point straight at solver storage because a copy of every displayable matrix would
double device-host traffic; the price is the mandatory `detach()` before the solver dies.
Saves and loads are queued requests, not calls, because they must run where no ImGui frame is open
and no window holds a stale session reference.

# Related

- [The GUI](/architecture/gui.md) - the frame loop that consumes these requests.
- [Solver](/architecture/solver.md) - the display mirror the panels read.
- [Sessions and output](/architecture/session-and-output.md) - the matrix file format the snapshots reuse.
