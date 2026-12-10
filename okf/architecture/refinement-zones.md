---
type: Architecture
title: Refinement zones
description: The host-side zone model of supersampling zones - the --zone spec, validation and auto stacks, level coordinates, atlas packing and the transfer tables a later phase uploads.
resource: include/system/patch_hierarchy.hpp
tags: [zones, refinement, atlas, transfer-tables, experimental]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-12-07T00:00:00Z }
---

# What

A *zone* is a rectangle of base cells that is refined to the resolution x2, x4, x8, ... with two-way
coupling to its parent and subcycling (a level-`l` step is `1/4^l` of a base step). This page
describes the **host-only model**: parsing and validating zones, the level coordinates, the packing of
the zones of one level into an *atlas*, and the integer *transfer tables* that say how the atlas is
filled from its parent and restricted back. The model itself touches no solver code; the solver uses it as
described in [Refinement zones: runtime](refinement-zones-runtime.md).

| File | Content |
| --- | --- |
| `include/system/zone_spec.hpp`, `source/system/zone_spec.cpp` | `Zone`, `GridSpec`, level coordinates, ring width, `auto` stacks (`resolveZones()`) |
| `source/system/zone_runstring.cpp` | The `--zone` grammar: `parseZoneTokens()`, `formatZone()` |
| `include/system/zone_edit.hpp`, `source/system/zone_edit.cpp` | Editing support for the GUI: zone text (`formatZoneLines()`, `parseZoneLines()`), physical extents, `AllowedRegion` (cells a level may occupy; fit / shift of rectangles inside it), `moveZone()` (move a zone with the zones inside it) |
| `include/system/patch_hierarchy.hpp`, `source/system/patch_hierarchy.cpp` | `PatchHierarchy`: atlas packing, tables, nesting checks, `validateZones()` |
| `source/system/cli/parse_zone.cpp` | `SystemParameters::parseZoneClauses()` and `reportZones()`: reads grid, scheme, noise and envelopes |
| `include/solver/level_transfer.hpp`, `source/solver/level_transfer.cpp`, `kernels/dsl/level_transfer.dsl` | Device tables and the transfer kernel (see [runtime](refinement-zones-runtime.md)) |

The library is free of solver, envelope and backend dependencies. The numerical scheme it encodes is the
NumPy reference `tests/zones/multilevel.py`; `PHOENIX_zone_test` compares the C++
tables with tables exported from it.

# How

## The `--zone` clause

`--zone` is repeatable; see [the CLI](/usage/cli.md#refinement-zones-experimental) for the user view.

| Form | Meaning |
| --- | --- |
| `x<2^l> cells <x0> <y0> <x1> <y1>` | Base cells, end exclusive. `x` is the column (first `--N` value), `y` the row. On a periodic axis the range may start below 0 or end above `N` and wraps over the edge. |
| `x<2^l> pos <X> <Y> width <W> <H>` | Centre and full size in physical units (parsed like an envelope's `pos` and `width`, including unit suffixes), snapped outward to base cells. |
| `auto x<2^l> [core <f>] [margin <cells>] [min <cells>] [max <cells>]` | A nested stack of levels 1..`l` around every spatially localized envelope term. |

`toRunstring()` writes every resolved zone as a `cells` entry (so `pos` and `auto` disappear and a run is
reproducible), in the order of the list. The order matters: on overlapping zones of one level the first
zone owns a shared cell.

A zone that lies completely inside another zone of the **same level** is redundant (the same factor inside the same factor adds no resolution) and is merged into the larger one:
`mergeContainedZones( zones, grid )` (`zone_edit.hpp`) drops it (`zoneContains()`, modulo the period on a periodic axis), keeps the first of exactly equal zones and the order of the rest, and
leaves partially overlapping zones, zones of other levels (finer zones inside the merged zone stay, they are still inside the surviving zone) and empty zones (rejected by `validateZones()`) alone. Every
entry of a requested list goes through it before validation: the command line (`parseZoneClauses()`, so also the zones an `auto` stack resolves to), `Solver::setZones()` (so a `--timeline` `--zone` event and the
GUI), `moveZone()`, and the GUI commit (`SetupWindow::commitZones()`); `SystemParameters::mergeZones()` does the merge and prints one info line naming the number of absorbed zones. The stored list, the staged GUI text
and the timeline record are the merged list.

### `auto` stacks

Every envelope term with a position and a width (pulse, pump, potential, initial state; any slot) gets a
stack, in slot and term order, coarse to fine. Formula (`expr`) and file-loaded terms have no footprint
and are skipped. A term's position is its initial one: time dependence and movement are ignored. `type
local` terms (grid normalized to -1..1) are scaled to physical units.

* The finest zone covers `pos +- core * width` per axis, snapped outward (`core` defaults to 1). `min` / `max` then grow it or cut it
  around its centre to that many base cells per axis.
* Each coarser level grows by `nestingDistance(R) + 2` cells of that coarser level (converted to base cells,
  rounded up) plus `margin` base cells (default 0), where `R` is the ring width. For RK4 with the five-point stencil: 7 base cells for x2
  around an x4, 4 for x4 around an x8.
* A term whose extent `2 * width` exceeds half the domain on either axis gets no zone (a homogeneous pump
  would otherwise refine everything); a term without any width is skipped. Both are reported as notes.
* On non-periodic axes the x2 zone is clipped to keep `nestingDistance` base cells from the walls and every
  finer zone to keep its parent distance. A level that becomes empty is dropped with all finer levels, with
  a warning; a stack with nothing left is dropped with a warning. A cut level is reported with its wanted and kept cells, saying whether the
  finest zone still covers the whole envelope. On a periodic axis the stack wraps over
  the edge, capped at one period.
* Stacks of several terms may overlap; a zone identical to an earlier one is kept once.

## Validation rules

`validateZones()` raises `ZoneError` with a message naming the zone:

* the factor is a power of two >= 2 (up to x64); SSFM with zones is an error;
* the rectangle is non-empty and inside the domain (periodic axes: at most one period);
* a zone on level `l` needs a zone on every level below it;
* **nesting**: every parent cell read by the bicubic ring fill of every ring cell, and every parent cell
  written by the restriction, lies in a parent core (for level 1: inside the domain, wrapping on periodic
  axes). An x4 zone may therefore span two overlapping or touching x2 zones, but not a gap between them;
* **walls**: the ring of a zone stays inside the domain on non-periodic axes; the error names every wall the ring crosses
  (x-min, x-max, y-min, y-max). Together with the stencil
  reach this means a level-1 zone keeps `nestingDistance` base cells from a wall (11 for RK4 / 5cell).
* the restriction stencil (2x2 children for the block mean, 4x4 for the fourth-order kernel) must lie
  inside the atlas block of the covered cell; the ring always provides this.

`ZoneError::zone` is the index of the offending zone in the validated list (-1 for errors about the whole list), so an editor can attach the message to a row. `AllowedRegion` (zone_edit.hpp) restates the nesting and wall rules as a set of base cells for the GUI (distance `ceil(nestingDistance / 2^(l-1))` base cells inside the union of the level-`l-1` zones, `nestingDistance` from non-periodic walls on level 1); the zone test pins it against `validateZones()`.

The ring width is `R = 4 * k_max * stencil_radius + 2` level cells, where `k_max` is the stage count of the
selected scheme (`SchemeSpec::maxStage()`) and `stencil_radius` the reach of the hamilton stencil (1 for
`5cell`/`9cell`, 2 for `9cell4th`). The distance a child core must keep from the edge of its parent cores
is `nestingDistance(R) = ceil(R/2) + 2` parent cells: the ring in parent cells plus the reach of the
bicubic stencil (RK4: 11, DP45: 17, NSRK78: 29). The restriction kind is the block mean for a stochastic
run (`stochastic_amplitude != 0`) and the fourth-order kernel `(-1, 9, 9, -1)/16` per axis otherwise.

## Coordinates

The base grid is node-centred: `x_i = -L/2 + i * dx0`, `dx0 = L/(N-1)`. A base node is treated as a cell
of width `dx0` centred on the node; its 2x2 children are centred at `x_i +- dx0/4`. Level-`l` cell `g`
(global index on the level lattice, `0 <= g < N * 2^l`) has its centre at

```
x = -L/2 - dx0/2 + (g + 1/2) * dx0 / 2^l        (cellCentre())
```

and the spacing is `dx0 / 2^l` (`cellSpacing()`). Periodic axes have the period `N` cells on level 0 and
`N * 2^l` on level `l`. This differs from the cell-centred proto only by the half-cell shift of the origin.
Zones are given in base cells, so a zone `[x0, x1)` covers level-`l` cells `[x0 * 2^l, x1 * 2^l)`.

## Atlas packing

All zones of one level are packed into one dense grid. Block `j` holds the core of zone `j` plus the ring
`R` on every side, `(w + 2R) x (h + 2R)` level cells; blocks are stacked along y, all starting at column 0
(the layout of `Hierarchy._layout`). The atlas width and height are the block extents rounded up to a
multiple of 32 (`kAtlasPad`); cells outside every block are unused and zeroed. The atlas is never periodic,
so it behaves like one subgrid with a zero boundary for every kernel.

Memory layout (the one `PHOENIX_GEOM_*` and the DSL kernels use for a single subgrid): row-major with the
halo `h` of the matrices around the grid; atlas cell `(x, y)` (column, row) is at the flat index

```
(y + h) * (width + 2h) + (x + h)         (LevelAtlas::flat(), unflat() is the inverse)
```

`HierarchyConfig` takes the halo of the atlas matrices and of the base matrices, so the tables carry the
final indices; `halo = 0` gives the plain `y * width + x`. `PatchHierarchy::describe()` prints, per level,
the number of zones, the atlas size, the memory of the state components at the run precision (every state
component, current and step buffer, with the halo of the hierarchy config, which is 0 at start-up because the solver chooses halos later), the steps per base step (`4^l`)
and the memory of the transfer tables (below). The same text is printed at start-up and by `--validate`.

## Transfer tables

Level `l >= 1` has these tables (`int32` flat indices, weights in small sets). Parent is level `l-1`; for
`l = 1` it is the base grid with its own halo.

| Table | Entries | Meaning |
| --- | --- | --- |
| `copy_dst/src` | used cells that are not the owner copy of their global cell but whose cell is owned by a core of this level | Copy from the owner. On overlap, the first zone in the list owns a core cell; the other copies and the ring cells covered by another zone's core read it. |
| `interp_dst/src/type` | all other used cells (ring cells outside every core) | 16 parent indices ordered `jy * 4 + ix` over ascending parent offsets (right child `-1..2`, left child `-2..1`) read from the parent's *owner* copies; `type = parity_x + 2 * parity_y` selects one of four weight sets (`interpolationWeights()`; 1D weights `(-7, 105, 35, -5)/128`, mirrored for the left child). |
| `restrict_dst/src` | every atlas copy of a parent cell covered by a core of this level | Destination: owner, overlapping cores and ring copies of the parent cell (on level 1: the base cell). Source: `taps^2` indices (`jy * taps + ix`) around the owner copy of the cell's first child; `restrictionWeights()`, offsets `{0,1}` (mean) or `{-1,0,1,2}` (fourth order). |
| `zero_dst` | every atlas cell outside every block, including the padding | Cleared at every fill. |

The tables live twice: as `int32` vectors in the hierarchy (host) and as device buffers uploaded by `LevelTransfer`, so `tableBytes()` is the
cost of each side. They are the dominant non-state memory: a ring cell costs 68 bytes (16 interpolation sources, destination, type), a restricted cell
`4 * taps^2 + 4` bytes (68 for the fourth-order kernel), and a large x4 or x8 zone reaches hundreds of MiB. The per-cell global maps `cell_gx` / `cell_gy`
(8 bytes per atlas cell) are held on the host and uploaded with the halo for the envelope helpers. During initialization the core interpolation table of one
level exists additionally on both sides (69 bytes per core cell, `coreInterpolationBytes()`), freed after use. The summary prints all three figures.

Writing the restriction into every copy (not only the owner) is required for accuracy; the table lists them
all. Cores are given in base cells, so each parent cell is covered whole.

Tables are produced for the whole hierarchy by the `PatchHierarchy` constructor, which is also the nesting
check. Ownership lookups use a coordinate-compressed map of the core rectangles instead of the dense
global arrays of the prototype, so deep levels (`N * 2^l` cells per axis) cost memory only in proportion to
the zones.

`SystemParameters::parseZoneClauses()` stores the resolved list in `zones` and the hierarchy built while validating
in `zone_hierarchy` (halos 0 until the solver chooses them), so the start-up summary does not rebuild it.

## Moving a zone

`moveZone( zones, i, dx, dy, grid, rules )` returns the list in which zone `i` and the zones that lie completely inside it are shifted by `(dx, dy)` base cells. The zones moved with it are found recursively:
a zone of the next finer level that lies completely inside a moved zone (modulo the period on a periodic axis) moves too; a zone that only overlaps a moved zone, or lies inside it on a deeper level only through an unmoved zone, stays. The moved list is merged (a zone moved into a zone of its level is absorbed) and validated by
`validateZones()` like any other, so a collision with a wall, a violated nesting distance or an overlap-induced gap is rejected with a `ZoneError` and nothing changes. Moves are whole base cells (`snapToBaseCells()` rounds a physical drag), so a moved zone changes table contents only.
`PatchHierarchy::coreTransfer()` tells which core cells of a new list existed in the old one (see [changing zones during a run](refinement-zones-runtime.md#changing-zones-during-a-run)).

## Runtime

The solver turns the hierarchy into refined levels, runs them with a superstep per base step and evaluates envelopes on them; see
[Refinement zones: runtime](refinement-zones-runtime.md).

# Why

The prototype showed that a wide ring (`4 * k_max * radius + 2` cells) with a bicubic fill, the fill taken
from the parent at the same time, the fourth-order restriction and writing into every copy are what keep
the error of a refined zone at the level of the uniformly fine grid. The ring is derived from the scheme
instead of being a constant because the contamination from the block edge spreads `k_max * radius` cells per
step. Zones snap to base cells so that a zone's cells are whole parent cells (the restriction never splits
one) and so that moving a zone later changes table contents only. Level coordinates are cell-centred so
that white noise keeps its variance law across levels (`1/dV` terms), which the node-centred injection
cannot. Tables are plain integer vectors because the transfer kernel reads them as data: changing zones
re-uploads tables and does not re-record the plan.

Decisions where the plan was silent: `auto` growth and clipping rules as above; the wall rule is checked
twice (ring inside the domain, then the parent stencil inside the domain); `auto` zones whose finest level
no longer fits are cut to the levels that fit instead of being dropped as a whole. Verified by
`PHOENIX_zone_test` against eight NumPy reference configurations (single x2, x2/x4/x8 stack, overlapping,
touching, an x4 spanning two x2 zones, zones wrapping a periodic edge, mean and fourth-order restriction).

# Examples

```bash
# an x2 zone, an x4 zone nested in it (experimental)
PHOENIX --N 256 256 --L 100 100 --zone x2 cells 60 60 200 200 --zone x4 cells 90 90 170 170

# stacks around the pulse, up to x8
PHOENIX --envelope initial_state 1 add width 5 5 pos 10 -10 --zone auto x8
```
