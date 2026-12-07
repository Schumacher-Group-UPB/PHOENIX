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
described in [Runtime](#runtime) below.

| File | Content |
| --- | --- |
| `include/system/zone_spec.hpp`, `source/system/zone_spec.cpp` | `Zone`, `GridSpec`, level coordinates, ring width, `auto` stacks (`resolveZones()`) |
| `source/system/zone_runstring.cpp` | The `--zone` grammar: `parseZoneTokens()`, `formatZone()` |
| `include/system/patch_hierarchy.hpp`, `source/system/patch_hierarchy.cpp` | `PatchHierarchy`: atlas packing, tables, nesting checks, `validateZones()` |
| `source/system/cli/parse_zone.cpp` | `SystemParameters::parseZoneClauses()` and `reportZones()`: reads grid, scheme, noise and envelopes |
| `include/solver/level_transfer.hpp`, `source/solver/level_transfer.cpp`, `kernels/dsl/level_transfer.dsl` | Device tables and the transfer kernel (see [Runtime](#runtime)) |

The library is free of solver, envelope and backend dependencies. The numerical scheme it encodes is the
NumPy reference; `PHOENIX_zone_test` compares the C++
tables with tables exported from it.

# How

## The `--zone` clause

`--zone` is repeatable; see [the CLI](/usage/cli.md#refinement-zones-experimental) for the user view.

| Form | Meaning |
| --- | --- |
| `x<2^l> cells <x0> <y0> <x1> <y1>` | Base cells, end exclusive. `x` is the column (first `--N` value), `y` the row. On a periodic axis the range may start below 0 or end above `N` and wraps over the edge. |
| `x<2^l> pos <X> <Y> width <W> <H>` | Centre and full size in physical units (parsed like an envelope's `pos` and `width`, including unit suffixes), snapped outward to base cells. |
| `auto x<2^l>` | A nested stack of levels 1..`l` around every spatially localized envelope term. |

`toRunstring()` writes every resolved zone as a `cells` entry (so `pos` and `auto` disappear and a run is
reproducible), in the order of the list. The order matters: on overlapping zones of one level the first
zone owns a shared cell.

### `auto` stacks

Every envelope term with a position and a width (pulse, pump, potential, initial state; any slot) gets a
stack, in slot and term order, coarse to fine. Formula (`expr`) and file-loaded terms have no footprint
and are skipped. A term's position is its initial one: time dependence and movement are ignored. `type
local` terms (grid normalized to -1..1) are scaled to physical units.

* The finest zone covers `pos +- width` per axis, snapped outward.
* Each coarser level grows by `nestingDistance(R) + 2` cells of that coarser level (converted to base cells,
  rounded up), where `R` is the ring width. For RK4 with the five-point stencil: 7 base cells for x2 around
  an x4, 4 for x4 around an x8.
* A term whose extent `2 * width` exceeds half the domain on either axis gets no zone (a homogeneous pump
  would otherwise refine everything); a term without any width is skipped. Both are reported as notes.
* On non-periodic axes the x2 zone is clipped to keep `nestingDistance` base cells from the walls and every
  finer zone to keep its parent distance. A level that becomes empty is dropped with all finer levels, with
  a warning; a stack with nothing left is dropped with a warning. On a periodic axis the stack wraps over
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
* **walls**: the ring of a zone stays inside the domain on non-periodic axes. Together with the stencil
  reach this means a level-1 zone keeps `nestingDistance` base cells from a wall (11 for RK4 / 5cell).
* the restriction stencil (2x2 children for the block mean, 4x4 for the fourth-order kernel) must lie
  inside the atlas block of the covered cell; the ring always provides this.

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
component, current and step buffer, with the halo of the hierarchy config, which is 0 at start-up because the solver chooses halos later) and the steps per base step (`4^l`). The same text is
printed at start-up.

## Transfer tables

Level `l >= 1` has these tables (`int32` flat indices, weights in small sets). Parent is level `l-1`; for
`l = 1` it is the base grid with its own halo.

| Table | Entries | Meaning |
| --- | --- | --- |
| `copy_dst/src` | used cells that are not the owner copy of their global cell but whose cell is owned by a core of this level | Copy from the owner. On overlap, the first zone in the list owns a core cell; the other copies and the ring cells covered by another zone's core read it. |
| `interp_dst/src/type` | all other used cells (ring cells outside every core) | 16 parent indices ordered `jy * 4 + ix` over ascending parent offsets (right child `-1..2`, left child `-2..1`) read from the parent's *owner* copies; `type = parity_x + 2 * parity_y` selects one of four weight sets (`interpolationWeights()`; 1D weights `(-7, 105, 35, -5)/128`, mirrored for the left child). |
| `restrict_dst/src` | every atlas copy of a parent cell covered by a core of this level | Destination: owner, overlapping cores and ring copies of the parent cell (on level 1: the base cell). Source: `taps^2` indices (`jy * taps + ix`) around the owner copy of the cell's first child; `restrictionWeights()`, offsets `{0,1}` (mean) or `{-1,0,1,2}` (fourth order). |
| `zero_dst` | every atlas cell outside every block, including the padding | Cleared at every fill. |

Writing the restriction into every copy (not only the owner) is required for accuracy; the table lists them
all. Cores are given in base cells, so each parent cell is covered whole.

Tables are produced for the whole hierarchy by the `PatchHierarchy` constructor, which is also the nesting
check. Ownership lookups use a coordinate-compressed map of the core rectangles instead of the dense
global arrays of the prototype, so deep levels (`N * 2^l` cells per axis) cost memory only in proportion to
the zones.

`SystemParameters::parseZoneClauses()` stores the resolved list in `zones` and the hierarchy built while validating
in `zone_hierarchy` (halos 0 until the solver chooses them), so the start-up summary does not rebuild it.

## Runtime

`Solver::initializeZoneLevels()` (called from `initialize()` after the base matrices) turns `SystemParameters::zone_hierarchy` into
levels. It rebuilds the hierarchy with the halos the solver chose (`HierarchyConfig::base_halo`/`atlas_halo` = `system.p.halo_size`),
creates for every level `l >= 1` its `KernelParameters` (`Solver::refined_levels_`: atlas `width x height`, one subgrid, `zero` boundary,
`dx_l`, `dt_l = dt_0 / 4^l`) and its `MatrixContainer` (`refined_matrices_`), and constructs a `LevelTransfer`, which uploads the tables once into
persistent device buffers. The base grid must be one subgrid; with zones the automatic subgrid layout and the autotuner's layout sweep are
fixed to 1x1, an explicit larger layout is an error.

The `level_transfer` kernel (one thread per table entry, `PHOENIX_TRANSFER_MODE` selects the table kind) performs

| Mode | Table | Operation |
| --- | --- | --- |
| zero | `zero_dst` | `dst = 0` |
| interpolate | `interp_dst/src/type` | `dst = sum_j src[16 i + j] * w[16 type + j]` |
| copy | `copy_dst/src` | `dst = dst[src]` (same atlas) |
| restrict | `restrict_dst/src` | `dst = sum_j src[T i + j] * w[j]` (`T = taps^2`) |

with the weights in the run's real precision. Every state component of the level is transferred (one launch per table kind and component;
empty tables launch nothing). Kernel and tables are specific to a table length (the entry count is baked), so every level compiles a few small variants.

`Solver::recordSuperstep(level, substep)` records, for a level that has a finer one: `fill(level+1)` (zero, interpolate the ring from the parent's
current state, copy overlaps), the step of `level`, four recursive supersteps of `level+1`, `restrictToParent(level+1)` (into every atlas copy of
the covered parent cells). Everything goes through `Dispatcher::launchInPlan()` into the one plan (CUDA graph or Vulkan command buffer), in fused
and sequential mode alike. The atlas is a static zero-ghost subgrid, so transfers write interior cells only; the base halo is refreshed by the plan head as
before. This is `Hierarchy.superstep` of the NumPy reference step for step.

Initialization (`LevelTransfer::initializeFromParent()`): after the base state exists, the core cells of level 1, 2, ... are interpolated from the parent
(`PatchHierarchy::coreInterpolation()`, a table built on demand because it has an entry per core cell), then every level is filled once. Like `Hierarchy.set_base`, the
base is not restricted at start: it keeps the user's state until the first superstep.

Refused with an error naming the planned phase: envelopes that are more than the initial state of a state component, stochastic noise, adaptive stepping,
imaginary time, FFT filters, SSFM, a multi-subgrid base. Batching is off while levels exist. At `finalize()` every atlas is dumped as `level<l>_<name>.npy`
(rings included, `[row, column]`) with `level<l>_blocks.txt` listing atlas size, ring and blocks (`zone ox oy w h gx0 gy0`).

Verified by gate scripts (`gate_a.py`: base composite and every core of nlse2d x2, x2/x4/x8, two overlapping x2 with an x4 across both and a
zone wrapping the periodic edge against the NumPy reference, 8e-15 relative; `gate_b.py`: fused equals sequential bit for bit, CUDA against Vulkan) and by
`PHOENIX_zone_runtime_test` (fixtures from `export_runtime_fixture.py`).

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
