---
type: Reference
title: Command line
description: The structure of a PHOENIX run string and the flags that select the system, grid, integrator and output.
resource: bin/PHOENIX --help
tags: [cli, runstring, reference]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

A PHOENIX run is one flat argument list. There are no positional arguments and no
config object: every clause is a keyword followed by its values, and the
`--system` clause additionally accepts the parameters of the selected system as
bare `<name> <value>` pairs.

```
PHOENIX --system <name|path> [<param> <value> ...] [options]
        [--N <nx> <ny>] [--L <lx> <ly>] [--boundary <spec> [<spec>]] [--backend <name>]
        [--envelope <slot> <amp> <behaviour> ...]...    (repeatable)
        [--time <END> [step <DT>] [at <T> step <DT>] ...]
        [--solver <scheme> [fused|sequential|auto] [adaptive ...] ...]
        [--process output <WHAT> <params...>]...                (repeatable)
        [--process <channel> every <X> | at <t>... | never]...  (repeatable)
        [--path <dir>]
```

### Divergence guard

The `stability` processing channel (`--process stability at 5% 10% 50% 100%` by default,
approximate; `--process stability every <X> [exactly]` or another `at` list to change it,
`--process stability never` to switch off) scans the host state for NaN or infinity at
each tick and re-evaluates the system's `stability_omega` to tighten a default step; a
check also runs once at the end of the run unless a tick already did. A run with
`--process stability never` (or a run too short for a tick) is checked only at the end.

### Exit status

0 for a run that completed, 1 for a rejected configuration or a failed run, 2 for an
unknown flag, and 3 when the state became non-finite: the run stops and prints
`state became non-finite at t = ... ps ...; reduce it with --time <END> step <DT>`.
With `--screenshot ... exit` a diverged run also exits 3 and `screenshots.json`
carries an `error` field.

An unknown dash-prefixed flag is an error (exit status 2) with a "did you mean"
suggestion; `--tend 5000` is not a flag, use `--time 5000`. The complete,
always-current reference is `PHOENIX --help markdown verbose`; this page describes
the grammar and the reasons.

A first run (the QUICK START of `--help`):

```bash
PHOENIX --system gpscalar gamma_c 0.15 \
        --N 256 256 --L 100 100 --boundary periodic \
        --envelope pump 15 add width 10 10 \
        --time 500 --process output all every 5ps exactly \
        --path data/quickstart
```

# How

## Selecting the system

```bash
PHOENIX --system gpscalar gamma_c 0.15 m_eff 5.7e-4
PHOENIX --system ./my.system my_gain 2.5
PHOENIX --system ./my.system --help
```

`--system` takes a built-in name or a path to a `.system` file. The parameters
that follow it are that system's declared scalars, in `<name> <value>` form;
values accept unit suffixes and the declared range is enforced. `--system
gpscalar --help` prints the parameters *of gpscalar* with their defaults, ranges
and descriptions — the parameter half of `--help` is always system-scoped.
[System files](/usage/systems.md) lists the built-ins;
[custom kernels](/usage/custom-kernel.md) explains how to write one.

## Envelopes

Spatial and temporal profiles are configured per declared envelope slot:

```
--envelope <slot>[+<slot>...] <amp> <behaviour> [width <wx> <wy>] [pos <px> <py>]
                  [exponent <n>] [charge <m>] [type <shapes+modifiers>]
                  [momenta <k0x> <k0y>] [ads <mode>] [move <kind> <p...>]
                  [compute <auto|cached|device>] [cache_after <n>]
                  [time [<kind>] [t0 <t>] [sigma <t>] [freq <f>]]
--envelope <slot> <amp> <behaviour> expr "<formula in x, y>" [compute ...] [time ...]
```

`amp` and `behaviour` are positional and required; everything else is a named
keyword in any order. A bare number where a keyword is expected is an error. `behaviour` combines (or replaces) the slot's earlier
components and carries modifiers: `add`, `subtract`, `multiply`, `divide`,
`replace`, `max`, `min`, `average`, plus `adaptive`, `complex`, `conjugate`,
`real`, `imag`. `type` joins shapes and modifiers with `+`: shapes `gauss`
(default), `sech`, `lorentz`, `disk`, `parabola`, `sinc`, `exp`, `lattice`,
`cross`; modifiers `ring`, `outerExponent`, `normalize`, `local`. A loaded
profile is `--envelope <slot> load <path> <amp> <behaviour>`; a loaded temporal
profile is `time load <path>` and must be three columns `t real imag`.

A slot may be given more than once; the components stack in order. Slots joined with
`+` (`--envelope pump_plus+pump_minus 100 add width 8 8`) receive the same components, each
slot keeping its own copy. The runstring writer merges slots that hold identical envelopes
back into one `a+b` clause, so a shared TE/TM drive round-trips as one clause.
Presets use the same text, see [Envelope text and presets](#envelope-text-and-presets). Declared
slots for `gpscalar` are `initial_state`, `initial_reservoir`, `pump`, `pulse`,
`potential` and `fft_mask`; `gptetm` adds the `_plus` / `_minus` variants. An
undeclared slot name is an error.

### Formula components

`expr "<formula>"` replaces the shape keywords by a formula in the grid coordinates, written
in the observable-expression grammar (`+ - * / ^`, `exp`, `sin`, `cos`, `sqrt`, `tanh`,
`abs`, `step`, `atan2`, `arg`, `min`, `max`, ...):

```
--envelope pump 100 add expr "exp(-(x^2+y^2)/100)" time constant
--envelope pump 3 multiply expr "step(30-r)*cos(4*phi)"
```

The variables are `x` and `y` (aliases `coord_x`, `coord_y`), `r = sqrt(x^2+y^2)` and
`phi = atan2(y, x)` (unary minus binds looser than `^`, so `-r^2` is `-(r^2)`), all in mum from the grid centre on the solver's node-centred grid
(`x = -L/2 + dx*col`, `dx = L/(N-1)`), plus `pi` and `e`. The value is `amp * f(x, y)`; the
formula may be complex valued, and every behaviour, modifier and `time` clause applies as for
any other component. Matrices, parameters and derivatives are not available. `width`, `pos`,
`exponent`, `charge`, `type`, `momenta`, `ads` and `move` describe a built-in shape and are
rejected next to `expr`; put them in the formula (shift with `x - x0`). The formula is
evaluated on the host each time the envelope is built, including GUI and timeline rebuilds, so
the term is always a cached matrix: it is never inlined into the kernel, and a time-dependent
operator chain containing one is refreshed on the host every step like a `load` term. Quote
the formula; a leading `-` is shielded with a space by the writer, and a formula that starts with `-` can be
typed directly (`expr "-x^2"`): the token after `expr` is never read as a flag. A formula that evaluates to inf or
nan anywhere on the grid is an error naming the formula.

### Operator chains

A slot whose components are all `add` keeps one buffer per spatial/temporal signature,
and each buffer's temporal profile is applied by the kernel. Any other behaviour turns
the slot into one ordered operator chain, combined term by term, where each term's
temporal factor is the product of its `time` components. The chain is then classified:

- **Separable**: the chain is exactly `S(x) * T(t)`. This holds when every time-dependent
  factor is real-valued (`gauss`, `cos`, or `iexp` with `freq 0`) and the factors carried
  by the running value and by each term agree: `multiply` multiplies them, `replace` takes
  the term's, `adaptive` multiplies the term by the running value's, `divide` must divide
  by a constant term, and every other operator (`add`, `subtract`, `average`, `max`, `min`)
  needs both sides to carry the same components. A chain of constant terms is always
  separable. `S` is computed once like any cached envelope and the kernel multiplies
  `T(t)` in through the slot's temporal amplitude, interpolated within the step like any
  other temporal profile.
- **Temporal**: otherwise (for example a constant term followed by a `max` term with a
  `gauss` drive, or any complex `iexp` factor). The chain is evaluated inside the kernel
  every step with each term's temporal factor computed from `t` (`compute auto` resolves
  to `device`, and `compute cached` is overridden with a warning). Like a moving envelope,
  such a layer is evaluated at each Runge-Kutta stage's own time `t_n + c_i dt` (the step
  start plus the stage node; SSFM samples the step start, like its temporal amplitudes),
  and it disables step batching.
- A temporal chain holding a file-loaded profile (`load`), a formula (`expr`) or a `time load` component
  cannot be inlined. It stays a cached matrix that is re-evaluated on the host every step;
  the run warns about it, and batching is disabled.

Initial conditions (`& init envelope`) and FFT masks never apply temporal profiles: a
separable chain yields `S`, a temporal chain is evaluated with every temporal factor set
to 1, the same as an `add` envelope ignores its `time` components there.

### Envelope text and presets

One module writes and reads the `--envelope` clauses: `EnvelopeText::clause()` writes one
envelope for one or more slots, `EnvelopeText::clauses()` writes every slot of a registry
(merging identical slots into `a+b`), `parseSlots()` reads the clauses of a command line and
`parseClause()` reads clause text into an envelope without touching a run, reporting problems
as messages. `SystemParameters::toRunstring()`, snapshots, timeline events and presets all use
it, so every envelope the writer produces parses back to the same envelope, including paths and
formulas with spaces (they are quoted).

A preset is the clause text in `<workspace>/presets/envelopes/<name>.env` (`#` comment lines
allowed), managed by `EnvelopePresets::save/load/list/remove`; names use letters, digits, `_`,
`-`, `.` and spaces. Noise layers of the GUI envelope editor are not part of an envelope and are
not serialized; the run-level equivalent is `--initRandom`.

## Grid and boundaries

| Flag | Meaning |
| --- | --- |
| `--N <Nx> <Ny>` | Grid **points** per axis (default `400 400`). Points span `-L/2 .. +L/2` inclusively, so `dx = L/(N-1)`. |
| `--L <Lx> <Ly>` | System size in the system's length unit (default `100 100` µm). |
| `--boundary <spec> [<spec>]` | `zero` (reflecting wall, default), `periodic`, `absorber <c>` with `0 <= c <= 1` (the ghost is `(1 - c)` times the adjacent interior cell: `0` a lossless zero-flux mirror, `1` the zero wall, continuous in between; a value outside the range is rejected), `dirichlet <v>` (wall held at the constant `v`) or `neumann [<g>]` (outward normal derivative `g`, default 0: a zero-flux wall). One spec applies to both axes, two specs apply x then y. `dirichlet` and `neumann` refresh the halo every step (batched steps included) and run fused when both axes are walls on one subgrid; next to a `periodic` or `absorber` axis, or on several subgrids, fused falls back to sequential. `zero` and `absorber` walls run fused in every layout. SSFM supports `periodic`, `zero` (`dirichlet 0`) and `neumann 0` per axis and rejects the rest. |

## Refinement zones (experimental)

```bash
--zone x<2^l> cells <x0> <y0> <x1> <y1>
--zone x<2^l> pos <X> <Y> width <W> <H>
--zone auto x<2^l> [core <f>] [margin <cells>] [min <cells>] [max <cells>]
```

`--zone` declares a supersampling zone: a rectangle of the base grid that is to be refined to x2, x4,
x8, ... with two-way coupling and subcycling (a level-`l` step is `1/4^l` of a base step). It is
repeatable and **experimental**: the zones are simulated, envelopes (pump, pulse, potential, any slot) are evaluated at
the cell centres of every level (a file-loaded envelope is interpolated bilinearly from its base matrix) and the reservoir is refined with the
wavefunction. A run with zones prints the atlas, memory (state and transfer tables) and substep summary, also under `--validate`;
the base output is the composite (the restriction of every zone is written into it) and each level's atlas is dumped
at the end as `level<l>_<name>.npy` plus `level<l>_blocks.txt` (block offsets). Next to every state matrix written in full the zone cores are written as `<name>.patches.npz` (`.patches.txt` for `txt` output); see [patch files](/usage/output-files.md#refinement-zone-patch-files).
Zones are written back by `toRunstring()` as `cells` entries. The GUI edits them in Properties > Grid > Refinement zones and with the Zone tool of the 2D panel ([GUI windows](/architecture/gui-windows.md#editing-refinement-zones)).

Zones work with every system (`gpscalar`, `nlse2d`, `gptetm`, custom `.system` files with any number of state components) and every fixed-step Runge-Kutta scheme (the embedded pairs run as fixed step), fused or sequential, on CUDA and Vulkan; a larger scheme needs a larger wall distance (see the rules below). Not supported with zones, and refused at start with an error naming the feature: stochastic noise, adaptive time stepping,
imaginary time, SSFM and an envelope chain re-evaluated on the host every step. The `--fft` mask filter works with zones (see `--fft` below). The base grid runs as a
single subgrid. The level cells start from the initial-state envelopes evaluated on the level's own cells; a component seeded with `--initRandom` or fed by a file-loaded envelope term is interpolated from the base (bicubic, coarsest level first) instead. The base is left as it is.

* `cells`: base cells, end exclusive; `x` is the column (first `--N` value), `y` the row. On a periodic
  axis a range may start below 0 or end above `N` and wraps over the edge.
* `pos`: centre and full size in physical units, with unit suffixes like an envelope's `pos` and
  `width`; snapped outward to base cells.
* `auto x<2^l>`: a nested stack x2 ... x<2^l> around every spatially localized envelope term (pulse,
  pump, potential, initial state; anything with a position and a width). The finest zone covers
  `pos +- core * width`; coarser zones grow by the nesting distance plus 2 parent cells plus `margin`. Envelopes covering more
  than half the domain on either axis get no zone. Positions are the initial ones; time dependence and
  movement are ignored (give an explicit zone, or `core`, to cover a moving envelope's path).
  Options, in any order, each at most once: `core <f>` (default 1) scales the finest zone's half-width relative to the
  envelope width; `margin <cells>` (default 0) adds base cells on every side of each coarser zone; `min <cells>` and
  `max <cells>` clamp the finest zone's size per axis in base cells.

Rules: the factor is a power of two >= 2; a level-`l` zone needs zones on level `l-1` that contain it plus
the ring (an x4 zone may span several overlapping x2 zones); on non-periodic axes a zone keeps the
nesting distance from the wall (`ceil(R/2) + 2` base cells with the ring `R = 4 * stages * radius + 2`,
11 for RK4 with the default stencil, 17 for DP45, 19 for RK4 with `hamilton 9cell4th`); SSFM is refused.
Zones of one level may overlap or touch; the first one owns a shared cell. The restriction is a block
mean for stochastic runs and fourth order otherwise. The model is described in
[refinement zones](/architecture/refinement-zones.md) and [its runtime](/architecture/refinement-zones-runtime.md).

```bash
PHOENIX --N 256 256 --L 100 100 --zone x2 cells 60 60 200 200 --zone x4 cells 90 90 170 170
PHOENIX --envelope initial_state 1 add width 5 5 pos 10 -10 --zone auto x4
PHOENIX --envelope pump 3 add width 5 5 --zone auto x4 core 1.5 margin 2 max 60
```

## Time

```bash
--time <END> [step <DT>] [at <T> step <DT>]...
```

`--time 1000` runs to t = 1000 in the system's time unit (ps for the built-ins). The end
time is approximate like an output time: the run stops at the first step at or past it, so
the last step can end up to one dt beyond (`--time 30 step 0.02` can report 30.02).
`step` sets a fixed timestep; repeating the `at <T> step <DT>` pair gives a
piecewise schedule. Without `step`, the system's `dt_default` applies — or the
generic `0.5 * dx * dy` when it declares none.

## Integrator

```
--solver <scheme> [sequential|fused|auto] [adaptive [tol <T>] [min <dt>] [max <dt>]]
         [blocksize <N>] [subgrid <C> <R>] [tile <C> <R>] [batch <N>|auto|nobatch]
         [hamilton <5cell|9cell|9cell4th>]
```

Default is `RK4 fused`; scheme names are case-insensitive (`--solver rk4`) and an unknown name lists the valid ones. Schemes: fixed-step `RK4`, `RK3`, `Heun2`, `Heun3`, `MP`,
`Ralston`, `Ralston3`, `Ralston4`, `Rule38`, `SSPRK3`, `HW`, `Newton`,
`Nystroem`, `SSFM`; embedded/adaptive `DP45`, `DP85`, `BoSha`, `CashKarp`,
`Fehlberg2`, `Fehlberg5`, `NSRK78`. `adaptive` (or any of `tol`/`min`/`max`,
which imply it) turns on error control; the values in force are printed at
start-up.

`tol` (default `1e-4`) bounds the relative RMS error of one step,
`sqrt(sum |e|^2 / sum |psi|^2)`, so `tol 1e-6` asks for a local error of one part in
a million. `min` (default `1e-4`) is the step floor. `max` defaults to the
scheme's stability bound `0.85 y_lim / omega_max` capped at 3; giving it
overrides that bound.

Unless `--time ... step` is given, the default timestep is the magic step
`0.5 dx dy` or, for a scheme that is unstable there (every embedded 5(4) pair),
`0.85 y_lim / omega_max`, with an info line saying so; a system that declares
`stability_omega` adds its nonlinear frequency to `omega_max`, at start and as the
run develops. An explicit `step` is kept and warned about when it exceeds the
scheme's stability limit. See
[integrators](/architecture/integrators.md#stability-and-the-default-timestep).

`sequential` runs one kernel per stage plus one per sum, `fused` keeps the
dependent stages local to each subgrid (the default), and `auto` lets
`--autotune` measure both; without `--autotune`, `auto` resolves to the default
fused mode. `subgrid <C> <R>` splits the grid, `tile <C> <R>`
pins the fused interior tile, `batch` folds fixed steps into one recorded plan.
`hamilton` selects the built-in Laplacian used by the generic stencil calls in a
system file.

## Output

`--process` is the umbrella for everything the run produces besides the integration.
Every clause is repeatable and has a target first:

```
--process output <WHAT> [params]     files. WHAT = initial | final | interval | matrices
                                     | [<selection>] at <t>... | <selection> | never
--process <channel> every <X> [exactly]    cadence of a processing channel
--process <channel> at <t>... [exactly]    explicit times of a processing channel
--process <channel> never                  switch the channel off
                                     channel = gui | points | cuts | stats | history | series | stability | snapshot
--output <rest>                      exact alias of --process output <rest>
```

The default selection is `mat,scalar`. The old leading-cadence form
(`--process output every 5ps all`) is a syntax error, and so is a channel keyword inside
a file-output clause (`--output gui every 5ps`): the error shows the `--process gui every 5ps` form.
Phases, selections, formats, `never` and the resulting file names are described once in
[output files](/usage/output-files.md).

`at` lists take times in `fs`, `ps` or `ns` (a bare number is ps) and shares of the run
(`50%` of `--time END`, at most 100%), mixed freely: `--process stats at 5ps 12.3ps 50%`.
Wall-clock and iteration units are errors inside a list. `--process output [<selection>] at <t>...`
writes the selected matrices once per time, as `<name>_at_<t>.*`; with no selection the
global selection applies, and `--output psi at 5ps` writes only `psi`. A dump at 0% or 100%
merges with the initial or final dump when it selects the same matrices. A time beyond
`--time` is warned about and never written.

An explicit clause on a channel replaces that channel's default (the global cadence,
or for `stability` its default list); `every` and `at` on one channel combine, and
`never` clears the channel. The global cadence (`--process output ... every <X>`,
default `0.5walltime`) stays the default of every channel except `stability`, `snapshot` and `gui`. The `gui` channel (display refresh) defaults to `every 0.033walltime` (about 30 frames per second, `OutputSchedule::gui_default`) in the GUI; a headless run downloads nothing and keeps the global cadence for it. `--process gui every <X>` overrides it.
Observables, topology and mode trackers are sampled on the `stats` channel, so their sample
times follow its cadence: with the default walltime cadence they differ from run to run and
between a GUI and a headless run; give the channel `ps` times (`--process stats every 1ps`)
for reproducible sample times.

`--process snapshot at <t>... [exactly]` (or `every <X>`) takes the in-memory GUI snapshot
at the given times, the same one the Snapshot button and the `S` key take; it never fires
unless it is given times. The snapshots appear in the Snapshots, Snapshot Compare and
Snapshot Preview windows (stored per the GUI storage mode), so `--screenshot` captures those
windows with data. Only a GUI session holds snapshots: a run without the GUI warns once and
skips the events.

Timing is approximate by default: an event fires at the first step at or past its
time (for example 50.014 ps for 50 ps, at most one dt late), the timestep is not changed
and a batch of folded steps simply ends on that step. `exactly` (after `every <X>` or after an `at` list) takes one
shorter step so the state lands on the time; to get exact times without that step, relaunch
with a dt that divides them. Exact events closer than a hundredth of dt merge into one,
with a warning. The mechanism is described in
[the session](/architecture/session-and-output.md#event-timeline).

A `--timeline` parameter event with the key `--zone` and the zone lines (`x2 cells 10 10 40 40`, one per line, `\n` in JSON) as value replaces the refinement zones of the running simulation
at that time and keeps the state ([changing zones during a run](/architecture/refinement-zones-runtime.md#changing-zones-during-a-run)); an invalid list is logged as `zone change rejected` and changes nothing, an empty value removes every zone.

`--path <dir>` (aliases `--workspace`, `--outputPath`) is the working folder for
generated data; default `data`. A relative `--cli logfile` path is resolved
against it.

## Hardware and precision

| Flag | Default | Meaning |
| --- | --- | --- |
| `--backend <cuda\|vulkan>` | first compiled-in backend | Compute backend. Only compiled-in backends are accepted; CUDA is the default in a CUDA build, Vulkan in a Vulkan-only build. |
| `--gpu <n>` | `0` | Device index for the selected backend. |
| `--precision <fp16\|fp32\|fp64>` | `fp32` | Ceiling for device element types. The host is always fp64. |
| `--threads <n>` | cores - 1 | Host OpenMP threads; also the default JIT compile-worker count. Never below 1. |
| `--list-devices [json\|text]` | `text` | Enumerate one backend's devices and exit. |
| `--capabilities-json` | — | Print backends, precisions, RNG engines and systems as JSON and exit. |

`--precision fp16` demotes every real buffer that declares fp16 and also demotes
`complex64` to `complex32`. There is no complex-fp16 type, so `psi` is
byte-identical between `--precision fp16` and `fp32`.

## Help

| Invocation | Output |
| --- | --- |
| `--help [<topic> ...]`, `-h` | The reference, optionally filtered (`--help solver`, `--help output envelope`, `--help N`). Topics: help, system, grid, time, solver, hardware, random, envelope, output, analysis, benchmark, runtime, gui, project. A topic that matches nothing prints close suggestions. |
| `--help verbose`, `--helpVerbose`, `-hv` | The same with long descriptions, examples and keyword tables. |
| `--help markdown`, `--markdown`, `-mk` | The reference as Markdown tables; with `verbose`, one section per option. |
| `--help json` | The complete machine-readable registry (details, examples, keyword rows, ranges, typed defaults, hidden options). `verbose` makes no difference. |

The text help goes to stdout without the log gutter, so it can be redirected to a file.
`--help markdown` and `--help json` cannot be combined.

## Analysis trackers

Every calculation of the GUI analysis windows has a clause, so a GUI analysis
reproduces headless. Trackers defined in the GUI are part of the run: the Runstring
window, `Save Config`, project saves and `manifest.json` emit them as the clauses
below (the Overview matrix readouts are transient previews and are left out).
Output files are listed in [output files](/usage/output-files.md#tracker-csvs).

```
--trackPoint <m> <col> <row> tagname <label> [fft] [window <n>] [comp <c>] [peak <thr>]
             [maxtracks <n>] [tol <1/ps>] [gap <n>] [win gauss|hann|blackman|flat [sigma <s>] [power <n>]]
             [autotrack on|off] [band <f_lo> <f_hi>] [spacing] [out <suffix>]
--trackCut <m> <x|y> <index> tagname <label> [sfft] [tfft] [window <n>] [comp <c>] [track] [out <suffix>]
--matrixStats <m> tagname <label> [every <n>] [out <suffix>]
--trackTopology <m> tagname <label> [...]
--trackMode <m> reference <file>|file <f>|initial|envelope <slot> tagname <label> [comp <c>] [every <n>] [out <suffix>]
--compare <A> <B> [delta diff|abs|phase|abs2] [normalize] [out <name>]
```

`win` applies the window function before the FFT (`sigma`/`power` shape the
Gaussian), `autotrack off` stops new peaks from opening tracks, `band` records the
band power, fraction and centroid per spectrum, and `spacing` writes the frequency
spacing of every track pair. `--trackMode ... reference initial` projects onto the
matrix state at the start of the run, `envelope <slot>` onto the slot evaluated on
the run grid at t = 0; the GUI's snapshot, live-state and history sources have no
CLI form.

`--compare` is a post-hoc mode like `--harness`: it reads two matrix files (any of
the three formats, same grid), writes `compare_<name>.csv` with the L2 difference,
norms, maximum deviation and overlap plus the delta matrix `compare_<name>_delta.<ext>`
into `--path`, and exits without simulating. The numbers come from the functions the
GUI Snapshot Compare window uses.

## Other clauses

| Clause | Purpose |
| --- | --- |
| `--config <file>` | Read arguments from a file; repeatable, later files win. Works inside `--runs` and `--harness` spec lines. |
| `--runs <spec> [path <dir>] [continue-on-error] [name <prefix>] [skip <n...>]` | Run one full run string per spec line, sequentially, in one process, sharing the JIT cache. |
| `--validate` | Parse the run string, run the launch checks of the GUI Validate button (Run tab) (`checkLaunch()`: grid and subgrid divisibility, end time, step, cadences, solver, backend, precision, device), print the canonical run string, warnings and errors, and exit 0, or 2 on any failure. |
| `--compare <A> <B> [delta diff\|abs\|phase\|abs2] [normalize] [out <name>]` | Compare two matrix files and exit; see [analysis trackers](#analysis-trackers). |
| `--harness <spec> [warmup <n>] [reps <n>] [path <dir>] [detail]` | Time every spec line. See [the harness](/benchmarks/harness.md). |
| `--benchmark [...]`, `--benchmark kernels` | Sample per-kernel timings inside a run, or time each kernel in isolation. |
| `--jit [...]` | JIT recompile policy, PTX cache directory, and `--jit debug kernels` dumps. |
| `-bake` | Bake every scalar except `t`/`dt`/`t_max` into the JIT kernels; a baked-parameter edit then recompiles. |
| `--seed <n>` | Seed of the noise RNG. |
| `--initRandom <amp> [<seed>\|random] [gauss\|uniform\|perlin] [corr <len>]` | Noise added to the initial state. Off unless given. The distribution defaults to `gauss` (std-dev `amp`); `uniform` draws each channel from `[-amp, +amp]`. Without an amplitude, 0.01 is used. |
| `--noise <gauss\|random\|perlin> [corr <len>] [engine <philox\|curand>]` | Noise distribution, correlation length and RNG engine (`curand` is CUDA-only). |
| `--fft [every <X[unit]>] [once]` | Apply the `& fft mask` filter at that cadence (`it` by default, `ps` or `walltime`); `once` applies it a single time. With `--zone` the mask filters the periodic base composite as usual and the change it made is added to the refined levels, so modes below the base Nyquist frequency are filtered inside the zones too; modes above it stay unfiltered there ([how](/architecture/refinement-zones-runtime.md#fft-mask-filter)). |
| `--autotune [off\|on\|force] [blocks <b> ...] [warmup <n>] [reps <n>] [path <dir>]` | Sweep block size and subgrid layout once per device and cache the winner. |
| `--cli [...]` | Verbosity, progress style, colour, cadence and log file. |
| `--filehandler [threads <n>] [lru <size>]` | Matrix read pool and history-frame cache budget. |
| `--screenshot [dir <path>] [windows <a,b,...>] [open <a,b,...>] [after <T> ps\|steps <N>\|end] [full] [hidden] [exit]` | Scripted GUI capture: one PNG per window and tab plus `screenshots.json` (and `workspace.png` with `full`). Needs the GUI, so no `-headless`; add `-start` to populate the analysis windows, otherwise only Setup is captured. `after <T> ps` / `after steps <N>` park the solver at that point, capture, then resume (or quit with `exit`); `after end` captures the stopped session. The `windows` list is comma-separated only: a name keeps its spaces (`windows Time Evolution,Setup`), is trimmed and matches case-insensitively, also in the file-name form (`Time_Evolution`). A `windows` name that matches nothing is warned about and listed as `unmatched`. `open <a,b,...>` opens windows before the capture (same naming rules as `windows`), including the on-demand ones: `Envelope Editor` (`Envelope Editor:<label>`, for example `Envelope Editor:pulse`, opens it on that target), `Mode Reference` and `Time Evolution FFT`; `Workbench:<name>` switches workbench and `Editor Type Menu` opens the first editor's type-switcher popup for the `workspace.png` capture. `hidden` hides the main window, `exit` quits afterwards (exit code 1 when nothing was written, a file failed or a name was unmatched). Unknown keywords are errors. |
| `--ui-scale <factor>` | GUI only. Scales the font and every layout size (0.5 to 3) in the main window and every popout; applies to the idle GUI and to `-start` runs. Without it the GUI uses the scale set in File > Preferences (saved in `imgui.ini` in the working directory) or Auto, which follows the display; given, it wins over both and over a loaded project's scale, and is not saved. Use it with `--screenshot` to check a layout at 1.5. |
| `--theme dark\|light` | GUI only. Colour theme of every GUI window (default `dark`). `light` swaps window, text and status colours and keeps the accent. |
| `--project import\|export\|none` | Resume from, or write, a `.phoenix` archive; `none` suppresses the end-of-run save. A project of a run with `--zone` also carries the refined levels, so a resume continues bit for bit. |
| `-headless`, `-nosfml`/`-norender`, `-start` | No window; no live graphics; skip the launcher screen. These live in the `gui` help topic. |
| `--name <prefix>` | Prefix of every output file name. |

Internal flags `--test-parse-only` (parse and validate, then exit 0), `--test-runstring-roundtrip` and `--test-backend-migration` are accepted but not listed in the help.

# Why

The grammar is keyword-first and per-clause so that a run string is readable and
re-orderable: any clause can be moved, repeated or generated by a script without
knowing the order the parser expects. Only `--system` and `--envelope` take
positional values, because their arguments are a small declarative block that
reads better inline.

Repeated scalars are last-wins rather than accumulating, which is what makes
`--config base.txt --config override.txt` and "CLI beats the config file" work
without a separate precedence rule.

# Examples

A complete scalar run:

```bash
./bin/PHOENIX --system gpscalar gamma_c 0.15 \
  --envelope initial_state 0.1 add width 70 70 type gauss \
  --envelope pump 100 add width 4.5 4.5 type gauss+ring \
  --N 400 400 --L 40 40 --boundary zero --time 1000 \
  --process output mat,scalar every 5ps --path output
```

Adaptive integration with an explicit backend and a moving pump:

```bash
./bin/PHOENIX --system gpscalar --backend vulkan --precision fp64 \
  --envelope pump 50 add width 8 8 move linear 0.5 0 \
  --solver DP45 fused adaptive tol 1e-6 min 1e-4 max 0.5 \
  --N 512 512 --L 40 40 --boundary absorber 0.25 periodic \
  --time 200 step 0.01 --process output mat every 2ps --path out
```

Inspecting the parameter set of another system without running:

```bash
./bin/PHOENIX --system nlse2d --help
```
