### Prebuilt Binaries
We provide prebuilt binaries with every release on the [releases page](https://github.com/Schumacher-Group-UPB/PHOENIX/releases).

#### Release bundles

Each release provides one self-contained archive per platform and backend
combination. Extract an archive into a single folder — it contains the
executable and the Slang compiler PHOENIX uses to JIT-compile its kernels at
runtime.

PHOENIX ships as a single runtime-configurable executable: precision
(`--precision fp16|fp32|fp64`), compute backend (`--backend cuda|vulkan`), GPU
index (`--gpu <n>`) and the GUI (`-headless` / `-nosfml`) are all chosen per run,
not at build time. There is no separate fp32/fp64 or GUI/non-GUI binary and no
CPU backend.

| Archive (`PHOENIX_GUI_<os>_<backends>.{zip,tar.gz}`) | Requires |
|---|---|
| `..._cuda_vulkan` | NVIDIA driver + CUDA toolkit 12.x; falls back to Vulkan when CUDA is absent |
| `..._cuda` | NVIDIA driver + CUDA toolkit 12.x |
| `..._vulkan` | any Vulkan-capable driver (no CUDA needed) |

Additional prerequisites:
* Windows: the Microsoft Visual C++ runtime (as with any MSVC-built program).
* CUDA is located through `PHOENIX_CUDA` (defaults to `%CUDA_PATH%` on Windows)
  or `PATH`.
* The bundled `slangc` is found next to the executable; override the location
  with `PHOENIX_SLANGC`.

`REQUIREMENTS.md` inside each bundle repeats this. The rest of this document
describes the source/Python workflow.

#### Prerequisites
* For NVIDIA GPUs: a working NVIDIA GPU driver and NVIDIA CUDA
* Python:
  * For Windows:
    1. Install Python (https://www.python.org/downloads/windows/) 
      * Important: enable "add python.exe to PATH" and "use admin priviledges when installing py.exe"
  * For MacOS:
    1. install Homebrew ([guide](https://brew.sh/))
    2. install gcc: run in terminal `brew install gcc`
    2. install python: run in terminal `brew install python`
  * For Linux:
    * Python is most likely already installed from your distribution

####  

* Windows:
  1. To download and unpack the latest PHOENIX release run the following commands in a terminal:
    * `curl https://github.com/Schumacher-Group-UPB/PHOENIX/archive/refs/tags/latest.zip -o PHOENIX-latest.zip`
    * `tar -xf PHOENIX-latest.zip`
    * `cd PHOENIX-latest`
    * `pip install .`
  2. Start Jupyter Notebook server
    * open terminal and run `jupyter-notebook.exe`
    * a web browser window should open. If this is not the case, manually copy the url shown in the terminal into a web browser and navigate to `PHOENIX-latest/examples`
    * in the subdirectories, e.g., `example_1` you can find jupyter notebooks to try out PHOENIX
* MacOS: 
  1. To download and unpack the latest PHOENIX release run the following commands in a terminal:
    * `curl https://github.com/Schumacher-Group-UPB/PHOENIX/archive/refs/tags/latest.zip -o PHOENIX-latest.zip -L`
    * `unzip PHOENIX-latest.zip`
    * `cd PHOENIX-latest`
    * `python3 -m venv venv`
    * `source venv/bin/activate`
    * `pip install .`
  2. Start Jupyter Notebook server
    * `source venv/bin/activate`
    * `jupyter notebook`
    * a web browser window should open. If this is not the case, manually copy the url shown in the terminal into a web browser and navigate to `PHOENIX-latest/examples`
    * in the subdirectories, e.g., `example_1` you can find jupyter notebooks to try out PHOENIX

* Linux:
  1. install libfftw3, cmake and libsfml with the mechanism of your Linux distribution
  2. To download and unpack the latest PHOENIX release run the following commands in a terminal:
    * `curl https://github.com/Schumacher-Group-UPB/PHOENIX/archive/refs/tags/latest.zip -o PHOENIX-latest.zip -L`
    * `unzip PHOENIX-latest.zip`
    * `cd PHOENIX-latest`
    * `python3 -m venv venv`
    * `source venv/bin/activate`
    * `pip install .`
  3. Build Phoenix (a prebuilt binary for the many different Linux distributions is hard to do). One executable serves every precision/backend/GUI combination; those are picked at runtime:
    * Headless GPU build (CUDA backend): `cmake -B build_gpu -S . -DBUILD_ARCH=gpu -DSFML=OFF -DARCH=all && cmake --build build_gpu -j8 --config Release`
    * With the SFML GUI (needs the SFML dependencies): `cmake -B build_gui -S . -DBUILD_ARCH=gpu -DSFML=ON -DARCH=all && cmake --build build_gui -j8 --config Release`
    * Without an NVIDIA toolkit, add `-DPHOENIX_BACKEND_CUDA=OFF -DPHOENIX_BACKEND_VULKAN=ON` to build the Vulkan backend.
    * Then choose `--precision fp16|fp32|fp64`, `--backend cuda|vulkan` and `--gpu <n>` per run (or pass the same flags through `pyphoenix.run([...])`).
  4. Start Jupyter Notebook server
    * `source venv/bin/activate`
    * `jupyter notebook`
    * a web browser window should open. If this is not the case, manually copy the url shown in the terminal into a web browser and navigate to `PHOENIX-latest/examples`
    * in the subdirectories, e.g., `example_1` you can find jupyter notebooks to try out PHOENIX

### Running PHOENIX from the command line

`PHOENIX --help` lists the general syntax; `PHOENIX --helpVerbose` (`-hv`) adds the long
descriptions, examples and defaults for every keyword. The notes below cover the behaviour
that is easiest to get wrong.

#### Grid and boundaries

`--N <Nx> <Ny>` is the number of grid **points** per axis, not the number of cells. The points
span `-L/2 .. +L/2` inclusively, so `dx = L/(N-1)` (and `dy = L_y/(Ny-1)`); the envelope
`local` coordinate likewise uses `-1 + 2*i/(N-1)`. Consequence: the spacing of a `400`-point,
`40 um` axis is `0.10025 um`, not `0.1 um`.

`--boundary <spec> [<spec>]` selects the boundary of the x axis and, optionally, the y axis.
A spec is `zero`, `periodic`, or `absorber <c>`. Give one spec to apply it to both axes, or
two specs (x then y):

```bash
--boundary periodic                          # periodic on both axes
--boundary periodic zero                     # periodic x, reflecting y
--boundary absorber 0.25 zero                # lossy x wall, reflecting y
--boundary absorber 0.25 absorber 1.0        # lossy x, Dirichlet-mirror y
```

`zero` (the default) is a true reflecting Dirichlet wall implemented with fixed zero ghost
cells. On the sequential single-subgrid path it is norm-conserving: the historical halo update
lost about 14 % of the norm per wall hit, and that is fixed. In fused mode and in
multi-subgrid layouts the halo is still exchanged progressively, so a zero wall can absorb a
small amount there. The wall sits one halo ring outside the nominal domain, so the effective
cavity is `L + 2*halo*dx`; zero-boundary mode energies therefore differ slightly from a naive
`L`-box estimate. `absorber <c>` (`0 <= c <= 1`) is a partially absorbing impedance (Robin) wall. Its ghost
cell is `(1 - c)` times the boundary-adjacent interior value, held fixed for the step:
`c = 0` is a Neumann mirror and `c = 1` a Dirichlet mirror (both lossless), and intermediate
values are lossy with the strongest one-cell absorption around `c = 0.25`. It removes a few
per mille per wall crossing and is not a volumetric sponge layer. An absorber axis is
never batched, and any non-periodic axis disables plan batching because the halo has to be
refreshed every step.

#### Output: what, where, how often

Every clause is WHAT-first:

```bash
--output <WHAT> <params...>
```

`WHAT` is a phase (`initial`, `final`, `interval`, `matrices`), a measurement channel
(`gui`, `points`, `cuts`, `stats`, `history`, `series`), a selection list (`psi,fft`,
`all`, `mat`, `scalar`), or the off switch `never`. `params` are `every <X[unit]> [exactly]`,
`type <npy|ash|txt>`, `precision <int>`, and for `matrices` also `zone <sx> <ex> <sy> <ey>`,
`downsample <nx> [ny]`, `time <t>`, `end <t>`, `batch <name>`.

```bash
--output initial psi type txt precision 4     # dump at t = 0
--output final psi,fft type npy                # dump at the end
--output interval every 5ps all                # periodic full-matrix series
--output matrices every 10ps zone 0 100 0 100 downsample 2 4 \
         time 5ps end 90ps batch scan_1 psi    # history frames
--output all every 1ps exactly                 # global cadence + all matrices
--output gui every 5ps points every 1ps        # per-channel cadence
--output type npy                              # global format
--output precision 6                           # global text precision
```

An explicit key list **replaces** the default `mat scalar`, so `--output final psi` writes only
`psi` and `--output mat` drops `scalar.txt`. `mat` is the set of matrices flagged `& output`
and includes the synthesized FFT child (`psi_fft`, ...); `all` selects every active grid
matrix; `scalar`/`max` select no matrix (they are the scalar series). A clause whose list
starts with `not` subtracts from the inherited/default selection instead of replacing it:
`--output not fft*` is "the default minus the FFT buffers", and `--output final not pump`
is the final dump minus `pump`.

`initial`/`final` use the default selection `mat scalar`. `interval` writes a full-matrix
movie into `matrices/<batch>/series/`; without `every` it uses `t_max/50 ps` with
`exactly` (not the 0.5 s wall clock). `matrices` writes history frames into
`matrices/<batch>/`: `zone` is end-exclusive, `downsample nx ny` subsamples x and y
independently, `time`/`end` gate the window, and `batch <name>` names the folder.
`--historyMatrix` is a deprecated alias.

A cadence on a bare selection (`--output psi,fft every 5ps`) sets the **global measurement
cadence** and the initial/final selection; it does **not** write a matrix movie. Use
`--output interval every 5ps psi,fft` for that. `--output every 5ps ...` is now a syntax
error: write `--output <WHAT> every 5ps`. A `type`/`precision` after a WHAT overrides the
global setting for that output only, e.g. `--output final psi,fft type npy precision 10`.

**Turning output off.** `never` switches off whatever it follows, and it must be the last
token of its clause:

```bash
--output never              # write NO files at all (no matrices, scalar series, times.txt or
                            # manifest.json; analysis trackers are not sampled). It cannot be
                            # undone by a later clause, so give it alone. --benchmark and
                            # --jit debug reports are separate flags and are unaffected.
--output mat never          # matrix files off, scalar series kept   (== --output scalar)
--output scalar never       # scalar series off, matrix files kept   (== --output mat)
--output initial never      # no t=0 dump
--output final never        # no end-of-run dump
--output matrices never     # no history frames
--output interval never     # no matrix movie
--output stats never        # stats channel off, which also silences scalar.txt
--output <channel> never    # gui | points | cuts | stats | history | series
```

`not <pat>` is the other word: it excludes one matrix from a selection, while `never`
switches a whole output off. `--output initial psi never` is refused with a hint: write
`--output initial never` or `--output initial all not psi`.

History frames are named `<key>_<t>.<ext>` and are grouped per solver invocation in
`matrices/<batch>/`: the next free `batch_000`, `batch_001`, ... or the name given by
`batch <name>`. Frames are never deleted automatically - use a fresh `--path`, a different
batch name, or pyphoenix's `clean=True`.

FFT matrices written to disk are **shifted**: DC is at the centre of the array, matching the
FFT-space header and every display. The in-memory FFT buffer stays in native order.

`--fft [every <X>] [once]` schedules the mask filter; a bare `--fft` applies it every
iteration. The mask is a **rate**, not a one-off: it is multiplied into the spectrum once per
due step, so after N applications the surviving amplitude is `mask^N`. Add `once` to apply it
a single time and then disable the schedule. The FFT child matrix is only written while the
transform is scheduled.

#### Adaptive stepping and run configuration

* `--solver <scheme> adaptive tol <t> min <dt> max <dt>` sets the adaptive-scheme tolerance and
  timestep range. The defaults are `1e-4`, `1e-4 ps` and `3 ps`; the value actually in force is
  printed at startup (`Adaptive timestep enabled (tolerance ...)`). Giving any of these keywords
  implies `adaptive`.
* The old standalone `--tol` and `--rkvdt` flags were removed; their GUI fields still edit the
  same values and serialize them into the grouped `--solver` line.
* `--time ... at <T> step <DT>` is the deterministic timestep schedule; repeat the pair:
  `--time 100ps at 5ps step 0.005ps at 12ps step 0.02ps`. The old `--dt-adaptive` spelling
  is a deprecated alias. Use `--solver <scheme> adaptive tol <t>` for error control.
* A bare `--imagTime` (no number) warns and is ignored: it does not consume the following
  flag. The value is both the target norm and the switch.
* `--autotune blocks <b> <b> ...` takes a run of candidate block sizes and stops at the next
  keyword, so `--autotune blocks 128 256 warmup 5 reps 20` does not read `warmup`/`reps` as
  block sizes.
* `--config <file>` loads arguments from a file, may be repeated, and works inside `--runs`
  and `--harness` spec lines. Spec lines are quote-aware: an argument may contain spaces,
  `#`, quotes and backslashes (a Windows path reads back unchanged).

#### Precision

`--precision fp16` demotes every real buffer that declares fp16 and also demotes
`complex64 -> complex32`. There is no complex-fp16 element type, so complex fields bottom out
at complex32: `psi` is byte-identical between `--precision fp16` and `--precision fp32`. Real
fp16 buffers do shrink.

#### Console, JIT and benchmarks

* `--cli progress json|plain every <s>` interprets `every` as **wall-clock seconds** and always
  emits a final 100 % record.
* `--cli logfile <path>` resolves a relative path against the workspace (`--path`), not the
  process working directory.
* `--cli mute` suppresses the banner and the device report but keeps errors and the final
  result.
* `--jit debug asm` on a warm cache writes only the `.slang` source and `index.txt` per kernel
  plus a one-time warning; the `.cu`/`.ptx`/`.sass` dumps require an actual compile. Add
  `--jit alwaysrecompile`, `--jit nocache`, or a fresh `--jit cache <dir>` to force them.
* `--harness` writes `benchmark_harness_v2.csv`, which adds `spec_index` and `config` to the
  old columns. The harness table prints `n/a` in its kernel column when the instrumented pass
  recorded no kernels (the CSV leaves `kernel_us_iter` empty for that row).
* The live `--benchmark` observer costs about **+128 % on CUDA** (versus ~+12 % on Vulkan).
  Use `--benchmark kernels` for per-kernel numbers; it carries no observer overhead and
  accepts `--time 0` (capture one step, do not simulate).
* Benchmark CSV column `pct_of_peak` is now `pct_of_measured_peak`, and the table header
  `%peak` is now `%measured_peak`: the denominator is the measured copy probe (or an explicit
  `--benchmark peak` override), never the datasheet. The start-up banner prints the
  **datasheet** bandwidth, the report prints the **measured copy** bandwidth, and both are
  labelled.

#### Devices, capabilities and timelines

* `--list-devices [json|text]` enumerates the devices of **one** backend (selected with
  `--backend`) and exits. `--list-devices json` replaces the old `--list-devices --json`;
  a bare `--json` no longer exists. Use `--capabilities-json` for the list of backends,
  precisions, RNG engines and systems.
* `--timeline <file> [offset <ps>]` replays a recorded parameter-change timeline. The
  offset is **added** to every event time (`event + offset`); negative offsets fire earlier.
  The old `--timeline-offset` spelling is a deprecated alias.
* The old `--trackEnergy` flag is gone from the CLI and its help. System time series
  (including energy) are declared under `-- Observables --` in the system document; there is
  no generic CLI energy tracker.

### Running and reading results from Python (`pyphoenix`)

`pyphoenix` is a thin launcher: pass the same argument list you would type in a terminal.

```python
import pyphoenix as px

binary = px.find_binary(directory="D:/PHOENIX/bin")
run = px.run([
    "-headless", "--precision", "fp64",
    "--system", "gpscalar", "gamma_c", 0.15,
    "--N", 256, 256, "--L", 20, 20,
    "--time", 500, "step", 0.01,
    "--output", "psi,scalar", "every", "5ps",
], binary=binary, path="results")
```

The wrapper appends `--output type npy`, so every matrix is a plain NumPy file.
`path="results"` injects `--path`; without it the solver's own default applies.

Reading is a separate step, so it also works after a kernel restart:

```python
runs = px.results("results")              # scan the run directory, no re-run
result = runs.latest()
psi    = result.load("psi")               # (N_r, N_c) complex array
scalar = result.load_table("scalar.txt")  # {column_name: ndarray}
stats  = result.load_analysis("psi_norm_stats.csv")
frames = result.history()                 # frames from matrices/<batch>/ (--output matrices)
```

`result.args` is what you typed; `result.config` is the **effective** configuration (the argv
plus PHOENIX's canonical runstring, which fills in the resolved system defaults and geometry).
`result.summary()` prints the typed argv under an `args` footer, and `history_batches()` lists
the per-invocation folders (`batch_000`, `batch_001`, ...) so `history(..., batch="001")` can
read one invocation. pyphoenix always forces `--output type npy`; the legacy format option cannot be
overridden through the wrapper.

Batches use PHOENIX's own `--runs` mode, one process for all configurations:

```python
batch = px.run_batch([args_a, args_b, args_c], root="runs", name="scan",
                     skip_existing=True)
for result in px.results(batch.root):
    psi = result.load("psi")
```

`px.results(path)` can be filtered by position (`runs.get(3)`), name/regex
(`runs.get(r"scan_0\d+")`), configuration (`runs.get(["g_c", "1.0"])`,
`runs.get(g_c=1.0, precision="fp32")`) or predicate, and `runs.summary()` prints
the matching runs.

Generated input matrices are written with `px.save_matrix(array, "potential.npy")`.
`px.load_matrix(path)` reads `.npy`, `.ash`, and legacy `.txt` files.

> Output names are the declared matrix names: `gpscalar` writes `psi` / `n`; `gptetm` writes
> `psi_plus` / `psi_minus` / `n_plus` / `n_minus`.  The solver's FFT child slots are
> `psi_fft` (gpscalar) and `psi_plus_fft` / `psi_minus_fft` (gptetm).
