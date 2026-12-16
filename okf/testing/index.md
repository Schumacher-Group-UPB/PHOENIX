# Testing

The verification executables are plain programs, not a CTest suite: each one runs
its checks, prints the failing ones, and returns a non-zero exit code if any check
failed. Nothing is registered with `enable_testing()`, so they are run directly.

## Building them

```bash
cmake -B build -S . -DBUILD_ARCH=gpu -DSFML=OFF -DENABLE_TESTS=ON -DARCH=none
cmake --build build -j8 --config Release
```

`-DARCH=none` is enough for every host-only test; the CUDA-specific targets
(`PHOENIX_dsl_prelude_test`, `PHOENIX_dsl_nvrtc_spike`) compile device code and
need `-DPHOENIX_BACKEND_CUDA=ON`, the Vulkan targets need
`-DPHOENIX_BACKEND_VULKAN=ON`. `PHOENIX_dsl_parser_test` runs its device groups
on each backend the build enables. Binaries land in `bin/<group>/` under
`RUNTIME_DIR`.

## What each covers

### `bin/analysis/` — the analysis engine

| Executable | Covers |
| --- | --- |
| `PHOENIX_analysis_test` | The point spectrum and peak tracker the GUI mirrors: the tone peak and its track, settings pushed through `setPointSpectral()` (a GUI-enabled point equals a CLI point), manual track add and remove, `summarizeTrack()` / `growthFit()` / `trackSpacing()`, the header of every `PointFile` and the byte equality of a GUI-style and a CLI export, the snapshot matrix round trip with its geometry header, and `buildDeltaField( ..., normalize )`. |

### `bin/system/` — the system document and its registries

| Executable | Covers |
| --- | --- |
| `PHOENIX_system_parser_test` | The system-file grammar end to end: minimal and full fixtures, accessor scanning, guard and formula ASTs, and a battery of malformed documents whose collected diagnostics are asserted. |
| `PHOENIX_system_registry_test` | The `ParameterRegistry` synthesized from a parsed document: names, types, units, ranges, defaults, and derived-formula evaluation. |
| `PHOENIX_matrix_registry_test` | Declared matrix slots: allocation gating, state-component ordering and declarative output selection. |
| `PHOENIX_matrix_init_test` | The layered init chain (`envelope`, `file`, `copy`, `random`, `empty`), deterministic random init, and file loading with grid interpolation for npy/ash/txt. |
| `PHOENIX_matrix_io_test` | The shared matrix I/O hub: txt/npy/ash round-trips for real and complex data, binary-mode file integrity, header probing, and rejection of the retired MATLAB container; the zone patch serialisers (`misc/patch_io.hpp`: CRC-32, NPZ layout, text headers). |
| `PHOENIX_units_test` | The SI unit grammar and scaling, and the `-- Units --` section. |
| `PHOENIX_boundary_test` | The boundary value types (header only): the `--boundary` spelling of every kind and its round-trip text, which axes the SSFM can realise, the fused wall-rule numbering (`fusedWallRule()`), the extended grid sizes, and that a sine / cosine mode of a wall box is exactly one FFT bin of the odd / even extension, i.e. the wave numbers the linear step uses. The parser and the `toRunstring()` round-trip of `dirichlet` / `neumann` are exercised with `--test-runstring-roundtrip`. |
| `PHOENIX_solver_throttle_test` | `SolverThreadState::throttle()` (header only): an uncapped call returns at once, a `max_sim_ps_per_second` cap paces the iterations on simulated time, a stop or pause request cuts the wait short, and a late iteration restarts the schedule instead of bursting. |
| `PHOENIX_guard_eval_test` | The guard evaluator: parameter comparisons, envelope emptiness, matrix presence, `and`/`or`/`not`, guard-to-guard references, and the built-in systems' own guards. |
| `PHOENIX_envelope_registry_test` | One slot per `& envelope` matrix, own-matrix targets, the synthesized amplitude set, and the parse error for `& envelope` on a state. |
| `PHOENIX_envelope_roundtrip_test` | The single envelope text path: every shape, modifier, behaviour, charge, momentum, `ads`, `move` kind (including `custom` and `custom load`), `compute`, `time` kind and `load` term survives write, parse, write; shared `a+b` clauses merge and split; `expr` formula terms (quoting, rejected shape keywords, unknown variable, the analytic gaussian equal to the built-in gauss on `dx = L/(N-1)`, host-only classification); workspace presets (save, list, load, overwrite, delete, bad names and bad files as messages). |
| `PHOENIX_envelope_move_test` | The envelope `move` and `compute` grammar, the `auto` resolution rule, the host-side movement math, the separable/temporal classification of operator chains with their compute modes, and that a separable chain's `S(x) * T(t)` equals the per-term evaluation. |
| `PHOENIX_filehandler_test` | The asynchronous matrix writer and its failure reporting — in particular that a failed write can never leave a 0-byte file with a zero exit code. |
| `PHOENIX_cli_help_test` | The command-line help: unknown-flag rejection, every registry example and the QUICK START parsed by the built executable (`--test-parse-only`), Markdown field counts, JSON keys, no-match output. |
| `PHOENIX_screenshot_directive_test` | The `--screenshot` clause grammar: defaults, `after` forms, `windows` lists, block termination and malformed keywords. |
| `PHOENIX_phoenix_project_test` | The `.phoenix` project container: save/load round-trips for every profile and matrix container, the manifest checklist, the embedded system text and its hash, the refinement-zone level cores and zone list of projects and snapshots (patch NPZ reader), and schema rejection. |
| `PHOENIX_timeline_recorder_test` | GUI timeline gesture coalescing (one event per slider drag) and the replay cursor. |
| `PHOENIX_property_spec_test` | The Properties window spec (`include/gui/core/property_spec.hpp`) against the parameter registry of gpscalar, gptetm and nlse2d: every GUI-editable key is in exactly one row or in the hidden list, every key the spec names exists, the system-parameter groups. |
| `PHOENIX_ui_scale_test` | Host-only: the UI scale rules (`include/gui/core/ui_scale.hpp`): the Auto pick (DPI, `GDK_SCALE`, `QT_SCALE_FACTOR`, desktop height), the startup precedence (explicit `--ui-scale`, persisted, Auto), the project request, the persisted `auto` / factor text and its text parse out of `imgui.ini`. `tests/gui/ui_scale_test.cpp`. |
| `PHOENIX_bar_fit_test` | Host-only: the layout choice of the editor header and the top bar at narrow widths (`include/gui/core/bar_fit.hpp`): the order in which parts shrink, and that the chosen layout fits whenever the narrowest one does. `tests/gui/bar_fit_test.cpp`. |

### `bin/dsl/` — the kernel DSL and its toolchain

| Executable | Covers |
| --- | --- |
| `PHOENIX_sources_staging_test` | Host-only: a pump defined through the Sources tab's component model (`buildEnvelopeFromPanel()`) staged into the slot envelopes is written by `EnvelopeText::clauses()` (one clause per slot, one joint clause when TE/TM are linked); formula components round-trip through `populatePanelFromEnvelope()`; `EnvelopeExpression::compile` accepts x, y, r and rejects unknown variables. `tests/gui/sources_staging_test.cpp`. |
| `PHOENIX_fused_wall_test` | Runs the built executable (GPU; `PHOENIX_TEST_BACKEND`, default `cuda`) for one fp64 RK4 step of gpscalar on 14 configurations (zero, `zero periodic`, `periodic zero`, absorber, `dirichlet`, `zero neumann`, `neumann periodic`, `periodic`; one and 2x2 subgrids; 5cell, 9cell, 9cell4th; tiles), fused and sequential, and requires each within 1e-12 of an independent RK4 that applies the boundary ghosts to every stage (edge cells included) and the two bit-identical. Skipped with a notice without executable or device. |
| `PHOENIX_dsl_parser_test` | The DSL parser and skeleton round-trip: metadata, precision resolution and demotion floors, substitution safety, bake-literal validation (including `kernelWideLiteral()`, which must give an integer-valued double a decimal point before the `lf` suffix), binding indices, emitted-source structure, the `Arguments` parameter model, plus device round-trips on **every backend present** (see below). Sources under `tests/dsl/parser/`: `parser_test_main.cpp` (driver and shared check counter), `parser_unit_tests.cpp` (host-only), `parser_roundtrip_tests.cpp`, `parser_halo_tests.cpp` (the halo copy, the `halo_sync` wall rules against a host evaluation and closed-form ghost values, and `spectral_extend` against the odd / even symmetry), `parser_fused_tests.cpp`, `parser_prelude_tests.cpp` and `parser_envelope_tests.cpp` (device; the latter builds the spec of separable and temporal operator chains through the production `System::envelopeComputeSpec`, runs the generated `phx_env_<slot>` helper at several times and compares every cell with `Envelope::calculate()`: within 1e-12 of the largest value at fp64, 2e-6 at fp32), over `test_device.hpp` / `test_device.cpp`. |
| `PHOENIX_dsl_prelude_test` | The complex prelude compiled to CUDA and compared with `thrust::complex`, with a launch-timing table (reports agreement, gates nothing); also builds the SPIR-V check target `PHOENIX_dsl_spirv_check`. CUDA only, because thrust has no Vulkan counterpart; the gated device checks of the prelude run on both backends inside `PHOENIX_dsl_parser_test`. |
| `PHOENIX_dsl_nvrtc_spike` | The original NVRTC spike: baked and unbaked scalar variants on several grid sizes, compared against an ahead-of-time reference body. CUDA only. |
| `PHOENIX_envelope_emitter_test` | The envelope emitter: the generated helper, the body rewrite, the input/scalar surgery, that an empty slot list leaves the emitted source untouched, a temporal chain's per-term temporal factors, modifiers and combine operators, the fp64 `lf` literal form (fp32 text unchanged), and the stage-time rewrite of `t` to `(t + w * dt)` under `EmitConfig::stage_time`. |

### `bin/solver/` — the integration and data paths

| Executable | Covers |
| --- | --- |
| `PHOENIX_integrator_plan_test` | The generated `StepPlan` for each representative scheme against the expected stage sequence. This is the structural correctness gate for the integrator refactor. |
| `PHOENIX_tableau_test` | Every registered Runge-Kutta tableau: structural invariants, classical order conditions up to order 4 for `b` and `b_hat`, the computed imaginary-axis stability limit against independently derived values, and that `validate()` rejects corrupted tableaus. |
| `PHOENIX_gather_batch_test` | The batched sample-gather planner: back-to-back regions with byte offsets, and that one invalid request drops the whole batch. |
| `PHOENIX_host_mirror_sync_test` | The generation-based host-mirror cache: a mirror synced at generation G serves any number of reads with exactly one device-to-host copy, and a device read does not re-upload a current mirror. |

### `bin/vulkan/` — the Vulkan backend

| Executable | Covers |
| --- | --- |
| `PHOENIX_vulkan_test` | The capability probe without a Vulkan SDK, bringing up a headless compute device, and a buffer round-trip with a real device address. |
| `PHOENIX_vulkan_fft_test` | `FFTVulkan` (VkFFT) element-wise against the host FFTW reference — the convention, not just a round-trip — for 1-D and a non-square 2-D shape, fp32 and (where supported) fp64, in-place and out-of-place, and the plan cache. |
| `PHOENIX_vulkan_kernel_test` | A DSL kernel actually executing on Vulkan: emit, `slangc -target spirv`, shader module and descriptor layout from reflection, dispatch, read-back against the host computation, plus the portable fp64 `sin`, `cos`, `tan`, `exp`, `log`, `cosh`, `pow` and `atan2` (all quadrants, `sin` up to 1e5) against the host libm to a few 1e-16. |

The Vulkan tests exit with code **2** when the machine has no Vulkan device —
"nothing to test", which is not a failure of the code. `PHOENIX_dsl_parser_test`
instead skips the Vulkan (or CUDA) device groups with a note and still exits 0 on
the strength of the host checks and the other backend.

### Device groups of `PHOENIX_dsl_parser_test` on both backends

`TestDevice` (`tests/dsl/parser/test_device.hpp`, implemented in `test_device.cpp`)
is the backend seam: it compiles an emitted kernel (CUDA: slangc to CUDA C++ and
NVRTC; Vulkan: slangc to SPIR-V and a compute pipeline), allocates `PHOENIX::Buffer`s
(`cudaMalloc` or `BufferVulkan`, bound by device address) and launches. Every group
below is written once against it and runs on each backend the build has and the
machine offers; a failure is reported as `FAIL [cuda]` or `FAIL [vulkan]`. Run
`PHOENIX_dsl_parser_test vulkan` (or `cuda`) to restrict the device groups to one
backend; a full run takes ten minutes or more per backend, mostly slangc.

| Group | Checked against |
| --- | --- |
| gp_scalar at every stage halo, runtime and baked parameters | the formula evaluated on the host in double; cells outside the written region must keep their poison |
| summation: RK4 fp32 / fp64 / complex-dt / error mode, vectorized, stage selection by leading zeros | host sum |
| `int64` and `float16` scalar arguments; `DeviceArguments` driving a kernel, including a live parameter update | host values |
| strided interior reduce, fused statistics, extrema and abs reductions | host reduction |
| halo to-subgrid, sync (periodic and not) and to-full | host reference, bit-exact |
| all built-in stencils (fp64) at every stage | analytic derivative of a polynomial |
| prelude complex ops (19 ops, fp32 and fp64, including `exp`, `sqrt`, `arg`), `ssfm_kx` / `ssfm_ky`, Philox `rng_uniform` / `rng_gaussian`, Gaussian-kernel weight and gain | `std::complex` / the formulas / the host Philox core in `include/kernel/philox.hpp` |
| emit and compile of every utility kernel, document kernel and fused-RK kernel | compiles; on CUDA each utility kernel is additionally taken to SPIR-V, on Vulkan the pipeline is built |

Three groups compare against hand-written CUDA and stay CUDA only
(`roundTripGpScalar` against the spike reference, `roundTripGpScalarCh` and
`roundTripSummationAot` against AOT-exact kernels); the Vulkan equivalents of the
same kernels are the host-referenced groups above.

### `bin/print/` — terminal rendering

| Executable | Covers |
| --- | --- |
| `PHOENIX_print_test` | The pure parts of `PHOENIX::print`: `format()` and `renderStatus()` — bordered status-block layout, the runtime colour switch, symbol sets and the width rule. Needs no TTY. |

## Running them

```bash
./bin/system/PHOENIX_system_parser_test
./bin/solver/PHOENIX_integrator_plan_test
./bin/solver/PHOENIX_tableau_test
./bin/vulkan/PHOENIX_vulkan_test
```

```powershell
.\bin\system\PHOENIX_matrix_io_test.exe
```

Exit code 0 means every check passed; the failing check is named on stdout. A
sweep of the host-only set, stopping at the first failure:

```bash
for t in bin/system/PHOENIX_*_test bin/solver/PHOENIX_*_test bin/print/PHOENIX_*_test; do
  "$t" || { echo "FAILED: $t"; break; }
done
```

`PHOENIX_zone_test` (`testMoveZone()`) pins the move-with-children rule, its rejections and the kept / new split of the core cells; `PHOENIX_zone_runtime_test` (`testZoneChange()`) drives zone changes through `--timeline` events
(same list bit-identical, move and back, parent with child, rejected move, a tracked drifting packet, removal against a zone-free restart, fused / sequential / batched equality with moves).
`PHOENIX_zone_runtime_test` (`testResume()`) resumes a zoned run from its `.phoenix` project: 40 steps equal 20 steps, export, 20 resumed steps byte for byte (base, level atlas with rings, patch file), a resume under other zones is refused, a project without level cores falls back to interpolated levels with a warning; `PHOENIX_phoenix_project_test` (`testPatches()`) pins the patch NPZ reader and the level cores and zone list of projects and project snapshots.

## Refinement-zone gates (Python)

The refinement-zone feature is verified against a NumPy reference and by cross-checking
execution paths. The scripts in `tests/zones/` run the built `bin/PHOENIX_GUI.exe` headless
(`--exe` overrides it; scratch output goes to a temp directory, `--work` overrides it) and
exit non-zero on failure unless noted. `multilevel.py` is the reference (`Hierarchy`: atlas
packing, transfer tables, the nested superstep) and `coupling.py` the prolongation and restriction operators
used by the reference and the accuracy gates; the C++ port is `PatchHierarchy`
([zone model](/architecture/refinement-zones.md)). Needs `numpy`; `plot_vortex.py` also `matplotlib`.

| Script | Checks | Expected |
| --- | --- | --- |
| `export_tables.py [dir]` | Writes the transfer tables of seven zone configurations to `tests/system/zone_fixtures/` for `PHOENIX_zone_test`. | Rewrites the fixtures byte for byte (`git diff` empty) unless `multilevel.py` changed. |
| `export_runtime_fixture.py` | Runs a tiny nlse2d zone case and writes the initial state and NumPy results to `tests/solver/zone_runtime_fixtures/` for `PHOENIX_zone_runtime_test`. | Fixtures unchanged. |
| `gate_a.py [--backend] [--mode] [--case]` | nlse2d, fp64, RK4: base composite and every core of four zone cases (single x2, x2/x4/x8 stack, overlapping x2 with an x4 across both, periodic wrap) against the reference. | `worst relative error` about 1e-14; exit 0 below 1e-10. |
| `gate_b.py` | The same cases, fp32 and fp64: fused equals sequential bit for bit on each backend; CUDA against Vulkan. | `BIT-IDENTICAL` for fused vs sequential; CUDA vs Vulkan differs by about 1e-16 (fp64). |
| `gate_d.py [--levels 1 2]` | Vortex with nested zones against a uniform run at the finest resolution (nlse2d, envelope-initialised levels). | Zone errors (base composite, level cores) one to two orders below the no-zone base error; printed, no exit code. |
| `gate_f.py [--backends] [--precisions]` | gpscalar with reservoir, pump, potential and pulse envelopes on `auto x2`/`x4`: fused vs sequential, CUDA vs Vulkan, zone error below half the no-zone error. | `GATE F PASSED`. CUDA fused vs sequential may print `DIFFER` at about 1e-15 (fp64); that is accepted. |
| `gate_p4.py --work dir [--systems] [--schemes] [--backends] [--part]` | 4 systems (gpscalar, nlse2d, gptetm, a six-component test system) x 20 fixed-step schemes x fused/sequential x CUDA/Vulkan, the x2/x4/x8 stack, the hamilton stencils and geometry (overlapping and separated zones). | `GATE P4: <n> configurations, 0 with problems`. The full matrix is large (over a thousand runs); select with `--systems nlse2d --schemes rk4 --part schemes`. |
| `gate_fft.py --work dir [--backends] [--part]` | The FFT mask filter with zones (`--fft`, `& fft mask`; gpscalar with the mask on `psi`, fp64): an all-ones mask equals the run without `--fft` to round-off (x2 and stack, CUDA/Vulkan, fused/sequential); a wide and a narrow Gaussian low pass, once, applied to the base and carried into the levels, give a zoned base composite at least twice as close to the uniform fine run with the same (physical) cut as the filtered base grid, over the domain and inside the footprint, and the narrow mask visibly changes the level-1 atlas; fused equals sequential bit for bit and CUDA equals Vulkan (`1e-12`) for `once`, `every 10` iterations and `every 0.2ps`; on a `zero` boundary `batch 4`, `batch 3` and the default equal `nobatch` byte for byte with cadences that end batches, and the debug log shows they batched. | `all checks passed`, exit 0. Parts: `identity`, `accuracy`, `consistency`, `batching`; `--backends cuda` skips the Vulkan comparison. |
| `gate_env_layout.py [--backends] [--precisions]` | gpscalar on a periodic 128 x 128 grid with a static pulse, a time-dependent pulse and a pump: the layouts `2x1`, `1x2`, `2x2`, `4x4` equal the `1x1` run (`1e-12` fp64, `1e-5` fp32) for `compute cached` and `compute device`, fused and sequential, on CUDA and Vulkan. | `GATE ENV LAYOUT: 192 cases, 0 failed`, exit 0. |
| `gate_env_seam.py [--backends] [--precisions]` | gpscalar on a periodic 128 x 128 grid with a pulse whose tail crosses the domain edge: `compute device` equals `compute cached` (`1e-12` fp64, `1e-5` fp32) on CUDA and Vulkan, fused and sequential, for both axes periodic and for x periodic with a wall in y. | `GATE ENV SEAM: 16 cases, 0 failed`, exit 0. |
| `patches.py [--backend]` | Patch output round trip: a zoned nlse2d run (x2 with an x4 inside, noise-free Gaussian) with npy and with txt output; `pyphoenix.load_patches()` of the initial, interval and final patch files; final patches equal the atlas cores of the debug dump bit for bit (npy) and within the print precision (txt); initial patches equal the analytic Gaussian at the physical cell centres; manifest lists zones and files; a run without zones writes no patch file. | `patches: final == atlas cores bit for bit, ...`, exit 0. |
| `bitcmp.py --out dir [--ref dir] [--only s]` | Bit-identity of a build against a reference build: 33 cases x CUDA/Vulkan x fused/sequential x fp32/fp64, every written array (`psi.npy`, `level*_*.npy`) byte for byte; with `--ref` also asserts from the debug log which cases batched. | Run the reference executable first (`--out ref`), then the executable under test with `--ref ref`: `264 runs compared, 0 problems`. |
| `plot_vortex.py` | Figure of the vortex run with x2/x4/x8 zones against base and uniform x8 (`vortex_zones_phoenix.png` in `--work`). | A picture; no check. |

Performance of the zone path is measured with `bench/zones/` (see
[refinement-zone benchmarks](/benchmarks/refinement-zones.md)).

## Related

The Python package has its own suite under `pyphoenix/tests/`, run with
`pytest` (see [pyphoenix](/interfaces/pyphoenix.md)). Physics agreement between
builds is not covered here; it is a manual comparison described in
[baselines and equivalence](/benchmarks/baselines.md).
