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
`-DPHOENIX_BACKEND_VULKAN=ON`. Binaries land in `bin/<group>/` under
`RUNTIME_DIR`.

## What each covers

### `bin/system/` — the system document and its registries

| Executable | Covers |
| --- | --- |
| `PHOENIX_system_parser_test` | The system-file grammar end to end: minimal and full fixtures, accessor scanning, guard and formula ASTs, and a battery of malformed documents whose collected diagnostics are asserted. |
| `PHOENIX_system_registry_test` | The `ParameterRegistry` synthesized from a parsed document: names, types, units, ranges, defaults, and derived-formula evaluation. |
| `PHOENIX_matrix_registry_test` | Declared matrix slots: allocation gating, state-component ordering and declarative output selection. |
| `PHOENIX_matrix_init_test` | The layered init chain (`envelope`, `file`, `copy`, `random`, `empty`), deterministic random init, and file loading with grid interpolation for npy/ash/txt. |
| `PHOENIX_matrix_io_test` | The shared matrix I/O hub: txt/npy/ash round-trips for real and complex data, binary-mode file integrity, header probing, and rejection of the retired MATLAB container. |
| `PHOENIX_units_test` | The SI unit grammar and scaling, and the `-- Units --` section. |
| `PHOENIX_guard_eval_test` | The guard evaluator: parameter comparisons, envelope emptiness, matrix presence, `and`/`or`/`not`, guard-to-guard references, and the built-in systems' own guards. |
| `PHOENIX_envelope_registry_test` | One slot per `& envelope` matrix, own-matrix targets, the synthesized amplitude set, and the parse error for `& envelope` on a state. |
| `PHOENIX_envelope_move_test` | The envelope `move` and `compute` grammar, the `auto` resolution rule, and the host-side movement math. |
| `PHOENIX_filehandler_test` | The asynchronous matrix writer and its failure reporting — in particular that a failed write can never leave a 0-byte file with a zero exit code. |
| `PHOENIX_phoenix_project_test` | The `.phoenix` project container: save/load round-trips for every profile and matrix container, the manifest checklist, the embedded system text and its hash, and schema rejection. |
| `PHOENIX_timeline_recorder_test` | GUI timeline gesture coalescing (one event per slider drag) and the replay cursor. |

### `bin/dsl/` — the kernel DSL and its toolchain

| Executable | Covers |
| --- | --- |
| `PHOENIX_dsl_parser_test` | The DSL parser and skeleton round-trip: metadata, precision resolution and demotion floors, substitution safety, bake-literal validation, binding indices, emitted-source structure, the `Arguments` parameter model, plus device round-trips through slangc and NVRTC for the scalar, summation and datatype cases. Sources under `tests/dsl/parser/`: `parser_test_main.cpp` (driver and shared check counter), `parser_unit_tests.cpp` (host-only), `parser_roundtrip_tests.cpp`, `parser_halo_tests.cpp` and `parser_fused_tests.cpp` (device), over `test_device.hpp`. |
| `PHOENIX_dsl_prelude_test` | The Slang prelude (`complex.slang`, `spectral.slang`, `philox.slang`) compiled to CUDA and executed; also builds the SPIR-V check target `PHOENIX_dsl_spirv_check`. CUDA only. |
| `PHOENIX_dsl_nvrtc_spike` | The original NVRTC spike: baked and unbaked scalar variants on several grid sizes, compared against an ahead-of-time reference body. CUDA only. |
| `PHOENIX_envelope_emitter_test` | The envelope emitter: the generated helper, the body rewrite, the input/scalar surgery, and that an empty slot list leaves the emitted source untouched. |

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
| `PHOENIX_vulkan_kernel_test` | A DSL kernel actually executing on Vulkan: emit, `slangc -target spirv`, shader module and descriptor layout from reflection, dispatch, read-back against the host computation. |

The Vulkan tests exit with code **2** when the machine has no Vulkan device —
"nothing to test", which is not a failure of the code.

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

## Related

The Python package has its own suite under `pyphoenix/tests/`, run with
`pytest` (see [pyphoenix](/interfaces/pyphoenix.md)). Physics agreement between
builds is not covered here; it is a manual comparison described in
[baselines and equivalence](/benchmarks/baselines.md).
