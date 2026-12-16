---
type: Architecture
title: Kernel DSL
description: The .dsl kernel language, its emitters, the Slang-to-PTX/SPIR-V JIT pipeline, the compile cache identity, cost accounting, and a trace of one kernel from file to launch.
resource: include/dsl/kernel_format.hpp
tags: [dsl, slang, jit, codegen, kernel-cache]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

A PHOENIX kernel is a small metadata block plus a verbatim [Slang](https://shader-slang.org/)
body. It is not compiled ahead of time: the solver emits a complete Slang
translation unit at run time from the block, a matrix of baked geometry and flags,
and hands it to `slangc` and then to NVRTC (CUDA) or the Vulkan driver (SPIR-V).
Everything that decides what the emitted text looks like lives in
`include/dsl/` and `source/dsl/`; everything that decides *which* kernel to emit,
compiles it and launches it lives in `PHOENIX::KernelRuntime`
(`include/backend/kernel_runtime.hpp`, `source/backend/kernel_runtime.cpp`; the
rest of the runtime is split by concern, see [How the runtime is split](#how-the-runtime-is-split)).

Two kinds of source exist. The equation kernels — the RHS, the three SSFM blocks,
the summation hook — come from the active `.system` document through
`System::dslSourceFromKernelBlock()`, which is the subject of
[system definition](/architecture/system-definition.md). The equation-agnostic
helpers live in `kernels/dsl/*.dsl` and are embedded into the binary at configure
time by `phoenix_embed_dsl_sources()` (`cmake/dsl.cmake`) as
`constexpr const char* kDslSource_<name>`. This concept covers both; the authoring
view is [writing a custom kernel](/usage/custom-kernel.md).

# How

## What a `.dsl` file contains

```
-- Input --
data : complex64 | complex32 & matrix
mask : float64 | float32 | float16 & matrix
-- Output --
data : complex64 | complex32 & matrix
-- Kernel --
    data[i] = data[i] / stage_stride * mask[i];
```

`parseDslSource()` (`source/dsl/parser.cpp`) turns the four sections
(`-- Input --`, `-- Output --`, `-- Shared --`, `-- Kernel --`) into a
`DSL::DslSource`: `scalars`, `inputs`, `outputs`, `shared`, and the body stored
verbatim. The parser does **not** interpret the body; it only validates the
metadata and reports line-numbered errors. It splits lines with the shared
`Str::splitLines` (`include/misc/source_lines.hpp`), which the `.system` parser
also uses; the reserved-name set and the section-marker rule stay separate
because the two grammars differ.

The rules the metadata enforces (`include/dsl/kernel_format.hpp`):

- **Datatype catalog** — `int32`, `int64`, `float16`, `float32`, `float64`,
  `complex32`, `complex64`. A declaration's type position is a `|`-separated list
  ordered highest precision first; `resolveType()` picks the highest one the run's
  `PrecisionCeiling` permits. Ints ignore the ceiling; a declaration is a floor,
  the ceiling is a maximum.
- **`& matrix`** binds the name to a device buffer of any catalog type. A bare
  name binds a scalar into the per-kernel `Arguments` struct, read as
  `arguments.<member>[index]`. `& matrix*` binds the device array of per-subgrid
  base pointers (`T**`) instead of one subgrid's data, which is the halo family.
- **`-- Shared --`** declares file-scope `groupshared` storage sized by
  `DeclaredShared::extent` (0 = `PHOENIX_BLOCK_SIZE`); it becomes no launch
  argument at all. This is how block reductions and the fused-RK stage tiles get
  their memory.
- **Type aliases** — a declaration may write `$T` instead of a type list;
  `EmitConfig::type_aliases` supplies the list before validation. One `.dsl` file
  then serves a complex and a real instantiation of an identical body (halo
  transfer, extrema reduction).
- **Baking** — a scalar in `EmitConfig::bake_set` becomes
  `#define name T(literal)` with the concrete cast; geometry is always baked as
  `PHOENIX_GEOM_*`. Unbaked scalars become `arguments.<type>[index]` loads.
- **Reserved body names** — `i` (padded-subgrid index), `row_stride`,
  `stage_stride`, `arguments`, `tid`.

Two independent knobs are easy to confuse. `DSL::DslTarget` (`CUDA` | `Vulkan`) is
the *compute* target: it is baked as `PHOENIX_TARGET_CUDA` / `PHOENIX_TARGET_VULKAN`
so a body can carry backend-specialized `#if` sections, and it rides in the
emitted-source hash. `DSL::SkeletonBackend` has exactly one value, `CUDA`: it is
the *skeleton* dialect, not the compute target. `slangc` maps the same
`StructuredBuffer<T>` parameters onto CUDA's positional arguments and onto Vulkan
descriptor slots, so there is one skeleton and one body for both backends.

## Substitution and formatting

`DSL::emitKernel(src, cfg, backend)` (`source/dsl/emitter.cpp`) is the pipeline,
in order:

1. `injectEnvelopeCompute()` when `cfg.env_slots` is non-empty — rewrites
   `<slot>[expr]` reads to `phx_env_<slot>(…)` calls and returns the generated
   helpers, which are carried in `cfg.env_prelude`.
2. `resolveBindings()` — resolves each declaration's type, assigns per-vector
   scalar indices in declaration order, dedupes an in/out name into one
   `readwrite` binding, and records `used_vectors` in canonical order.
3. `substituteBody()` — rewrites unbaked scalar names to
   `arguments.<member>[index]`, leaving baked names (resolved by `#define`),
   matrix names, comments, string literals and `.`-member accesses untouched.
4. `markUsedBindings()` — resolves the body's `#if`/`#elif`/`#else` blocks against
   the baked flag map (plus the target defines) and sets `Binding::used` false for
   declarations whose only uses were compiled out. The disabled text stays in the
   source — it disappears only inside slangc — so this is the only way to know
   what a kernel really touches.
5. `emitSkeleton()` (`source/dsl/skeleton.cpp`) — prepends the three embedded
   prelude sources (`kDslPrelude_complex`, `_philox`, `_spectral` from
   `include/dsl/prelude/*.slang`), emits the `#define` set, the `Arguments` struct
   for `used_vectors`, the entry signature (`StructuredBuffer<T>` per matrix, one
   `Arguments` block, `Ptr<Ptr<T>>` where declared), one of four addressing
   prologues (`kCudaPrologue`, `kLinearPrologue`, `kVectorPrologue`,
   `kFusedPrologue` selected by `SkeletonKind` and `elements_per_thread`), and
   finally the substituted body.

The prelude is *baked into* the emitted source rather than `#include`d, so a
kernel text is self-contained: the disk cache keys on the emitted source alone and
needs no include path to reproduce it.

Two precision rules the emitters follow. A baked fp64 scalar is written with Slang's
`lf` suffix, which is only valid on a floating literal, so `kernelWideLiteral()`
guarantees a decimal point (`5` becomes `5.0lf`; a bare `5lf` is an
"invalid suffix 'lf' on integer literal" error). And GLSL.std.450 defines `Sin`, `Cos`, `Tan`, `Exp`, `Log`, `Pow`, `Cosh`, `Atan2` and the
other transcendental instructions for 16/32-bit floats only, yet Slang lowers a double
argument to them on the SPIR-V target: the driver then returns undefined values (garbage
phases, NaN in fp64 SSFM) or crashes creating the pipeline. The top of `complex.slang`
therefore carries portable `phx_sin`, `phx_cos`, `phx_tan`, `phx_exp`, `phx_log`, `phx_pow`,
`phx_cosh` and `phx_atan2` overloads. The double ones branch with `__target_switch`: on
SPIR-V they run software implementations (Cody-Waite reduction with a four-part pi/2 built
from explicit `fma` steps, so the driver cannot fold the parts back into one rounded
constant; Taylor and atanh/atan series; `exp`/`log` split through the exponent bits), and
every other target keeps the native call. The float overloads call the native function.
`emitSkeleton()` appends `#define sin phx_sin` and the matching lines after the prelude for
the Vulkan target only, so kernel bodies, envelope functions and user `.system`
expressions reach the portable versions without being rewritten; the prelude's own double
code (`cexp`, `carg`, the Philox Gaussian) calls the `phx_` names directly. Accuracy is a few
1e-16 (`PHOENIX_vulkan_kernel_test` pins it); `sin`/`cos`/`tan` need `|x| < 1.6e6`, `exp`
saturates outside [-745, 709.78], and `pow` is `exp(y log|x|)`, so it needs an integer
exponent for a negative base. Constants follow the working precision through `phx_pi<T>()`
(used by `ssfm_kx`/`ssfm_ky` and the Philox Gaussian): a bare decimal literal is an fp32 literal in
Slang, and `IFloat` converts only from `float`, so `T(3.14159...lf)` would round through fp32 too;
`phx_pi` is the exact sum of three float terms instead. Prelude code never spells a transcendental
constant as a bare literal. The generated prelude header cuts each prelude file into
8000-character raw literals because MSVC limits one string literal to 16380 bytes.

## The emitters

Four generators build a `DslSource` for `emitKernel` to finish; none of them
writes a skeleton or touches the compiler.

| Emitter | Entry point | Produces |
| --- | --- | --- |
| Stencil | `expandStencilCalls()` (`source/dsl/stencil_emitter.cpp`) | Expands `hamilton_2d(...)`, `derivative_stencil_2d(...)` and their concrete variants (`_9cell_4th`, …) into plain `in_psi[i + …]` text *before* emission, and reports the built-in scalars it introduced. Macro-like on purpose: the sequential path compiles the expression a hand-written body would, and the fused emitter's `in_psi[...]` → groupshared-tile rewrite still sees expanded accesses. Also `zeroStencilCalls()` / `zeroNeighbourReads()` for the SSFM `auto` block and `maxStencilRadius()`. |
| Envelope | `emitEnvelopeFunction()`, `envelopeCallExpression()`, `injectEnvelopeCompute()` | The single source of truth for spatial-envelope math: one `phx_env_<slot>(idx, ox, oy, t)` helper per slot, rendered for both the inlined read path and the device fill kernel (`EnvLayerFilter::All` vs `CachedOnly`). Terms combine with every behaviour in the host's precedence (replace, divide, multiply, subtract, add, max, min, average, after the adaptive/complex and conjugate/real/imag modifiers). A temporal operator chain's terms carry `EnvTemporalSpec` factors (gauss, cos, iexp) that the helper evaluates from `t`, mirroring `Envelope::temporalComponentValue`. On a level-0 helper a decoded node beyond the grid on a periodic axis (a halo cell of a fused tile or of the stage buffers at the seam; `EnvGeometry::periodic_x/y`) is wrapped into `[0, N)`, so an inline pulse next to the seam sees the periodic image the cached matrix holds; a wall axis is not wrapped. |
| Summation | `emitSummationSource()` | The K-sum body for `SumToInput` / `AddToInput` / `Error`, weights named `w0..wN-1` and returned as `baked_weights`; `elements_per_thread = kSummationElementsPerThread = 2` selects the vectorized prologue and the body's own flat-index loop. Equation-specific terms come from the document's `-- Summation Hook --`, selected per component by `sliceSummationHook()`. |
| Fused | `emitFusedSource()` | One tiled kernel computing the whole fixed-step plan: the physics body inlined once per stage, `in_<c>`/`out_<c>` accesses rewritten onto that stage's storage. Each active component is classified on the flag-resolved body (`resolveFlagBlocks()`): a component whose every access indexes exactly `i` is *point-local* and keeps its `cur`, `x` and K values in per-thread arrays of `PHOENIX_FUSED_CPT = ceil(TW*TH / block)` slots; any other component gets `stages + 2` `groupshared` tiles. All cell loops use one unrolled thread-to-cell mapping (`phx_cell = phx_tid + phx_j * PHOENIX_BLOCK_SIZE`), so slot `phx_j` names the same cell in every loop and the arrays stay in registers. `shared_bytes` sums `(stages + 2) * TW * TH` times each tiled component's own element size. In gpscalar the reservoir `n` is point-local, so a pumped run needs the shared memory of `psi` alone. Returns the `FusedGeometry` (tile, blocks, stages, `shared_bytes`, `fits`) the caller bakes into `EmitConfig`. |

Stencil expansion happens in `System::dslSourceFromKernelBlock()`, not inside
`emitKernel`, because the expansion also decides which built-in scalars the
kernel must declare.

## Identity: three cache keys, not one

Conflating them is a correctness bug, and the code separates them explicitly.

| Key | Built from | Answers |
| --- | --- | --- |
| `KernelRuntime::Key::cacheKey()` → `kstr` | family, stage, `ch`, `w`, `complex_dt`, `reset`, component count, element/element-map/axis/`n`, reduce stride, gather region, matrix geometry, weights, hook target, envelope slot, fused plan + tile | *which kernel to emit* |
| `family_geo` (variant group) | `kstr` + baked geometry + `block_size` + active system name + a digest of the evaluated guard-define map + the envelope-spec signature | *which variants may replace each other* |
| `full_key` (compiled identity) | `family_geo`, the separator `src`, and the FNV-1a digest of the emitted source | *which binary this is* |

The source hash is what makes a baked-value edit (same flags and geometry, new
immediates) a new kernel instead of a stale hit — and the reason a reverted edit
finds its previous entry on disk again. `variant_key_` maps `family_geo` to the
current `full_key`, so when a new variant is compiling the *previous* one keeps
running as the async fallback; `installReadyKernels()` swaps at the next step
boundary and parks the replaced `CompiledKernel` in `retired_` (destroying it
would unload a `CUmodule` a recorded graph still references).

Argument lists have a fourth identity: the compiled kernel's `identity` plus
`bindingHash(matrices)`, with one arglist per subgrid nested inside the entry. One
compiled kernel is deliberately shared across buffer sets, so an arglist keyed on
the kernel alone would hand the new launch the old device pointers.

## Compilation

`compileKernel()` chooses a path: an async result that is ready, else the last
variant of the same `family_geo` while the replacement compiles (unless
`--jit stall` forbids a stale fallback), else a wait, else enqueue on the worker
pool or compile inline. `compileProgram()` is the backend seam.

**CUDA** (`source/backend/cuda/jit_compiler.cpp`):
disk-cache load → else `runSlang(meta, tool, SlangTarget::Cuda)` (the shared
frontend in `source/dsl/slang_frontend.cpp`) writes `<entry>.cu` into the worker's
own scratch directory and returns CUDA C++ → `compileCu()` runs NVRTC with
`-arch=sm_<major*10+minor>` and `-std=c++17` (plus `-DSLANG_CUDA_ENABLE_HALF` and
the toolkit include path when anything resolved to fp16) → PTX and cubin →
`NVRTC::CudaModule` → `cuModuleGetFunction(entry_name)` → `CudaKernelProgram`.

**Vulkan** (`source/backend/vulkan/kernel_runtime_vulkan.cpp`):
disk-cache load requires *both* the module and `<key>.refl` (a module without its
reflection cannot be bound) → else `runSlang(..., SlangTarget::SpirV, want_reflection=true)`
→ `parseKernelLayout()` reads slangc's `-reflection-json` → `makeVulkanProgram()`
builds `VulkanKernelProgram`: the shader module, one descriptor-set layout of
storage buffers, a pipeline layout with an optional push-constant range, and the
pipeline. Each distinct binding set gets one cached `vk::DescriptorSet`, because a
recorded plan may still reference it.

The disk cache (`DSL::JitCache`, `include/dsl/jit_cache.hpp`) lives under
`~/.cache/phoenix/` (override `PHOENIX_CACHE_DIR`) and keys on
`JitCache::keyFor(source, jitToolchainTag(backend, arch, device, driver))` where
the tag ends in `kDslGeneratorVersion` (`"2026-09-23.2"`). Bumping that constant
invalidates every entry, which is the only safe response to a change in the
emitters or the prelude. Failures are best-effort: an unwritable directory or a
corrupt entry is a miss, never a failed run. `--jit nocache` is expressed by not
creating a cache at all; `--jit alwaysrecompile` sets `bypassLoad`.

Two brackets keep the compile work legal. `beginPrefetch()` makes `launch()` only
emit and enqueue, so `Dispatcher::solverSequence` can sweep a whole step's variants
onto the worker pool and call `waitAllCompiles()` once instead of compiling them
serially. `beginPrepare()` then runs the same content again to allocate scalar
buffers and build arglists *without launching*, because a `cudaMalloc` or a
synchronous H2D copy is illegal inside stream capture. `beginCapture()` suppresses
the scalar refill during the capture itself. A replayed plan never calls `launch()`,
so `syncPlanKernelScalars()` re-uploads the unbaked scalars (`t`, `dt`, `t_max`; `t` is
the step-start time, which a stage body reads as `t + w * dt`, see
[stage time](/architecture/solver.md#stage-time)) before every submission, gated by a byte comparison so an unchanged value costs
nothing.

### Levels and scalar slots

A kernel belongs to one refinement level (`KernelKey::level`, default 0). The emitter reads
the geometry of that level (`Solver::levelParameters( level )`; level 0 is `system.p` itself),
and `cacheKey()` appends `|L<level>` only when the level is not 0, so a run without
refinement produces the same selector strings, entry names and source as before. The
built-in grid and time scalars (`dx`, `dV`, `dt`, `t`, ...) are read from the kernel's level.
A kernel's scalar buffer holds one slot per substep of its level (`launch( ..., scalar_slot )`):
slot `s` carries `t + s * dt` of that level. `syncKernelScalars()` packs all slots into one
buffer and uploads it once; `arglist()` binds the sub-range of the launch's slot. A run
without refinement has exactly one slot, so the buffer layout is unchanged.

## Cost accounting

`compileProgram()` counts static ops from the IR it just produced — `countPtxOps`
on the PTX, `VK::countSpirvOps` on the SPIR-V words the pipeline was built from —
and returns them in `CompileOutcome::cost`, so the counts survive a disk-cache hit.
The first launch of each compiled variant calls `recordLaunchCost()`, which adds
the compulsory traffic implied by the argument list *actually bound*: a binding
whose uses the baked flags compiled out is absent by construction, a
pointer-array parameter counts as 8 bytes rather than a grid, and a summation is
charged for the non-zero weights its body reads rather than for the whole K array.
The completed `KernelCostStore::Cost` goes to the process-wide store, where the
timing sink's counterpart turns it into an achieved bandwidth and the benchmark
exporter into a roofline estimate.

## How the runtime is split

`KernelRuntime` is one class spread over files that each own one concern, so no
translation unit carries emission, threading and launching at once.

| File | Owns |
| --- | --- |
| `include/backend/kernel_key.hpp`, `source/backend/kernel_key.cpp` | `KernelKey` (the codegen identity), its `cacheKey()`, the family/element/reduce-map enums and `kernelFamilyName()`. `KernelRuntime::Key`, `Family`, `Elem` and `ReduceMap` are aliases of these. |
| `include/backend/kernel_emitted.hpp` | `EmittedKernel` (kernel plus identity keys) and `EmitMemo`. |
| `include/backend/kernel_compiled.hpp`, `kernel_program.hpp` | `CompiledKernel`, `ArgSlot`, `AsyncRequest`, `AsyncResult` and the `KernelProgram` seam. |
| `source/backend/kernel_emit.cpp`, `include/backend/detail/kernel_emitter.hpp` | `KernelEmitter`: one phase per family group (`emitPhysics`, `emitSsfm`, `emitSummation`, `emitFused`, `emitHalo`, `emitReduce`, `emitUtility`, `emitEnvelopeFill`), then `identify()`. Also `emitContextFingerprint()` and `bakedScalarFingerprint()`. |
| `source/backend/kernel_compile_workers.cpp` | The worker pool (`startWorkers`, `stopWorkers`, `workerMain`), the queue, `compileKernel`/`compileInline`, `installReadyKernels` and the `--jit stall` policy. |
| `include/backend/kernel_debug_dump.hpp`, `source/backend/kernel_debug_dump.cpp` | `KernelDebugDump`: the `--jit debug` source, intermediate and assembly dumps. |
| `source/backend/kernel_runtime.cpp` | Lifecycle, the compiled-kernel cache, scalar resolution and the per-launch path (`launch`, `arglist`, `syncKernelScalars`). |
| `include/backend/detail/slangc_locator.hpp`, `source/backend/slangc_locator.cpp` | slangc discovery: beside the executable, `PHOENIX_SLANGC`, `PATH`, then the baked in-tree path. |
| `include/backend/detail/tool_locator.hpp`, `source/backend/tool_locator.cpp` | Generic tool lookup and `runToolToText()`, shared by slangc discovery and both backends' disassembler lookups. |

`KernelEmitter` is a friend of `KernelRuntime`, so the phases read the solver, the
precision ceiling, the target and the scalar baking without widening the public
interface. The class stays backend-neutral: no file in this table includes a CUDA
or Vulkan header.

## Trace: `kernels/dsl/fft_mask.dsl`

1. **Embed.** `cmake/dsl.cmake` reads `kernels/dsl/fft_mask.dsl` and writes
   `constexpr const char* kDslSource_fft_mask = R"DSL(…)DSL";` into
   `<build>/dsl/kernels_gen.hpp`, which `source/backend/kernel_emit.cpp`
   includes as `kernels_gen.hpp`.
2. **Demand.** `Solver::applyFFTFilter(true)` (`source/solver/solver_fft.cpp`),
   reached from `Solver::iterate`'s FFT cadence, forward-transforms every
   `has_fft` component with `fft_->transform_2d(...)`, then for each component
   with a `c.fft_mask` builds a `KernelRuntime::Key{family = FftMask}` and a
   `MatrixBindings{{"data", c.fft->devicePtr()}, {"mask", c.fft_mask->devicePtr()}}`
   and calls `dispatcher().jit().launch(key, m, 0, shape, label, 0, nullptr)`.
   The `nullptr` stream is deliberate: the mask runs outside the recorded plan.
3. **Lookup.** `KernelRuntime::launch` builds `key.cacheKey()` once and calls
   `kernel(key, kstr)`, which either hits `emit_memo_` — revalidated against
   `emitContextFingerprint()` and `bakedScalarFingerprint()` — or emits.
4. **Emit.** `emitKernel(key, kstr)` constructs a `KernelEmitter`
   (`include/backend/detail/kernel_emitter.hpp`), whose constructor sets
   `cfg.kernel_name = "fft_mask_" + hex64(fnv1a64(kstr))`,
   `cfg.ceiling`, `cfg.block_size`, `cfg.target = target()` (CUDA, or
   `DslTarget::Vulkan` from `KernelRuntimeVulkan::target()`), and
   `cfg.geometry = {N_c, N_r, 0, 0, N_c}` — halo 0, so the subgrid prologue
   degenerates to `i = tid` over `N = N_c*N_r`. `emitUtility()` then calls
   `DSL::emitKernel(kDslSource_fft_mask, cfg.kernel_name, cfg)`.
5. **Parse and emit.** `parseDslSource()` yields one `data` input, one `mask`
   input and one `data` output; `resolveBindings()` dedupes `data` into a single
   `readwrite` binding resolved to `Complex64`/`Complex32` and `mask` to
   `Float64`/`Float32`/`Float16`; `substituteBody()` has nothing to rewrite
   (no scalars); `emitSkeleton()` emits
   `StructuredBuffer<complex<T>> data` and `StructuredBuffer<S> mask`, the
   `kCudaPrologue`, and the body verbatim — with `stage_stride` coming from the
   prologue, which is why the file's comment says it equals `N_c*N_r`.
6. **Identify and install.** `KernelEmitter::identify()` appends the geometry/block-size/system/
   guard-digest `geo` string and the source hash to form `full_key`, stores the
   `EmitMemo`, and `compileKernel` resolves or enqueues the compile.
7. **Compile.** `KernelRuntimeCUDA::compileProgram` → `JitCompiler::compile` →
   `runSlang` (slangc) → `compileCu` (NVRTC) → PTX → `CudaKernelProgram`. On
   Vulkan the same emitted source goes to `runSlang(..., SpirV, want_reflection=true)`
   and becomes a `VulkanKernelProgram`. Either way the artifact is stored in
   `~/.cache/phoenix/` under the source+toolchain key, so the second run of the
   same configuration loads it instead of compiling.
8. **Bind.** `arglist()` builds a `KernelArgList` through
   `KernelArgList::make(meta, matrix_resolver, vector_resolver)` — for this
   kernel two matrix slots and no `arguments` vectors — keyed by
   `identity|mb<bindingHash>|s<subgrid>`.
9. **Launch.** `launch()` publishes the cost once, then calls
   `ck.program->launch(shape, al, stream)` with the shape from
   `getLaunchParameters(N_c, N_r)` = `defaultLaunchShape(block_size, N_c, N_r)`.
   On CUDA that is `cuLaunchKernel` on the default stream; on Vulkan, with no
   recording stream, it is `VK::Context::oneTimeSubmit()`, which submits and
   blocks.
10. **Finish.** `applyFFTFilter` inverse-transforms back into
    `c.current->fullMatrixPointer()` and calls `c.current->toSubgrids()`.

# Why

Baking rather than branching is the central constraint. Geometry, block size,
stage abscissa, tableau weights and feature flags are all compile-time literals in
the emitted source, because the alternative — a kernel that reads its halo depth
or its feature set at run time — costs a register-resident predicate in every
inner loop and prevents the compiler from unrolling or vectorizing the stencil.
The price is a combinatorial set of variants, which is why identity, the disk
cache and the async fallback exist at all, and why a live edit that changes a
*baked* parameter has to recompile while one that changes an *unbaked* parameter
only re-uploads a scalar buffer.

Stencil expansion is textual for a second, structural reason: the fused emitter
rewrites `in_<c>[...]` into groupshared-tile reads, and a real prelude *function*
would take a `StructuredBuffer` and read global memory instead of the per-stage
tile. A macro-like expansion keeps both paths compiling the same expression.

# Related

- [Compute backends](/architecture/compute-backends.md) — `KernelRuntime`'s host.
- [System definition](/architecture/system-definition.md) — where the physics
  bodies and guard maps come from.
- [Integrators](/architecture/integrators.md) — the plans the fused emitter
  inlines.
- [Writing a custom kernel](/usage/custom-kernel.md) — the authoring grammar.
- [Benchmark harness](/benchmarks/harness.md) — reads `KernelCostStore`.
