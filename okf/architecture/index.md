# Architecture

How a run is put together: the text that declares the physics, the tables derived
from it, the solver that steps it, the schemes that choose the step, the backends
that execute it, the kernels it runs, the measurements taken along the way, the
files that come out, and the window onto all of it.

## Concepts

* [System definition](system-definition.md) - The `.system` document, its parser
  and validation passes, guards as allocation gates, and the matrix, envelope and
  kernel-binding objects a document becomes.
* [Parameter registry](parameter-registry.md) - The one descriptor table behind
  argv parsing, `--help`, the GUI editor, config load and timeline replay.
* [Solver](solver.md) - Ownership of the device matrices, subgrids and halos, the
  host-mirror cache, `iterate()`, batching, and the pause handshake with the GUI.
* [Refinement zones](refinement-zones.md) - The experimental host-side zone model:
  the `--zone` spec and validation, level coordinates, atlas packing and the
  transfer tables of locally refined x2, x4, x8 rectangles.
* [Refinement zones runtime](refinement-zones-runtime.md) - The solver side of the
  zones: refined levels, the transfer kernel, the superstep plan, envelopes and temporal
  amplitudes on levels, and the memory of the tables.
* [Integrators](integrators.md) - The Butcher tableau, `SchemeSpec`, `StepPlan`
  and `ExecutionStrategy` chain, the scheme set, the SSFM exception, and
  `REGISTER_SOLVER`.
* [Compute backends](compute-backends.md) - The backend-neutral `Dispatcher`
  contract and step verbs, the CUDA-graph and Vulkan-command-buffer plans,
  buffers, device FFT and RNG, capability negotiation and autotuning.
* [Kernel DSL](dsl.md) - The `.dsl` kernel format, the stencil, envelope,
  summation and fused emitters, the Slang-to-PTX/SPIR-V JIT pipeline and its
  caches, cost accounting, and one kernel traced from file to launch.
* [Analysis](analysis.md) - Observables and their expressions, tracked points and
  cuts, spectra, kymographs, statistics, topology, mode projection, and which of
  them runs on the solver thread.
* [Sessions and output](session-and-output.md) - The run from argv through the
  session and solver thread to the output worker, the write queue, the cadence
  schedule and the on-disk formats.
* [GUI](gui.md) - The SFML/ImGui shell: the frame loop, the window table and
  panel model, the solver-pause contract, launch and stop, and the SFML/ImGui
  boundary.
* [GUI shell and Properties](gui-shell.md) - The top bar, rail, status bar,
  workbenches, and the Properties column with its edit modes and tabs.
* [GUI windows](gui-windows.md) - The editor frame and settings sidebar, the
  matrix view, the Overview hub, Runstring, Run Summary, Timeline and Δt
  Schedule, the window table and the overlay coordinate convention.
* [GUI widget kit](gui-widget-kit.md) - Sections, property rows and their
  states, fields, buttons, lists and callouts.
* [GUI analysis and data windows](gui-analysis.md) - How the GUI mirrors the
  analysis engine, the tracker windows, the matrix view, snapshots, history, the
  envelope editor, Benchmarking and Developer.
* [GUI design system and layout](gui-design-system.md) - Size, colour and unit
  tokens, the shared widgets, the colormap store, the default dock layout and
  layout files.
* [GUI state](gui-state.md) - The matrix registry and panels, `.phoenix`
  projects, snapshots and the timeline recorder.
* [GUI capture](gui-capture.md) - Scripted screenshots: the directive, readiness
  rules, the workspace grab and the scenario script.

## How they compose

```
argv ──► SystemParameters ──► SimulationSession ──► Solver ──► Dispatcher
           │  (registry)          │  (thread)          │  (iterate)   (device)
           │                      │                    │
           └─ SystemDocument ─────┴─► MatrixRegistry ──┴─► MatrixContainer
                 (parser)              EnvelopeRegistry
                                       guard_defines
                                       kernel bindings ──► JIT kernels
                                                              │
                                       KernelRuntime ──► slangc ──► NVRTC / SPIR-V
                                            │              (dsl)     (backend)

SimulationSession ──► AnalysisEngine ──► OutputAnalysisWorker ──► analysis/*.csv
                  └──► FileHandler ──► write workers ──► <--path>/

GuiApp (source/gui/sfml/gui_app.cpp)
   └─► GuiContext ──► buildWindowTable() ──► windows + matrix panels

GUI thread ──► SolverControl ──► SolverThreadState ──► solver thread
                (pause request / confirm, display lock, dirty flags)
```

A run string is parsed by the [parameter registry](parameter-registry.md) into a
`SystemParameters`, whose physics comes from the active
[system definition](system-definition.md). The
[session](session-and-output.md) builds a [solver](solver.md) from that
configuration, the solver drives the scheme picked out of
[integrators](integrators.md), and each step verb issues kernels that the
[compute backend](compute-backends.md) records into a plan and the
[kernel DSL](dsl.md) generated and compiled. The session's own loop decides when
to sample [analysis](analysis.md) and when to hand frames to the `FileHandler`.
The [GUI](gui.md) sits beside that loop: it reads the published mirrors, edits the
same `SystemParameters`, and parks the solver thread before it touches device
state.

## Related

* [Command line](../usage/cli.md) - The run-string syntax these concepts consume.
* [System files](../usage/systems.md) - The built-in models.
* [Writing a custom kernel](../usage/custom-kernel.md) - The document grammar as
  an author sees it.
* [Output files](../usage/output-files.md) - The directory layout and file
  formats.
* [Benchmark harness](../benchmarks/harness.md) - The other driver of a run
  string.
