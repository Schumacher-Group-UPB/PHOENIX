# Update Log

## 2026-11-19
* **Update**: [Container](/build/container.md) rewritten for the current image: one `Dockerfile` with a `runtime-vulkan` lane (`PHOENIX_GUI_vulkan`, 807 MB, no CUDA toolkit) and a `runtime-cuda` lane (`PHOENIX_GUI_cuda_vulkan`, 4.6 GB on the CUDA 13.3 runtime base), both built in one shared stage. The entrypoint is the executable, the host workspace is mounted as the working directory, and the per-host device matrix (including the absence of a Vulkan ICD under Docker Desktop on Windows) is tabulated.
* **Update**: [pyphoenix](/interfaces/pyphoenix.md) documents the container launcher: `runtime`, `image` and `pull` on `run()`, the `PHOENIX_*` overrides, `px.probe`, the lane naming and the rewritten `pyphoenix.json` fields.
* **Create**: `.github/workflows/containers.yml` builds and publishes both lanes to the GitHub Container Registry on a version tag or manual dispatch.

## 2026-11-11
* **Fix**: A run launched from the GUI died with `cuModuleLoadData: invalid device context`. The CUDA primary context was created on the GUI's short-lived launch thread and died with it, and the frame loop — which compiles and launches from the envelope/matrix reconcile paths — never bound a context at all. `backend/cuda/primary_context.hpp` now retains the context per device for the process lifetime and `Compute::Device::bindCurrentThread()` binds it on the solver thread, the JIT workers and the GUI frame loop before their first device call; `--jit verbose` notes the compiling thread id. A frame that throws is now reported and torn down normally instead of unwinding out of `main`. See [solver](architecture/solver.md#the-device-context-is-per-thread-not-per-process).

## 2026-11-10
* **Create**: Established the OKF bundle, the [documentation standard](conventions/documentation.md), the `Doxyfile`, and the `docs` workflow.
* **Create**: `tools/cpp_lex.py`, `tools/doc_verify.py`, and `tools/doc_lint.py` — the comment-aware lexer and the two gates used while migrating the sources.
* **Update**: Baseline before the code migration: 203 files without a `@file` block, 9,327 plain comments, 1,796 undocumented function definitions, 11 `.md` files outside the bundle.
* **Create**: User-facing concepts: build routes (container, binaries, source, CMake options), the command-line reference, system files, custom kernels, output files, `pyphoenix`, the benchmark harness and baselines, and the test map.
* **Create**: Architecture concepts: system definition, parameter registry, solver, integrators, analysis, session and output, compute backends, kernel DSL, GUI.
* **Update**: Consistency pass — defaults, file names and CLI syntax checked against the source; `generated.by` normalised to the OKF actor convention.
* **Update**: All C/C++ sources migrated to Doxygen: 431/432 files carry a `@file` block (the one exception is the vendored ImGui theme header), plain comments reduced from 9,327 to 15 (all inside the vendored `include/core/half.hpp`), and 1,796 undocumented definitions documented.
* **Update**: Documentation consolidated — `manual_*.md`, `custom_kernel.md`, `bench/README.md`, `baselines/*.md`, `cmake/packaging/REQUIREMENTS.md` and `source/gui/sfml/README.md` were migrated into this bundle and removed. `README.md`, `pyphoenix/README.md` and the `examples/**/README.md` set remain as human-facing entry points.
* **Update**: `tools/doc_lint.py` and `tools/doc_verify.py` are green on the whole tree; `.github/workflows/docs.yml` enforces both on every change.
* **Update**: Added the tag ladder to the [documentation standard](conventions/documentation.md) — which rung carries which fact, all-or-nothing `@param` sets per function, and the restriction of `@par Implementation` to facts about the function's own body.
