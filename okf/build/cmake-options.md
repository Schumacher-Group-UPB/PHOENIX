---
type: Reference
title: CMake options
description: Every cache variable and option the configure step reads, with its default and effect.
resource: cmake/options.cmake
tags: [build, cmake, configuration]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

The configure-time knobs of a PHOENIX build. They are defined in
`cmake/options.cmake` and consumed by `CMakeLists.txt` and the `cmake/target_*`
and `cmake/*.cmake` modules; everything not listed here is per-run and belongs
on the command line instead.

# How

## Build shape

| Option | Default | Effect |
| --- | --- | --- |
| `BUILD_ARCH` | `gpu` | Accepted value is `gpu` only. Anything else is a fatal configure error: the CPU/OpenMP backend was removed and only GPU builds exist. |
| `ARCH` | `none` | CUDA architectures. `none` sets `CUDA_ARCHITECTURES OFF` (no device code; the JIT still compiles kernels for the actual device at run time), `all` builds for `60;61;70;72;75;80;86;89;90;100;120`, and a number such as `86` builds for that SM only. Ignored by a Vulkan-only build. |
| `RUNTIME_DIR` | `${PROJECT_SOURCE_DIR}/bin` | Where every executable lands: `PHOENIX`/`PHOENIX_GUI` at the top, test executables in `bin/<group>/`. |
| `PHOENIX_EXE_SUFFIX` | empty | Appended to the executable name after the `_GUI` part. Release CI passes `_cuda`, `_vulkan` or `_cuda_vulkan` so the three archives do not collide when extracted side by side. Development builds leave it empty. |
| `ENABLE_TESTS` | `OFF` | Builds the verification executables. Without it, `bin/` holds only the solver. See [testing](/testing/index.md). |

## Backends

| Option | Default | Effect |
| --- | --- | --- |
| `PHOENIX_BACKEND_CUDA` | `ON` | Enables the CUDA language, links `cudart_static`, `cufft`, `curand`, `nvrtc`, `cuda_driver`, and on Windows delay-loads `cufft64_*.dll`, `nvrtc64_*.dll` and `nvcuda.dll` so the binary starts on a machine without CUDA. |
| `PHOENIX_BACKEND_VULKAN` | `OFF` | Compiles the headless Vulkan compute backend (Vulkan-Headers, volk, VMA, VkFFT, glslang). No Vulkan SDK is needed on the machine. |

At least one backend must be `ON`; both `OFF` is a fatal configure error. Both
`ON` produces a binary that probes CUDA first at run time and falls back to
Vulkan when CUDA is unavailable — the `cuda_vulkan` release archive.

## Front end

| Option | Default | Effect |
| --- | --- | --- |
| `SFML` | `OFF` | Builds the SFML + ImGui GUI. The executable is named `PHOENIX_GUI` instead of `PHOENIX`, links `sfml-graphics`/`sfml-window`/`sfml-system`, `ImGui-SFML` and `nfd`, and defines `SFML_RENDER`. With a shared SFML, the DLLs/SOs are copied next to the executable after the build. |
| `SFML_STATIC` | `OFF` | Static SFML and static C++ runtime (`BUILD_SHARED_LIBS=OFF`, `SFML_STATIC_LIBRARIES=ON`, `SFML_STATIC` define, plus `opengl32 winmm gdi32` on Windows). Has no effect when `SFML=OFF`: configure prints a warning. |
| `THEME` | `PHOENIX` | GUI theme, `PHOENIX` or `spectrum`. Any other value is a fatal error. Selects `PHOENIX_THEME_PHOENIX` or `PHOENIX_THEME_SPECTRUM`. |
| `PRETTYCMD` | `all` | Terminal decorations: `all`, `colors`, `symbols`, `none`. `none` defines both `PC3_NO_ANSI_COLORS` and `PC3_NO_EXTENDED_SYMBOLS`, `colors` only keeps colour, `symbols` only keeps the glyphs. |

## Physics toolchain

| Option | Default | Effect |
| --- | --- | --- |
| `PHOENIX_DSL` | `ON` | Builds the Slang DSL toolchain and the JIT kernel runtime. `OFF` is a fatal error: the hand-written ahead-of-time kernels were retired and the solver runs only JIT-compiled DSL kernels. |

## Identity

| Variable | Source | Effect |
| --- | --- | --- |
| `PHOENIX_VERSION` | environment | Embedded version string. When unset, the version is `v0.0.0-development-<UTC timestamp>` and the build is marked a development build. |
| `GIT_COMMIT` | `git rev-parse --short HEAD` | Embedded commit hash, `unknown` when git is unavailable. |
| `PHOENIX_VERSION` / `GIT_COMMIT` | — | Both reach the binary as compile definitions and are printed in the banner, `manifest.json` and the harness report. |

A development build additionally copies the executable to
`bin/<name>_development_<timestamp><ext>` after every link, so successive builds
never overwrite a binary you may still be comparing against.

## Pinned dependency versions

Overridable cache variables, all in `cmake/`:

| Variable | Default |
| --- | --- |
| `SLANG_GIT_TAG` | `v2026.14.1` |
| `VULKAN_HEADERS_GIT_TAG`, `VOLK_GIT_TAG`, `GLSLANG_GIT_TAG` | `vulkan-sdk-1.4.328.1` |
| `VMA_GIT_TAG`, `VMA_HPP_GIT_TAG` | `v3.4.0`, `v3.4.0+2` |
| `VKFFT_GIT_TAG` | `v1.3.4` |
| `SPIKE_SIZES` | `256;1024` (NVRTC spike test grids, test builds only) |

nlohmann/json (`v3.12.0`), miniz (`2.1.0`), SFML (`3.1.0`), ImGui
(`v1.91.9-docking`), ImGui-SFML (`v3.0`), ImPlot (`v1.0`), ImPlot3D (`v0.4`),
nativefiledialog-extended (`v1.3.0`), ImNodeFlow and ImSpinner (commit pins) are
declared inline in `cmake/dependencies.cmake`.

## Packaging

`cmake --install <build> --prefix <dir> --component phoenix_bundle` installs the
executable, `slangc`, the Slang libraries and `REQUIREMENTS.md` into one folder.
The layout is flat on Windows (the DLLs must sit beside `slangc.exe`) and
`bin/` + `lib/` on Linux (so `slangc`'s RUNPATH resolves). See
[prebuilt binaries](/build/binaries.md).

## Names that are not options

These appear in older instructions and in old container files but are not
options any more; CMake accepts them and reports them as unused variables:

`PRECISION`, `ENABLE_BENCHMARKING`, `CPU`, `TETM`, `FP32`, `SFML_PATH`. Device
precision, the benchmark observer and the equation are chosen per run
(`--precision`, `--benchmark`, `--system`); the CPU backend and the Makefile
variables that selected it no longer exist.

## MSVC specifics

`cmake/options.cmake` overrides the release flags for MSVC: `CMAKE_CXX_FLAGS_RELEASE`
becomes `/Od /MD /W1 /EHsc /Zc:preprocessor` and `CMAKE_CUDA_FLAGS_RELEASE`
becomes `-O0`, with `CUDA_OPTIMIZATION_LEVEL 0` on the target. A Release build
with MSVC is therefore unoptimised on the host side and relies on the JIT for
device code; use a non-MSVC toolchain if you need an optimised host path.

# Why

`BUILD_ARCH`, `PHOENIX_DSL` and the two backend flags all fail hard instead of
silently degrading. A build that asked for the removed CPU backend, for
hand-written kernels, or for no backend at all would otherwise produce a binary
that configures, links and then cannot run a single step; the fatal messages
name the supported alternative instead.

`ARCH=none` being the default keeps a developer build fast — device code is JIT
compiled for the actual device, so a fat binary only buys start-up time on
machines you do not know in advance, which is what the release archives use
`-DARCH=all` for.

# Examples

```bash
# Headless, both backends, release-shaped executable names
cmake -B build -S . -DBUILD_ARCH=gpu -DSFML=OFF -DPHOENIX_BACKEND_VULKAN=ON -DARCH=all

# GUI build with a static SFML and the alternate theme
cmake -B build_gui -S . -DBUILD_ARCH=gpu -DSFML=ON -DSFML_STATIC=ON -DTHEME=spectrum

# Single architecture, quiet terminal
cmake -B build_86 -S . -DBUILD_ARCH=gpu -DARCH=86 -DPRETTYCMD=none
```
