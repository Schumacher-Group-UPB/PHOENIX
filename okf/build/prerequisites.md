---
type: Reference
title: Build prerequisites
description: What has to be on the machine to configure and build PHOENIX, and which of those are fetched automatically.
resource: CMakeLists.txt
tags: [build, prerequisites, cuda, vulkan, cmake]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

The set of tools a source build needs before `cmake` will configure. Most of the
third-party code is downloaded and built by CMake at configure time, so the list
of things you install by hand is short: a C++20 compiler, CMake, OpenMP, and
nvcc if you want the CUDA backend.

# How

## Required

| Component | Version | Why |
| --- | --- | --- |
| CMake | ≥ 3.25 | `cmake_minimum_required(VERSION 3.25)` in `CMakeLists.txt`. |
| C++20 host compiler | GCC 13, Clang, or MSVC 19.x | The host sources and every JIT-emitted kernel interface use C++20. Non-MSVC builds pass `-std=c++20`; MSVC gets `/std:c++20` and `/Zc:preprocessor`. GCC 13 and MSVC 19.x are what CI and the release binaries use. |
| OpenMP | compiler runtime | `find_package(OpenMP)` is unconditional and the executable links `OpenMP::OpenMP_CXX`. MSVC uses `/openmp`, others `-fopenmp`. |
| nvcc (CUDA toolkit) | 12.x | Only when `PHOENIX_BACKEND_CUDA=ON` (the default). 12.8 is what the release binaries are built with; 13.x is handled (the toolkit DLLs move to `bin/x64`). |
| C compiler + build tool | any | Used only if FFTW is not found as a system package, because CMake then builds FFTW 3.3.11 from the upstream tarball. |

At least one backend must be enabled. `-DPHOENIX_BACKEND_CUDA=OFF
-DPHOENIX_BACKEND_VULKAN=ON` builds a Vulkan-only binary and never enables the
CUDA language, so no toolkit is needed at all.

## Fetched at configure time

These are downloaded with `FetchContent` and built as part of the tree — do not
install them separately, and do not expect a system copy to be used:

| Dependency | Version | Notes |
| --- | --- | --- |
| Slang (`slangc`) | `v2026.14.1` | Full clone (not shallow); dominates a cold configure. Ships in the release bundle, and its path is baked into the binary as `PHOENIX_SLANGC`. |
| SFML | 3.1.0 | Only with `-DSFML=ON`. |
| Dear ImGui / ImGui-SFML / ImPlot / ImPlot3D / ImSpinner / ImNodeFlow / nativefiledialog | pinned tags | GUI only. |
| nlohmann/json | v3.12.0 | Manifests, projects, benchmark export. |
| Vulkan-Headers, volk, VulkanMemoryAllocator(-Hpp) | `vulkan-sdk-1.4.328.1`, `v3.4.0` | Headers and loader only — **no Vulkan SDK installation is required to build**. |
| VkFFT, glslang | `v1.3.4`, `vulkan-sdk-1.4.328.1` | Vulkan FFT plans and SPIR-V generation. |
| miniz | 2.1.0 | `.phoenix` project archives. |
| FFTW | 3.3.11 | Only when no system FFTW is found. |

## Platform packages for the GUI

`-DSFML=ON` compiles the SFML/ImGui front end, which on Linux needs the X11, GL
and audio development packages:

```bash
sudo apt-get install -y build-essential cmake pkg-config \
  libx11-dev libxrandr-dev libxi-dev libxcursor-dev libxext-dev \
  libudev-dev libfreetype-dev libharfbuzz-dev libgl-dev libgtk-3-dev
```

`libopenal-dev` is needed as well if OpenAL is not already present. A headless
build (`-DSFML=OFF`) needs none of these.

## Python

Only `pyphoenix` needs Python: ≥ 3.9, with `setuptools ≥ 68` and `numpy ≥ 1.23`.
Python is not used by the build. See [pyphoenix](/interfaces/pyphoenix.md).

## Runtime requirements

These are needed to *run* a built or downloaded binary, not to build it:

- **CUDA variants**: an NVIDIA driver, and the CUDA 12.x runtime libraries.
  They are delay-loaded on Windows, so the program starts without CUDA and
  either reports a clean error or falls back to Vulkan in a `cuda_vulkan` build.
  Point the runtime at the toolkit with `PHOENIX_CUDA` (defaults to `CUDA_PATH`
  on Windows) or by having it on `PATH`.
- **Vulkan variants**: any Vulkan-capable driver (`vulkan-1.dll` /
  `libvulkan.so.1`).
- **Windows**: the Microsoft Visual C++ runtime (`vcruntime140.dll`,
  `msvcp140.dll`, `vcomp140.dll`).
- **Linux**: the distribution's `libstdc++` and `libgomp`.

# Why

The dependency set is pinned in `cmake/` and fetched rather than resolved from
the system so that a build is reproducible and a user does not have to match a
Vulkan SDK or an SFML version by hand. The cost is a large first configure —
mostly the Slang clone — and the benefit is that the same configure line works
on a bare CI runner and on a workstation.

FFTW is the one exception: it is taken from the system when present, because
distributions ship optimised builds (and codelets for the local CPU), and the
upstream tarball is only a fallback.

# Examples

Minimal CUDA build, no GUI, all CUDA architectures:

```bash
cmake -B build -S . -DBUILD_ARCH=gpu -DSFML=OFF -DARCH=all
cmake --build build -j8 --config Release
```

Vulkan only, no NVIDIA toolkit anywhere:

```bash
cmake -B build_vk -S . -DBUILD_ARCH=gpu -DPHOENIX_BACKEND_CUDA=OFF \
  -DPHOENIX_BACKEND_VULKAN=ON -DARCH=none
cmake --build build_vk -j8 --config Release
```

Both backends plus the GUI, with tests:

```bash
cmake -B build_full -S . -DBUILD_ARCH=gpu -DSFML=ON -DSFML_STATIC=ON \
  -DPHOENIX_BACKEND_VULKAN=ON -DENABLE_TESTS=ON -DARCH=all
```
