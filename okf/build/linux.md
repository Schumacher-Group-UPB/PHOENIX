---
type: Guide
title: Building on Linux
description: Configure and build PHOENIX on Linux with CMake, for the CUDA backend, the Vulkan backend, or both.
resource: .github/workflows/binaries.yml
tags: [build, linux, cuda, vulkan]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

How to produce `bin/PHOENIX` and, if you want the GUI, `bin/PHOENIX_GUI` on
Linux. This is the recommended route for source builds: it is the one the
release workflow uses, and CUDA on Linux needs no compiler gymnastics beyond
having `nvcc` on the path.

# How

## 1. Toolchain

Install a C++20 compiler, CMake ≥ 3.25 and the platform headers:

```bash
sudo apt-get install -y build-essential cmake pkg-config \
  libx11-dev libxrandr-dev libxi-dev libxcursor-dev libxext-dev \
  libudev-dev libfreetype-dev libharfbuzz-dev libgl-dev libgtk-3-dev
```

For the CUDA backend, install the NVIDIA driver and a CUDA 12.x toolkit from
NVIDIA's repository (a `cuda-keyring` package plus `cuda-toolkit`), then put
`nvcc` on the path:

```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

Do not install the distribution's `nvidia-cuda-toolkit` package: it replaces
`nvidia-open`, which the desktop needs for rendering.

Nothing else has to be installed: SFML, ImGui, Slang, Vulkan-Headers, VkFFT,
glslang, nlohmann/json and miniz are fetched during configure, and FFTW is built
from the upstream tarball if the distribution does not ship it. See
[prerequisites](/build/prerequisites.md).

## 2. Configure and build

Headless CUDA build, all CUDA architectures:

```bash
cmake -B build -S . -DBUILD_ARCH=gpu -DSFML=OFF -DARCH=all -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8 --config Release
```

This produces `bin/PHOENIX`. The release workflow uses the same shape with the
GUI and both backends — this is the exact configure line it runs:

```bash
cmake -B build -S . \
  -DBUILD_ARCH=gpu \
  -DSFML=ON -DSFML_STATIC=ON -DSFML_BUILD_NETWORK=OFF -DSFML_BUILD_AUDIO=OFF \
  -DPHOENIX_BACKEND_CUDA=ON -DPHOENIX_BACKEND_VULKAN=ON \
  -DPHOENIX_EXE_SUFFIX="_cuda_vulkan" \
  -DCMAKE_BUILD_TYPE=Release -DARCH=all
cmake --build build --config Release --parallel 4
```

Without an NVIDIA toolkit, build the Vulkan backend alone; CUDA is then never
enabled as a language:

```bash
cmake -B build_vk -S . -DBUILD_ARCH=gpu -DPHOENIX_BACKEND_CUDA=OFF \
  -DPHOENIX_BACKEND_VULKAN=ON -DSFML=OFF -DARCH=none -DCMAKE_BUILD_TYPE=Release
cmake --build build_vk -j8 --config Release
```

`-DARCH=none` is correct here: with no CUDA there are no architectures to
compile for, and the Vulkan kernels are JIT compiled for the actual device.

## 3. Verify and run

```bash
./bin/PHOENIX --help
./bin/PHOENIX --list-devices
```

Then a first run, from the repository root or from `bin/`:

```bash
./bin/PHOENIX --system gpscalar gamma_c 0.15 \
  --envelope initial_state 0.1 add width 70 70 type gauss \
  --envelope pump 100 add width 4.5 4.5 type gauss+ring \
  --N 400 400 --L 40 40 --boundary zero --time 1000 \
  --process output mat,scalar every 5ps --path output
```

`--system`, `--time` and `--output` are described in
[the command line](/usage/cli.md); the files this writes are described in
[output files](/usage/output-files.md).

## Installing the tree

```bash
cmake --install build --prefix stage --component phoenix_bundle
```

`stage/` then holds `bin/PHOENIX_GUI_cuda_vulkan`, `bin/slangc`, the Slang
libraries under `lib/`, and `REQUIREMENTS.md` — the same layout as a release
archive.

# Why

The kernel JIT needs `slangc` at run time, so the build tree keeps the fetched
Slang binaries and the executable records their path at compile time
(`PHOENIX_SLANGC`). That is why an installed tree carries `slangc` and its
libraries beside the executable instead of assuming a system install.

`ARCH=all` costs configure and build time and produces a much larger binary; it
is worth it only for a binary you hand to other people. For your own machine,
`-DARCH=<your SM>` or the default `-DARCH=none` is faster to build and starts
just as fast.

# Examples

Iterating on a kernel: build once headless, then edit the `.system` file and
re-run — no rebuild is involved.

```bash
cmake -B build -S . -DBUILD_ARCH=gpu -DSFML=OFF -DARCH=none -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
./bin/PHOENIX --system ./my.system --jit debug kernels --N 64 64 --L 20 20 --time 1 --path out
```

Note that the root `Makefile` is not a supported build path any more: it
compiles the sources directly and knows nothing about the generated system
headers, the JIT toolchain or the backend selection. Use CMake.
