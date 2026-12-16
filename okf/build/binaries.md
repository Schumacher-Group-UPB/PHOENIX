---
type: Guide
title: Prebuilt binaries
description: What a release archive contains, how the executables are named, and how to run one.
resource: cmake/packaging/REQUIREMENTS.txt
tags: [install, release, binaries]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

Each release publishes one self-contained archive per platform and backend
combination on the
[releases page](https://github.com/Schumacher-Group-UPB/PHOENIX/releases).
Extract one into a folder and run it: the archive contains the executable and
the Slang compiler PHOENIX uses to JIT-compile its kernels, and nothing else has
to be installed except a GPU driver.

# How

## Archive names

`PHOENIX_GUI_<os>_<variant>.<ext>` plus a `.sha256` file:

| Archive | Backends compiled in | Requires at run time |
| --- | --- | --- |
| `PHOENIX_GUI_windows_cuda.zip` / `PHOENIX_GUI_linux_cuda.tar.gz` | CUDA | NVIDIA driver + CUDA toolkit 12.x |
| `..._vulkan` | Vulkan | any Vulkan-capable driver (no CUDA at all) |
| `..._cuda_vulkan` | CUDA + Vulkan | NVIDIA driver + CUDA toolkit; falls back to Vulkan when CUDA is absent |

The three variants exist so that a machine without an NVIDIA GPU can still run
the solver. Which backend a given binary uses is a **run-time** choice
(`--backend cuda|vulkan`); the variant only decides what is compiled in.

## Executable names

The build composes the executable name from three parts:

```
PHOENIX  +  _GUI (only when SFML=ON)  +  PHOENIX_EXE_SUFFIX
```

Release CI passes `-DPHOENIX_EXE_SUFFIX=_<variant>`, so the archives contain
`PHOENIX_GUI_cuda.exe`, `PHOENIX_GUI_vulkan.exe` and `PHOENIX_GUI_cuda_vulkan.exe`
on Windows, and `bin/PHOENIX_GUI_<variant>` on Linux. The suffix is what lets
all three be extracted into one folder without colliding.

A source build leaves the suffix empty and produces `PHOENIX` (headless) and/or
`PHOENIX_GUI` (GUI). The GUI binary is a superset: `-headless` or `-nosfml`
turns off the window, so one binary covers both.

## Archive contents

Windows â€” flat, because `slangc.exe` loads its DLLs from its own folder:

```
PHOENIX_GUI_<variant>.exe
slangc.exe
slang-compiler.dll
slang-glslang*.dll
REQUIREMENTS.txt
```

Linux â€” `bin/` and `lib/`, so `slangc`'s embedded RUNPATH resolves:

```
bin/PHOENIX_GUI_<variant>
bin/slangc
lib/libslang-compiler.so*
lib/libslang-glslang*.so*
REQUIREMENTS.txt
```

Layout matters: `slangc` is located **next to the executable** (or in a `bin/`
subfolder beside it) first, then through `PHOENIX_SLANGC`, then on `PATH`. The
bundled copy therefore wins without any setup.

## Running

```bash
./bin/PHOENIX_GUI_cuda_vulkan --help
./bin/PHOENIX_GUI_cuda_vulkan --list-devices json
./bin/PHOENIX_GUI_cuda_vulkan -headless --system gpscalar \
  --N 256 256 --L 20 20 --time 100 --process output mat,scalar every 5ps --path results
```

On Windows the same with `.exe`. `-headless` implies `-norender` and a linear
10 % progress log; it does not change what is written to disk.

## Environment

| Variable | Effect |
| --- | --- |
| `PHOENIX_CUDA` | CUDA toolkit root for the CUDA backend. Defaults to `CUDA_PATH` on Windows, then `PATH`. |
| `PHOENIX_SLANGC` | Overrides the location of `slangc`. The bundled copy is found first. |
| `PHOENIX_CACHE_DIR` | JIT PTX cache directory (default `~/.cache/phoenix`); `--jit cache <dir>` overrides it per run. |

## A source build's `bin/`

`RUNTIME_DIR` defaults to `<repo>/bin`. After a full build with
`-DENABLE_TESTS=ON` it looks like:

```
bin/PHOENIX.exe            bin/PHOENIX_GUI.exe        bin/imgui.ini
bin/system/PHOENIX_*_test  bin/dsl/PHOENIX_*_test      bin/solver/PHOENIX_*_test
bin/vulkan/PHOENIX_*_test  bin/print/PHOENIX_print_test.exe
```

Development builds additionally leave timestamped copies
(`PHOENIX_GUI_development_<timestamp>.exe`) so successive builds do not
overwrite each other. See [testing](/testing/index.md) for what the test
executables cover.

To produce the same folder a release ships, install the `phoenix_bundle`
component:

```bash
cmake --install build --prefix stage --component phoenix_bundle
```

# Why

Shipping `slangc` in the archive is what makes a single-file download usable: the
solver does not ship ahead-of-time kernels, it emits Slang and compiles it for
the detected device on first use. Without the compiler the binary starts and
then fails at the first kernel.

The CUDA runtime is delay-loaded and `cudart` is linked statically, which is why
the CUDA variants start on a machine with no driver at all and produce a clear
error (or a Vulkan fallback) instead of a load-time crash. CUDA and Vulkan
themselves are documented prerequisites and are never shipped â€” bundling a
driver would pin the user to an outdated one.

# Examples

Checking which devices a downloaded binary sees:

```bash
PHOENIX_SLANGC=/opt/slang/bin/slangc ./PHOENIX_GUI_cuda --list-devices
```

Running the GUI build headless on a cluster node, with a private output and JIT
cache:

```bash
./PHOENIX_GUI_cuda_vulkan -headless --system gptetm \
  --N 512 512 --L 40 40 --time 1000 --solver DP45 adaptive tol 1e-6 \
  --process output mat every 10ps --path $SCRATCH/run1 --jit cache $SCRATCH/jit
```
