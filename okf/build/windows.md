---
type: Guide
title: Building on Windows
description: Configure and build PHOENIX on Windows with Visual Studio 2022 and the CUDA toolkit.
resource: .github/workflows/binaries.yml
tags: [build, windows, msvc, cuda]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

How to produce `bin\PHOENIX.exe` and, with `-DSFML=ON`, `bin\PHOENIX_GUI.exe` on
Windows. The release binaries are built with the Visual Studio 2022 generator and
CUDA 12.8, and that combination is the one to copy.

# How

## 1. Toolchain

Install, in this order:

1. **Visual Studio 2022** (Community or Build Tools) with the *Desktop
   development with C++* workload. Keep the default installation path.
2. **CMake ≥ 3.25**, on `PATH`.
3. **CUDA toolkit 12.x** for the CUDA backend. Keep the default installation
   path, and match the toolkit to the compiler — see the versions below.
4. **The Microsoft Visual C++ runtime** on any machine that only *runs* a
   downloaded binary.

If you use the Visual Studio generator you do not need `cl.exe` on `PATH`; the
generator supplies the toolset. If you use Ninja or another single-config
generator, both `cl.exe` and `nvcc.exe` must be on `PATH` (launch the build from
a *Developer PowerShell for VS 2022*).

Known-good pairs: VS 2022 17.9.2 with CUDA 12.4, and VS 2022 (MSVC 19.44) with
CUDA 12.8 or 13.3. A newer VS against an older CUDA produces syntax and missing
header errors in the CUDA headers; update or downgrade one side, then fix `PATH`.

## 2. Configure

The release workflow's Windows configure line, both backends and the GUI:

```powershell
cmake -B build -S . `
  -DBUILD_ARCH=gpu `
  -DSFML=ON -DSFML_STATIC=ON -DSFML_BUILD_NETWORK=OFF -DSFML_BUILD_AUDIO=OFF `
  -DPHOENIX_BACKEND_CUDA=ON -DPHOENIX_BACKEND_VULKAN=ON `
  -DPHOENIX_EXE_SUFFIX="_cuda_vulkan" `
  -G "Visual Studio 17 2022" -T cuda=12.8 `
  "-DARCH=86;89;90;100;120" `
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 `
  -DCMAKE_CONFIGURATION_TYPES=Release
```

Notes on the arguments:

- `-T cuda=12.8` selects the toolkit when several are installed. It is also the
  only way to pick a toolkit other than the first on `PATH` reliably; drop it if
  you want CMake's `nvcc` discovery.
- `-DARCH=...` takes a semicolon-separated list under the VS generator; quote it
  so PowerShell does not split it.
- `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` is needed because some fetched
  dependencies still declare a pre-3.5 minimum.
- `-DCMAKE_CONFIGURATION_TYPES=Release` keeps the generated solution to one
  configuration instead of four.

A headless CUDA build for your own machine is much shorter:

```powershell
cmake -B build -S . -DBUILD_ARCH=gpu -DSFML=OFF -DARCH=86 -G "Visual Studio 17 2022" -T cuda=12.8
```

## 3. Build

```powershell
cmake --build build --config Release --parallel 4
```

`--config Release` is mandatory with the VS generator: without it the build
produces Debug binaries. The GUI variant links SFML statically with
`-DSFML_STATIC=ON`, so no SFML DLLs have to be copied; with a shared SFML the
build copies them next to the executable.

## 4. Verify and run

```powershell
.\bin\PHOENIX.exe --help
.\bin\PHOENIX.exe --list-devices
```

```powershell
.\bin\PHOENIX.exe --system gpscalar gamma_c 0.15 `
  --envelope initial_state 0.1 add width 70 70 type gauss `
  --envelope pump 100 add width 4.5 4.5 type gauss+ring `
  --N 400 400 --L 40 40 --boundary zero --time 1000 `
  --process output mat,scalar every 5ps --path output
```

## Notes specific to MSVC

- Release builds are configured with `/Od` on the host side and `-O0` for CUDA
  (see `cmake/options.cmake`). The physics runs in JIT-compiled device code, so
  this is intentional; it does mean the host-side C++ is not optimised.
- The CUDA runtime DLLs (`cufft64_*.dll`, `nvrtc64_*.dll`, `nvcuda.dll`) are
  delay-loaded. A binary built with the CUDA backend therefore starts on a
  machine without a driver or toolkit and either reports a clear error or, in a
  `cuda_vulkan` build, falls back to Vulkan.
- CUDA 13 moved its DLLs to `<toolkit>\bin\x64`; the build resolves both layouts
  and bakes the toolkit root into the binary, so a second toolkit on `PATH` does
  not redirect it.

# Why

The toolkit is baked in at configure time (toolkit root, DLL names) rather than
looked up at run time from `CUDA_PATH`, because a machine with several toolkits
would otherwise load the DLLs of whichever one happens to be first on `PATH` —
a mismatch that surfaces as an NVRTC compile failure deep into a run.

# Examples

Installing the CUDA toolkit for an existing VS 2022, then building only what you
need:

```powershell
# VS 2022 17.9 + CUDA 12.4, headless, no Vulkan
cmake -B build -S . -DBUILD_ARCH=gpu -DSFML=OFF -DARCH=86 `
  -G "Visual Studio 17 2022" -T cuda=12.4
cmake --build build --config Release --parallel 8
```

The older instructions that drive a `Makefile` with `TETM=`, `SFML_PATH=`,
`FP32=` or `CPU=` no longer describe a working build: those flags belong to a
previous build system, and the root `Makefile` knows nothing about the generated
system headers or the JIT toolchain. Use CMake.
