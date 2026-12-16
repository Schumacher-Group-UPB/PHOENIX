# Build

Pick one route and follow it end to end. All three deliver the same program: one
executable that selects its compute backend, precision and GUI mode per run.

| Route | What you get | Needs | Page |
| --- | --- | --- | --- |
| Container | Two images from one Dockerfile: a slim Vulkan lane and a CUDA+Vulkan lane, each with the solver and its Slang JIT toolchain. Also the launcher `pyphoenix` falls back to. | Docker Engine/Desktop; a GPU driver for the lane in use | [Container](/build/container.md) |
| Prebuilt binary | A release archive: the executable plus the Slang compiler it JITs with. Extract and run. | A GPU driver plus, for the CUDA variants, the CUDA 12.x toolkit | [Prebuilt binaries](/build/binaries.md) |
| Source | Your own build of `PHOENIX` and/or `PHOENIX_GUI`, with the backend combination and CUDA architectures you choose. | A C++20 compiler, CMake ≥ 3.25, OpenMP, and nvcc for the CUDA backend | [Prerequisites](/build/prerequisites.md), then [Linux](/build/linux.md) or [Windows](/build/windows.md) |

The source route is the only one that lets you choose the backend combination:
release archives come as `cuda`, `vulkan` or `cuda_vulkan`, and a source build
can turn either backend off at configure time. Everything else — precision,
device index, GUI or headless — is per run, never per build. The options and
their defaults are listed in [CMake options](/build/cmake-options.md).

## macOS

There is no macOS build page and no macOS target in the build system or in the
release matrix, which covers Windows and Linux only. Building from source needs
either nvcc or a Vulkan driver; neither is available on macOS as a supported
path here. Treat macOS as unsupported rather than as an untested-but-likely
route: the old note that deferred macOS users to the prebuilt binaries cannot be
followed, because no macOS archive is produced.

## Common first build

```bash
cmake -B build -S . -DBUILD_ARCH=gpu -DSFML=OFF -DARCH=all
cmake --build build -j8 --config Release
./bin/PHOENIX --help
```

`cmake --install build --prefix <dir> --component phoenix_bundle` stages the
same self-contained folder the release archives contain.
