---
type: Guide
title: Container
description: The two container lanes built from the repository Dockerfile, which device each host can reach, and how to run the solver directly or through pyphoenix.
resource: Dockerfile
tags: [container, docker, vulkan, cuda, pyphoenix]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-19T00:00:00Z }
---

# What

One `Dockerfile` in the repository root builds two images. Both carry the solver
and the Slang toolchain it JIT-compiles kernels with, and neither needs a
compiler at run time. The image entrypoint is the executable itself, so
`docker run <image> <args>` forwards `<args>` to PHOENIX unchanged.

| Target | Executable inside | Size | Runtime base |
| --- | --- | --- | --- |
| `runtime-vulkan` | `PHOENIX_GUI_vulkan` | 807 MB | `ubuntu:24.04` |
| `runtime-cuda` | `PHOENIX_GUI_cuda_vulkan` | 4.6 GB | `nvidia/cuda:13.3.0-runtime` |

The CUDA lane carries both backends in one executable and falls back to Vulkan
when no CUDA device answers; the Vulkan lane links no CUDA library at all.
`pyphoenix` can drive either image, which is how a machine without a local
executable still runs the solver.

# How

## Build

```bash
docker build --target runtime-vulkan -t phoenix:vulkan .
docker build --target runtime-cuda   -t phoenix:cuda .
```

Both targets share one build stage on `nvidia/cuda:13.3.0-devel-ubuntu24.04`, so
the two executables come from the same compiler, the same pinned FetchContent
revisions and the same Slang tag; only the backend configuration differs. The
`build` stage also downloads one file, the Slang SPIR-V back end (see below), so
a build needs network access to the GitHub release.

| Build argument | Default | Effect |
| --- | --- | --- |
| `CUDA_VERSION` | `13.3.0` | CUDA image tag for the build stage and the CUDA runtime stage |
| `CUDA_ARCHS` | `75;80;86;89;90;100;120` | Fat-binary architectures. CUDA 13 dropped Maxwell, Pascal and Volta, so `all` fails |
| `BUILD_JOBS` | `4` | Parallel compile jobs; Docker Desktop's VM runs out of memory above this |

## Inside the image

`/opt/phoenix/bin` holds the executable and `slangc`; `/opt/phoenix/lib` holds
`libslang-compiler`, `libslang-glsl-module` and `libslang-glslang-<version>.so`.
That last file is the SPIR-V back end and is not produced by the source build:
`cmake/dsl.cmake` pins `SLANG_ENABLE_SLANG_GLSLANG` to `OFF`, because Slang's
vendored glslang defines the same CMake targets as the glslang that
`cmake/vulkan.cmake` fetches for VkFFT. Without the module every Vulkan run dies
with `failed to load downstream compiler 'spirv-opt'`, so the image takes that
single file from the official Slang release matching `SLANG_GIT_TAG`.

`WORKDIR` is `/work`, and `PATH` includes `/opt/phoenix/bin`. The runtime layers
add only shared libraries:

- both lanes: the C++ runtime, OpenMP, X11/GL, GTK3 (the file dialogs of
  `nativefiledialog-extended`) and `libvulkan1` with Mesa's ICDs. Mesa also
  provides lavapipe, a software Vulkan device, so a machine without a GPU still
  runs the solver.
- CUDA lane additionally: `cuda-cudart-dev-<major-minor>`, because NVRTC is
  handed `<toolkit>/include` and the runtime rejects a toolkit root without one,
  and `cuda-nvdisasm-<major-minor>` for `--jit debug asm`. `libnvrtc.so.13` and
  `libcufft.so.12` are already part of the CUDA runtime base, and `cudart` is
  linked statically into the executable.

## Which device a host reaches

`--list-devices json` starts the binary, prints the devices of the selected
backend and exits without compiling a kernel; it is the cheapest probe and the
one `pyphoenix` uses.

| Host | `runtime-vulkan` | `runtime-cuda` |
| --- | --- | --- |
| Linux, NVIDIA | GPU (`--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all`) | GPU |
| Linux, AMD/Intel | GPU (`--device /dev/dri`) | not usable: the executable links `libcuda.so.1` |
| Windows, Docker Desktop, NVIDIA | lavapipe only | GPU (`--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all`) |
| Windows, Docker Desktop, AMD/Intel | lavapipe only | not usable |
| macOS | lavapipe only | not usable |
| no GPU | lavapipe | not usable |

The Windows row is a property of Docker Desktop: it injects the NVIDIA compute
stack (libcuda, NVML, NVENC) into Linux containers but no Vulkan ICD, and its VM
has no `/usr/share/vulkan/icd.d` to mount. A container there can therefore use
the GPU for CUDA and only software rendering for Vulkan.

## Running

```bash
docker run --rm phoenix:vulkan --help
docker run --rm phoenix:vulkan --list-devices json

mkdir -p out
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v "$PWD/out:/work/out" phoenix:cuda -headless --backend cuda \
  --system gpscalar --N 256 256 --L 40 40 --time 100 --process output mat,scalar every 5ps \
  --path /work/out
```

`--path` has to point inside a mounted directory, otherwise the results vanish
with the container. PHOENIX caches JIT-compiled kernels under
`~/.cache/phoenix`; mount that to `/root/.cache/phoenix` to reuse them across
runs, as `pyphoenix` does.

A window needs a display server, so the GUI is only practical on a Linux host:

```bash
xhost +local:docker
docker run --rm --gpus all -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
  phoenix:cuda --backend cuda
```

Everywhere else `-headless` is the supported mode.

## Through pyphoenix

`px.run(..., runtime="auto", image=None, pull=False)` picks a launcher: a local
executable always wins, and the container is used when none is found or when
`runtime="docker"` asks for it. `PHOENIX_RUNTIME`, `PHOENIX_IMAGE`,
`PHOENIX_IMAGE_REPOSITORY` and `PHOENIX_IMAGE_TAG` override the same choices.

| Lane | Default reference | Tag shape |
| --- | --- | --- |
| vulkan | `ghcr.io/davidsteinmeyer/phoenix_new:latest-vulkan` | `<version>-vulkan` |
| cuda | `ghcr.io/davidsteinmeyer/phoenix_new:latest-cuda13.3` | `<version>-cuda13.3` |

```bash
python -m pyphoenix doctor                       # native executable, docker, lanes, effective choice
python -m pyphoenix images pull                  # pull the slim lane
python -m pyphoenix images pull --variant cuda   # pull the CUDA lane
python -m pyphoenix --runtime docker --image phoenix:vulkan \
  --system gpscalar --N 256 256 --time 10 --path out
```

The workspace (`path=...` or `--path`) is bind-mounted and becomes the
container's working directory: on POSIX hosts at its own absolute path, so no
argument is rewritten, and on Windows at `/work`, with `--path` rewritten to
match. Any other absolute Windows path is rejected instead of being silently
mounted at the wrong place. `pyphoenix.json` in the output directory records
`runtime`, `image` and `image_digest` next to the argv.
[pyphoenix](/interfaces/pyphoenix.md) documents the whole surface; batch mode
(`px.run_batch`) drives a local executable only.

## Publishing

`.github/workflows/containers.yml` builds both lanes in one job on a version tag
or on manual dispatch, pushes them to the GitHub Container Registry and smoke
tests them by running a simulation inside the image. Hosted runners have no GPU,
so the smoke test exercises lavapipe; the CUDA lane is verified through its
bundle and a `slangc -target spirv` compile, because its executable cannot start
without an NVIDIA driver. The job prunes the runner's disk first: the CUDA base
plus a build tree does not fit in the default free space.

# Why

Two lanes instead of one, because the requirements differ at both ends. A Vulkan
build needs no CUDA toolkit, so its image stays under a gigabyte and starts on
any host with a driver; a CUDA build links `libcuda.so.1` and `libnvrtc.so.13` at
load time and is the only way to use a GPU under Docker Desktop on Windows. Two
targets of one Dockerfile keep the toolchain identical while allowing two bases.

The SPIR-V back end is taken from the Slang release rather than built, because
building it collides with the glslang that VkFFT already needs; the alternative
is a build-system change that would have to give both consumers one glslang.

Headless is the default for containers because a GUI run needs an X or Wayland
display, and a container has none. A window over X11 forwarding works on a Linux
host, but every GL call crosses the X protocol, which makes it unusable for
interactive work at simulation resolution.

The host workspace keeps its own absolute path on POSIX hosts so that relative
and absolute arguments behave exactly as they do outside the container. Windows
cannot do that, because `D:\...` does not exist inside a Linux container; a fixed
mount point plus a single rewritten `--path` keeps that case predictable.

# Examples

Build both lanes, then run the same problem on a GPU and on the software device:

```bash
docker build --target runtime-vulkan -t phoenix:vulkan .
docker build --target runtime-cuda -t phoenix:cuda .

docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v "$PWD/out:/work/out" phoenix:cuda -headless --backend cuda \
  --system gpscalar --N 256 256 --L 40 40 --time 20 --path /work/out

docker run --rm -v "$PWD/out-software:/work/out" phoenix:vulkan -headless \
  --system gpscalar --N 256 256 --L 40 40 --time 20 --path /work/out
```

On the reference machine the CUDA lane reported `618 ps/s` where the software
device reported `4.9 ps/s` for the same 256x256 grid, which is the difference the
two lanes exist to express.

```bash
python -m pyphoenix doctor
python -c "import pyphoenix as px; print(px.probe('phoenix:cuda').describe())"
# phoenix:cuda: NVIDIA GeForce RTX 3070 Ti [cuda]
```

The files the run leaves in the mounted folder are described in
[output files](/usage/output-files.md).
