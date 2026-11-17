# syntax=docker/dockerfile:1
#
# PHOENIX container images -- one Dockerfile, two targets.
#
#   docker build --target runtime-vulkan -t phoenix:vulkan .
#   docker build --target runtime-cuda   -t phoenix:cuda .
#
# Both executables are produced in the SAME build environment (the CUDA devel
# image, same compilers, same pinned FetchContent versions, same Slang release),
# mirroring what .github/workflows/binaries.yml does for the release archives:
#
#   runtime-vulkan : PHOENIX_GUI_vulkan       no CUDA toolkit needed at run time
#   runtime-cuda   : PHOENIX_GUI_cuda_vulkan  CUDA or Vulkan, chosen at run time
#
# Device access at run time:
#   NVIDIA        docker run --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all ...
#   AMD / Intel   docker run --device /dev/dri ...
#   none          lavapipe inside the image answers (software, slow, correct)
#
# On Windows/Docker Desktop the NVIDIA compute stack is injected into Linux
# containers but no Vulkan ICD is, so there a container gets CUDA -- and only
# lavapipe for the Vulkan backend. Linux hosts get both.

ARG CUDA_VERSION=13.3.0
# CUDA 13 dropped Maxwell/Pascal/Volta: sm_75 is the floor, so `all` (which
# includes 60/61/70) makes the build fail. Quote it - `;` is a shell separator.
ARG CUDA_ARCHS=75;80;86;89;90;100;120

# ---------------------------------------------------------------------------
# Shared build environment. Both executables come out of this one layer chain,
# so the two images cannot drift apart in compiler, flags or Slang version.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake pkg-config git ca-certificates python3 \
        libx11-dev libxrandr-dev libxi-dev libxcursor-dev libxext-dev \
        libudev-dev libfreetype-dev libharfbuzz-dev libgl-dev \
        libgtk-3-dev \
    && rm -rf /var/lib/apt/lists/*
# ^ libgtk-3-dev is not optional: nativefiledialog-extended (the GUI's file
#   dialogs) hard-requires gtk+-3.0 through pkg-config on Linux.
#   libfftw3-dev is deliberately absent - cmake/fftw.cmake has no FindFFTW
#   module, so FFTW is always compiled from the release tarball, statically.

WORKDIR /src
COPY . .

# The from-source Slang build cannot ship the SPIR-V back end: slangc needs the
# `slang-glslang` module, and cmake/dsl.cmake pins SLANG_ENABLE_SLANG_GLSLANG to
# OFF because Slang's vendored glslang defines the same CMake targets as the
# glslang cmake/vulkan.cmake fetches for VkFFT. Without the module every Vulkan
# run dies at the first kernel with
#   error[E00100]: failed to load downstream compiler 'spirv-opt'
# So take exactly that module from the official release of the SAME tag the
# source build used (SLANG_GIT_TAG in cmake/dsl.cmake) and hand it to
# cmake/package.cmake, which installs it beside the other Slang libraries.
# .github/workflows/binaries.yml performs the identical step for the archives.
RUN set -eux; \
    tag="$(sed -n 's/^set(SLANG_GIT_TAG[[:space:]]*"\(v[0-9][0-9.]*\)".*/\1/p' cmake/dsl.cmake | head -n 1)"; \
    test -n "${tag}"; \
    version="${tag#v}"; \
    mkdir -p build-aux; \
    python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
        "https://github.com/shader-slang/slang/releases/download/${tag}/slang-${version}-linux-x86_64.tar.gz" \
        build-aux/slang-release.tar.gz; \
    tar -xf build-aux/slang-release.tar.gz -C build-aux "lib/libslang-glslang-${version}.so"; \
    rm -f build-aux/slang-release.tar.gz

# Docker Desktop's VM OOMs with more parallel jobs than this; raise it explicitly
# when building on a machine with headroom (--build-arg BUILD_JOBS=8).
ARG BUILD_JOBS=4

# ---------------------------------------------------------------------------
# Vulkan-only executable: no CUDA language enabled, so the binary needs no
# CUDA toolkit at run time. This is what the slim image ships.
# ---------------------------------------------------------------------------
FROM build AS build-vulkan
RUN --mount=type=cache,target=/src/build-vulkan \
    set -eux; \
    module="$(ls build-aux/lib/libslang-glslang-*.so)"; \
    cmake -B build-vulkan -S . \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_ARCH=gpu \
        -DPHOENIX_BACKEND_CUDA=OFF \
        -DPHOENIX_BACKEND_VULKAN=ON \
        -DSFML=ON -DSFML_STATIC=ON \
        -DSFML_BUILD_NETWORK=OFF -DSFML_BUILD_AUDIO=OFF \
        -DPHOENIX_EXE_SUFFIX=_vulkan \
        -DPHOENIX_SLANG_GLSLANG_MODULE="${module}" \
    && cmake --build build-vulkan --parallel "${BUILD_JOBS}" \
    && cmake --install build-vulkan --prefix /opt/phoenix --component phoenix_bundle

# ---------------------------------------------------------------------------
# CUDA + Vulkan executable: picks the backend at run time and falls back to
# Vulkan when no CUDA runtime is loadable. This is what the fat image ships.
# ---------------------------------------------------------------------------
FROM build AS build-cuda
ARG CUDA_ARCHS
RUN --mount=type=cache,target=/src/build-cuda \
    set -eux; \
    module="$(ls build-aux/lib/libslang-glslang-*.so)"; \
    cmake -B build-cuda -S . \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_ARCH=gpu \
        -DPHOENIX_BACKEND_CUDA=ON \
        -DPHOENIX_BACKEND_VULKAN=ON \
        -DSFML=ON -DSFML_STATIC=ON \
        -DSFML_BUILD_NETWORK=OFF -DSFML_BUILD_AUDIO=OFF \
        -DPHOENIX_EXE_SUFFIX=_cuda_vulkan \
        "-DARCH=${CUDA_ARCHS}" \
        -DPHOENIX_SLANG_GLSLANG_MODULE="${module}" \
    && cmake --build build-cuda --parallel "${BUILD_JOBS}" \
    && cmake --install build-cuda --prefix /opt/phoenix --component phoenix_bundle

# ---------------------------------------------------------------------------
# runtime-vulkan: ~0.8 GB. The bundle plus the measured minimum of system
# libraries; no CUDA, no compiler, no headers.
# ---------------------------------------------------------------------------
FROM ubuntu:24.04 AS runtime-vulkan
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        libstdc++6 libgomp1 libgl1 \
        libx11-6 libxrandr2 libxi6 libxcursor1 \
        libgtk-3-0t64 \
        libvulkan1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*
# ^ Measured, not guessed: `ldd` on every binary in the bundle inside a bare
#   ubuntu:24.04 reports exactly libGL, libX11, libXrandr, libXi, libXcursor,
#   libgtk-3, libgdk-3, libglib, libgobject and libgomp as missing; everything
#   the Slang tools need is already in the base image.
#   - GTK3 (libgtk-3-0t64 is its noble name) comes from nativefiledialog.
#   - FFTW is statically linked, so it needs no package.
#   - libvulkan1 is absent from ldd's list because volk opens the loader at run
#     time; mesa-vulkan-drivers supplies lavapipe plus the Intel/AMD ICDs, while
#     NVIDIA users get their ICD injected by the container toolkit.

COPY --from=build-vulkan /opt/phoenix /opt/phoenix

ENV PATH="/opt/phoenix/bin:${PATH}"
WORKDIR /work
ENTRYPOINT ["/opt/phoenix/bin/PHOENIX_GUI_vulkan"]
CMD ["--help"]

# ---------------------------------------------------------------------------
# runtime-cuda: CUDA + Vulkan on the slim `-runtime` base.
#
# The JIT needs no compiler at run time, but it does need what `-runtime` omits:
#   * the CUDA device headers (NVRTC is handed <root>/include as -I), and
#     `toolkitRoot()` refuses a root without an include/ directory;
#   * nvdisasm, which only `--jit debug asm` uses (a warning, not an error,
#     when it is absent) - shipped because it is small.
# libnvrtc.so.13 and libcufft.so.12 are already part of the base image; cudart is
# linked statically into the executable.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04 AS runtime-cuda
ARG CUDA_VERSION
ENV DEBIAN_FRONTEND=noninteractive

# "13.3.0" -> "13-3": NVIDIA's apt packages are suffixed with major-minor.
RUN set -eux; \
    pkg_suffix="$(printf '%s' "${CUDA_VERSION}" | cut -d. -f1,2 | tr . -)"; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        libstdc++6 libgomp1 libgl1 \
        libx11-6 libxrandr2 libxi6 libxcursor1 \
        libgtk-3-0t64 \
        libvulkan1 mesa-vulkan-drivers \
        "cuda-cudart-dev-${pkg_suffix}" \
        "cuda-nvdisasm-${pkg_suffix}"; \
    rm -rf /var/lib/apt/lists/*

COPY --from=build-cuda /opt/phoenix /opt/phoenix

ENV PATH="/opt/phoenix/bin:${PATH}"
WORKDIR /work
ENTRYPOINT ["/opt/phoenix/bin/PHOENIX_GUI_cuda_vulkan"]
CMD ["--help"]
