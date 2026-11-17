# syntax=docker/dockerfile:1
#
# PHOENIX - single, portable, Vulkan-only image.
#
#   docker build -t phoenix:vulkan .
#   docker run --rm phoenix:vulkan --help
#
# Vulkan-only means no CUDA toolkit, no NVIDIA base image and no vendor lock-in:
# the solver JIT-compiles its kernels through Slang and executes them on any
# Vulkan device. Pick the device at run time:
#
#   NVIDIA      docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all ...
#   AMD / Intel docker run --rm --device /dev/dri ...
#   none        Mesa's lavapipe inside this image answers instead (software,
#               slow, but the binary starts and runs - useful for CI and for
#               `--help`)
#
# The image is built in two stages so the runtime layer carries no compiler,
# no headers and no FetchContent trees.

# ---------------------------------------------------------------------------
# Build stage: toolchain + the Slang compiler that JIT-compiles the kernels.
# ---------------------------------------------------------------------------
FROM ubuntu:24.04 AS build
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
#   module, so FFTW is always compiled from the release tarball and linked
#   statically.

WORKDIR /src
COPY . .

# Docker Desktop's VM OOMs with more parallel nvcc/gcc jobs than this; raise it
# explicitly when building on a machine with headroom.
ARG BUILD_JOBS=4

# The from-source Slang build cannot ship the SPIR-V back end: slangc needs the
# `slang-glslang` module, and cmake/dsl.cmake pins SLANG_ENABLE_SLANG_GLSLANG to
# OFF because Slang's vendored glslang defines the same CMake targets as the
# glslang cmake/vulkan.cmake fetches for VkFFT. Without the module every Vulkan
# run dies at the first kernel with
#   error[E00100]: failed to load downstream compiler 'spirv-opt'
# so take exactly that module from the official release of the SAME tag the
# source build used (SLANG_GIT_TAG in cmake/dsl.cmake) and hand it to
# cmake/package.cmake, which installs it beside the other Slang libraries.
# .github/workflows/binaries.yml does the identical thing for the release
# archives, so container and CI bundles stay in lockstep.
#
# The cache mount keeps FetchContent (Slang alone is a full clone), FFTW and the
# object files across builds, so a rebuild only recompiles what changed.
RUN --mount=type=cache,target=/src/build \
    set -eux; \
    tag="$(sed -n 's/^set(SLANG_GIT_TAG[[:space:]]*"\(v[0-9][0-9.]*\)".*/\1/p' cmake/dsl.cmake | head -n 1)"; \
    test -n "${tag}"; \
    version="${tag#v}"; \
    mkdir -p build-aux; \
    python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
        "https://github.com/shader-slang/slang/releases/download/${tag}/slang-${version}-linux-x86_64.tar.gz" \
        build-aux/slang-release.tar.gz; \
    tar -xf build-aux/slang-release.tar.gz -C build-aux "lib/libslang-glslang-${version}.so"; \
    rm -f build-aux/slang-release.tar.gz; \
    cmake -B build -S . \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_ARCH=gpu \
        -DPHOENIX_BACKEND_CUDA=OFF \
        -DPHOENIX_BACKEND_VULKAN=ON \
        -DSFML=ON -DSFML_STATIC=ON \
        -DSFML_BUILD_NETWORK=OFF -DSFML_BUILD_AUDIO=OFF \
        -DPHOENIX_SLANG_GLSLANG_MODULE="build-aux/lib/libslang-glslang-${version}.so" \
    && cmake --build build --parallel "${BUILD_JOBS}" \
    && cmake --install build --prefix /opt/phoenix --component phoenix_bundle

# ---------------------------------------------------------------------------
# Runtime stage: the bundle plus exactly the shared libraries it links against.
# ---------------------------------------------------------------------------
FROM ubuntu:24.04 AS runtime
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        libstdc++6 libgomp1 libgl1 \
        libx11-6 libxrandr2 libxi6 libxcursor1 \
        libgtk-3-0t64 \
        libvulkan1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*
# ^ This is the measured minimum, not a guess: `ldd` on every binary in the
#   bundle inside a bare ubuntu:24.04 reports exactly libGL, libX11, libXrandr,
#   libXi, libXcursor, libgtk-3, libgdk-3, libglib, libgobject and libgomp as
#   missing; everything the Slang tools need is already in the base image.
#   - GTK3 (libgtk-3-0t64 is its noble package name) comes from
#     nativefiledialog-extended's file dialogs and pulls glib/gdk/pango itself.
#   - FFTW is statically linked, so it needs no package.
#   - libvulkan1 is NOT in ldd's list because volk opens the loader at run time.
#   - mesa-vulkan-drivers provides lavapipe (software Vulkan) plus the Intel/AMD
#     ICDs; NVIDIA users get their ICD injected by the container toolkit.

COPY --from=build /opt/phoenix /opt/phoenix

ENV PATH="/opt/phoenix/bin:${PATH}"
WORKDIR /work

ENTRYPOINT ["/opt/phoenix/bin/PHOENIX_GUI"]
CMD ["--help"]
