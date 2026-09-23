# PHOENIX runtime requirements

This bundle contains the PHOENIX executable and the Slang compiler it uses to
JIT-compile its kernels at runtime. Everything is meant to be extracted into a
single folder:

```
PHOENIX_GUI_<backends>[.exe]
slangc[.exe]
slang-compiler.dll          (Windows)  /  lib/libslang-compiler.so*   (Linux)
slang-glslang*.dll          (Windows)  /  lib/libslang-glslang*.so    (Linux)
```

On Linux keep the `bin/` + `lib/` layout; `slangc` finds its libraries through
the layout it was built with.

PHOENIX looks for `slangc` in this order: next to the executable (or in a `bin/`
subfolder beside it) → `PHOENIX_SLANGC` → `PATH`. The bundled copy is found first,
so no setup is needed.

## Required on the machine

- **GPU driver**
  - `cuda` and `cuda_vulkan` builds: an NVIDIA driver (provides `nvcuda.dll` /
    `libcuda.so`).
  - `vulkan` builds: any Vulkan-capable driver (provides `vulkan-1.dll` /
    `libvulkan.so.1`).
- **CUDA toolkit 12.x** for `cuda` / `cuda_vulkan` builds. The runtime libraries
  are delay-loaded on Windows, so the program starts without CUDA and reports a
  clear error — or, in a `cuda_vulkan` build, falls back to Vulkan. Provide the
  toolkit either
  - by having its `bin`/`lib64` on `PATH`, or
  - by setting `PHOENIX_CUDA` (or `CUDA_PATH` on Windows) to the toolkit root.
- **Windows:** the Microsoft Visual C++ runtime (`vcruntime140.dll`,
  `msvcp140.dll`, `vcomp140.dll`), as with any MSVC-built application.
- **Linux:** the C++ runtime from the distribution (`libstdc++`, `libgomp`).

## Choosing a build

| File | Needs |
|---|---|
| `..._cuda_vulkan` | NVIDIA driver + CUDA toolkit (falls back to Vulkan without CUDA) |
| `..._cuda` | NVIDIA driver + CUDA toolkit |
| `..._vulkan` | any Vulkan driver (no CUDA at all) |
