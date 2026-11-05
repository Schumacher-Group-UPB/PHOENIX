![resources/banner.png](resources/banner.png)
---

# Highly optimized Solver for the Nonlinear 2D Schrödinger Equation (GPU or CPU)
[![ScienceDirect](https://img.shields.io/badge/ScienceDirect-Available-green)](https://www.sciencedirect.com/science/article/pii/S0010465525001912) [![Release](https://github.com/Schumacher-Group-UPB/PHOENIX/actions/workflows/release.yml/badge.svg)](https://github.com/Schumacher-Group-UPB/PHOENIX/actions/workflows/release.yml) [![pyphoenix](https://github.com/Schumacher-Group-UPB/PHOENIX/actions/workflows/pyphoenix.yml/badge.svg)](https://github.com/Schumacher-Group-UPB/PHOENIX/actions/workflows/pyphoenix.yml) [![Issues](https://img.shields.io/github/issues/Schumacher-Group-UPB/PHOENIX.svg?maxAge=2592000)](https://github.com/Schumacher-Group-UPB/PHOENIX/issues) 

PHOENIX is a high-performance solver for the nonlinear two-dimensional Schrödinger equation that can operate on CPUs and GPUs (CUDA-accelerated). Originally designed for simulating exciton-polariton condensates, it has a broad range of applications in fields of nonlinear optics and atomic condensates. 

The project comes with a variety of examples, including Jupyter Notebooks and Matlab files, that demonstrate how to use PHOENIX in scientific research. You can explore these examples in the [examples folder](/examples/). 

If you would like to use PHOENIX or if you are missing certain functionalities in the code, please do not hesitate to [open an issue](https://github.com/Schumacher-Group-UPB/PHOENIX/issues/new) on Github.
We'd appreciate your feedback and should you need technical support we would be happy to help. 

If you use PHOENIX in your research, please cite: 
J. Wingenbach, D. Bauch, X. Ma, R. Schade, C. Plessl, and S. Schumacher. [Computer Physics Communications, 315, 109689 (2025)](https://www.sciencedirect.com/science/article/pii/S0010465525001912)

## Table of Contents

1. Quickstart Guide
    - [Docker container](https://github.com/Schumacher-Group-UPB/PHOENIX/blob/master/manual_docker.md)
    - [Prebuilt binaries](https://github.com/Schumacher-Group-UPB/PHOENIX/blob/master/manual_binaries.md)
2. Building PHOENIX from source
    - [Linux (recommended)](https://github.com/Schumacher-Group-UPB/PHOENIX/blob/master/manual_linux.md)
    - [Windows](https://github.com/Schumacher-Group-UPB/PHOENIX/blob/master/manual_windows.md)
    - [MacOS](https://github.com/Schumacher-Group-UPB/PHOENIX/blob/master/manual_mac.md)

3. [Custom Kernel Development](https://github.com/Schumacher-Group-UPB/PHOENIX/blob/master/custom_kernel.md)
4. [Python interface (pyphoenix)](pyphoenix/README.md) — drive runs and evaluate output

---

## Running PHOENIX

The equation is selected with `--system` and its parameters are set inline; spatial/temporal
profiles are configured per declared envelope slot with `--envelope`:

```bash
./bin/PHOENIX --system gpscalar gamma_c 0.15 \
  --envelope initial_state 0.1 add width 70 70 type gauss \
  --envelope pump 100 add width 4.5 4.5 type gauss+ring \
  --N 400 400 --L 40 40 --boundary zero --time 1000 --output mat,scalar every 5ps --path output
```

`--system gpscalar` / `--system gptetm` select the two built-in exciton-polariton systems;
`--system ./my.system` loads a custom system-definition file. Run `./bin/PHOENIX --help` for the
selected system's parameters and the full general syntax. See
[custom_kernel.md](https://github.com/Schumacher-Group-UPB/PHOENIX/blob/master/custom_kernel.md)
for authoring your own system.

`--boundary` takes one spec per axis (`zero`, `periodic`, or `absorber <c>`); a single spec
applies to both axes. The grid convention, the `--output` phases and the
`matrices/<batch>/` file layout are documented once in
[manual_binaries.md](https://github.com/Schumacher-Group-UPB/PHOENIX/blob/master/manual_binaries.md).

---

## Python interface (`pyphoenix`)

The [`pyphoenix`](pyphoenix/README.md) package is a thin launcher around the solver.  It
finds the executable, runs one argument list (or a `--runs` batch), and reads the resulting
NumPy matrices and tracker CSVs.  Launching and reading are separate calls, so a notebook
can re-open finished results after a restart instead of simulating again.  There is no
configuration object or analysis library to maintain alongside PHOENIX.  Install it from
the repository root with `pip install .` (see [`pyphoenix/README.md`](pyphoenix/README.md)
for the API and examples).  Every release also ships the package on its own, so a clone is
not required: download `pyphoenix-<version>-src.zip` (or the `.tar.gz` / `.whl`) from the
[releases page](https://github.com/Schumacher-Group-UPB/PHOENIX/releases), unpack it and run
`pip install .`.

```bash
pip install .
```

```python
import pyphoenix as px

px.run([
    "-headless", "--system", "gpscalar", "--N", 256, 256, "--L", 20, 20,
    "--time", 500, "--output", "psi,scalar", "every", "5ps",
], path="results")

runs = px.results("results")     # scans the directory, nothing is simulated
runs.summary()
psi = runs.latest().load("psi")
```

---

## Benchmarks

PHOENIX has been benchmarked on different GPUs and CPUs. Below are the runtime results (1024x1024 grid per iteration):

| System                     | FP32 GPU | FP64 GPU | FP32 CPU | FP64 CPU |
|----------------------------|----------|----------|----------|----------|
| RTX 3070 Ti / Ryzen 6c     | 311 µs   | 1120 µs  | 8330 µs  | 12800 µs |
| RTX 4090 / Ryzen 24c       | 94 µs    | 313 µs   | TBD      | TBD      |
| A100 / AMD Milan 7763      | 125 µs   | 232 µs   | 378 µs   | 504 µs   |

Please refer to [Computer Physics Communications, 315, 109689 (2025)](https://www.sciencedirect.com/science/article/pii/S0010465525001912) for an in-depth analysis.

---

