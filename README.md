![resources/banner.png](resources/banner.png)

# Highly optimized Solver for the Nonlinear 2D Schrödinger Equation (GPU or CPU)

[![ScienceDirect](https://img.shields.io/badge/ScienceDirect-Available-green)](https://www.sciencedirect.com/science/article/pii/S0010465525001912)
[![Release](https://github.com/Schumacher-Group-UPB/PHOENIX/actions/workflows/release.yml/badge.svg)](https://github.com/Schumacher-Group-UPB/PHOENIX/actions/workflows/release.yml)
[![pyphoenix](https://github.com/Schumacher-Group-UPB/PHOENIX/actions/workflows/pyphoenix.yml/badge.svg)](https://github.com/Schumacher-Group-UPB/PHOENIX/actions/workflows/pyphoenix.yml)
[![Issues](https://img.shields.io/github/issues/Schumacher-Group-UPB/PHOENIX.svg?maxAge=2592000)](https://github.com/Schumacher-Group-UPB/PHOENIX/issues)

PHOENIX is a high-performance solver for the nonlinear two-dimensional Schrödinger
equation on CPUs and GPUs. It was designed for exciton-polariton condensates and
applies to nonlinear optics and atomic condensates as well. Systems are selected
with `--system` and configured on the command line; the same executable serves
every precision and both backends.

If you are missing a feature, please [open an issue](https://github.com/Schumacher-Group-UPB/PHOENIX/issues/new).

## Documentation

Everything else lives in the knowledge base, starting at **[okf/index.md](okf/index.md)**:

| | |
|---|---|
| [Build](okf/build/index.md) | Container, prebuilt binaries, or a source build with CUDA or Vulkan |
| [Usage](okf/usage/index.md) | Run strings, system files, envelopes, output files |
| [Architecture](okf/architecture/index.md) | Solver, integrators, backends, kernel DSL, GUI |
| [Interfaces](okf/interfaces/index.md) | The `pyphoenix` package |
| [Benchmarks](okf/benchmarks/index.md) | The harness and reference performance numbers |
| [Testing](okf/testing/index.md) | Test executables and what they cover |

## Quick start

```bash
./bin/PHOENIX --system gpscalar gamma_c 0.15 \
  --envelope initial_state 0.1 add width 70 70 type gauss \
  --N 400 400 --L 40 40 --boundary zero --time 1000 --output mat,scalar every 5ps --path output
```

`--system gpscalar` and `--system gptetm` select the built-in exciton-polariton
systems, `--system nlse2d` the nonlinear Schrödinger equation, and
`--system ./my.system` a system-definition file. Run `--help` for the selected
system's parameters, or see the [command-line reference](okf/usage/cli.md).

## Python interface

`pip install .` installs [`pyphoenix`](okf/interfaces/pyphoenix.md), a thin
launcher that runs one argument list and reads the resulting matrices and
tracker tables. Releases also ship the package standalone:
`pyphoenix-<version>-src.zip`, `.tar.gz`, or `.whl` from the
[releases page](https://github.com/Schumacher-Group-UPB/PHOENIX/releases).

```python
import pyphoenix as px

px.run(["--headless", "--system", "gpscalar", "--N", 256, 256, "--L", 20, 20,
        "--time", 500, "--output", "psi,scalar", "every", "5ps"], path="results")

psi = px.results("results").latest().load("psi")
```

## Citation

J. Wingenbach, D. Bauch, X. Ma, R. Schade, C. Plessl, and S. Schumacher.
[Computer Physics Communications, 315, 109689 (2025)](https://www.sciencedirect.com/science/article/pii/S0010465525001912)
