---
okf_version: "0.2"
---

# PHOENIX knowledge base

PHOENIX is a solver for the nonlinear two-dimensional Schrodinger equation on
CPUs and GPUs. This bundle is the project's documentation: how it is built, how
it is run, and how it is put together internals-wise.

The rules this bundle follows are in the [documentation standard](conventions/documentation.md).

# Start here

* [PHOENIX](overview/phoenix.md) - What the solver computes, the models it ships with, and how to cite it.
* [Documentation standard](conventions/documentation.md) - How knowledge is organised here and how C/C++ code is documented.

# Topics

* [Build](build/index.md) - Container, prebuilt binary, or source build with CUDA or Vulkan.
* [Usage](usage/index.md) - Run strings, system files, envelopes, and output files.
* [Architecture](architecture/index.md) - Solver, backends, kernel DSL, GUI, and how they compose.
* [Interfaces](interfaces/index.md) - The Python package, MATLAB helpers, and file formats.
* [Benchmarks](benchmarks/index.md) - The benchmark harness and how to read its output.
* [Testing](testing/index.md) - Test executables and what each covers.
