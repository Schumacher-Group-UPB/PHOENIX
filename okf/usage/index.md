# Usage

How a run is described on the command line, how a system file selects the
physics, and what it writes.

* [Command line](cli.md) - Run-string structure, `--system`, envelopes, grid, integrator, output, help and deprecated aliases.
* [System files](systems.md) - The built-in systems, what each declares, where the files live, and how a run selects one.
* [Writing a custom kernel](custom-kernel.md) - Declarations, guards, observables, kernel bodies, stencils and operator splitting.
* [Output files](output-files.md) - Grid convention, `--output` phases, `matrices/<batch>/`, formats, tables and `manifest.json`.
