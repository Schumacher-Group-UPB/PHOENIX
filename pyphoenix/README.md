# pyphoenix — a thin wrapper around PHOENIX

`pyphoenix` does not build runstrings from a configuration object: you pass the
same argument list you would type in a terminal.

```python
import pyphoenix as px

run = px.run([
    "--system", "gpscalar", "gamma_c", 0.15,
    "--N", 128, 128, "--L", 20, 20,
    "--time", 500, "--output", "psi,scalar", "every", "5ps",
], path="results")

runs = px.results("results")          # scans the directory, simulates nothing
psi = runs.latest().load("psi")       # NumPy array
```

Launching and reading are separate, so a notebook can reopen finished results
after a restart instead of running the solver again. The package also reads the
tracker tables (`load_table`), the analysis outputs (`load_analysis`), and
writes matrices back (`save_matrix`).

## Documentation

The full API, the batch mode, and the on-disk formats are documented in the
project knowledge base:

<https://github.com/Schumacher-Group-UPB/PHOENIX/blob/master/okf/interfaces/pyphoenix.md>

Requires Python 3.9+ and NumPy. The `PHOENIX` executable is found on `PATH`, in
the repository's `bin/`, or through `PHOENIX_PATH`.
