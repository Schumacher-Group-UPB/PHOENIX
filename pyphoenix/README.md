# pyphoenix — a thin wrapper around PHOENIX

`pyphoenix` does not build runstrings from a configuration object: you pass the
same argument list you would type in a terminal.

```python
import pyphoenix as px

run = px.run([
    "--system", "gpscalar", "gamma_c", 0.15,
    "--N", 128, 128, "--L", 20, 20,
    "--time", 500, "--process", "output", "psi,scalar", "every", "5ps",
], path="results")

runs = px.results("results")          # scans the directory, simulates nothing
psi = runs.latest().load("psi")       # NumPy array
```

Launching and reading are separate, so a notebook can reopen finished results
after a restart instead of running the solver again. The package also reads the
tracker tables (`load_table`), the analysis outputs (`load_analysis`), and
writes matrices back (`save_matrix`).

## Containers

No executable on this machine? `pyphoenix` can run the solver from a container
image instead — a local executable always wins, the container is the fallback
(or the explicit choice).

```bash
python -m pyphoenix doctor                  # what exists here, and what would run
python -m pyphoenix images pull             # fetch the image lanes
python -m pyphoenix --system gpscalar --N 512 512 --path out     # native, else container
python -m pyphoenix --runtime docker --backend cuda --pull …     # force the container
```

Two lanes, built from one `Dockerfile` in the repository root:

| lane | executable | needs at run time |
|---|---|---|
| `vulkan` | `PHOENIX_GUI_vulkan` | any Vulkan driver (or lavapipe, in the image) |
| `cuda` | `PHOENIX_GUI_cuda_vulkan` | NVIDIA driver, CUDA 13.3 |

```bash
docker build --target runtime-vulkan -t phoenix:vulkan .
docker build --target runtime-cuda   -t phoenix:cuda .
pyphoenix --runtime docker --image phoenix:vulkan …
```

Environment: `PHOENIX_RUNTIME` (`auto`/`native`/`docker`), `PHOENIX_IMAGE`
(verbatim reference), `PHOENIX_IMAGE_REPOSITORY`, `PHOENIX_IMAGE_TAG`.

The host workspace (`path=…` / `--path`) is bind-mounted and becomes the
container's working directory, so results land where you expect; the JIT cache
is mounted too, so kernels are compiled once and then reused.

## Documentation

The full API, the batch mode, and the on-disk formats are documented in the
project knowledge base:

<https://github.com/Schumacher-Group-UPB/PHOENIX/blob/master/okf/interfaces/pyphoenix.md>

Requires Python 3.9+ and NumPy. The `PHOENIX` executable is found on `PATH`, in
the repository's `bin/`, or through `PHOENIX_PATH`.
