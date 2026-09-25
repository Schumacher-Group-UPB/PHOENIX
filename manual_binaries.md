### Prebuilt Binaries
We provide prebuilt binaries with every release on the [releases page](https://github.com/Schumacher-Group-UPB/PHOENIX/releases).

#### Release bundles

Each release provides one self-contained archive per platform and backend
combination. Extract an archive into a single folder — it contains the
executable and the Slang compiler PHOENIX uses to JIT-compile its kernels at
runtime.

PHOENIX ships as a single runtime-configurable executable: precision
(`--precision fp16|fp32|fp64`), compute backend (`--backend cuda|vulkan`), GPU
index (`--gpu <n>`) and the GUI (`-headless` / `-nosfml`) are all chosen per run,
not at build time. There is no separate fp32/fp64 or GUI/non-GUI binary and no
CPU backend.

| Archive (`PHOENIX_GUI_<os>_<backends>.{zip,tar.gz}`) | Requires |
|---|---|
| `..._cuda_vulkan` | NVIDIA driver + CUDA toolkit 12.x; falls back to Vulkan when CUDA is absent |
| `..._cuda` | NVIDIA driver + CUDA toolkit 12.x |
| `..._vulkan` | any Vulkan-capable driver (no CUDA needed) |

Additional prerequisites:
* Windows: the Microsoft Visual C++ runtime (as with any MSVC-built program).
* CUDA is located through `PHOENIX_CUDA` (defaults to `%CUDA_PATH%` on Windows)
  or `PATH`.
* The bundled `slangc` is found next to the executable; override the location
  with `PHOENIX_SLANGC`.

`REQUIREMENTS.md` inside each bundle repeats this. The rest of this document
describes the source/Python workflow.

#### Prerequisites
* For NVIDIA GPUs: a working NVIDIA GPU driver and NVIDIA CUDA
* Python:
  * For Windows:
    1. Install Python (https://www.python.org/downloads/windows/) 
      * Important: enable "add python.exe to PATH" and "use admin priviledges when installing py.exe"
  * For MacOS:
    1. install Homebrew ([guide](https://brew.sh/))
    2. install gcc: run in terminal `brew install gcc`
    2. install python: run in terminal `brew install python`
  * For Linux:
    * Python is most likely already installed from your distribution

####  

* Windows:
  1. To download and unpack the latest PHOENIX release run the following commands in a terminal:
    * `curl https://github.com/Schumacher-Group-UPB/PHOENIX/archive/refs/tags/latest.zip -o PHOENIX-latest.zip`
    * `tar -xf PHOENIX-latest.zip`
    * `cd PHOENIX-latest`
    * `pip install .`
  2. Start Jupyter Notebook server
    * open terminal and run `jupyter-notebook.exe`
    * a web browser window should open. If this is not the case, manually copy the url shown in the terminal into a web browser and navigate to `PHOENIX-latest/examples`
    * in the subdirectories, e.g., `example_1` you can find jupyter notebooks to try out PHOENIX
* MacOS: 
  1. To download and unpack the latest PHOENIX release run the following commands in a terminal:
    * `curl https://github.com/Schumacher-Group-UPB/PHOENIX/archive/refs/tags/latest.zip -o PHOENIX-latest.zip -L`
    * `unzip PHOENIX-latest.zip`
    * `cd PHOENIX-latest`
    * `python3 -m venv venv`
    * `source venv/bin/activate`
    * `pip install .`
  2. Start Jupyter Notebook server
    * `source venv/bin/activate`
    * `jupyter notebook`
    * a web browser window should open. If this is not the case, manually copy the url shown in the terminal into a web browser and navigate to `PHOENIX-latest/examples`
    * in the subdirectories, e.g., `example_1` you can find jupyter notebooks to try out PHOENIX

* Linux:
  1. install libfftw3, cmake and libsfml with the mechanism of your Linux distribution
  2. To download and unpack the latest PHOENIX release run the following commands in a terminal:
    * `curl https://github.com/Schumacher-Group-UPB/PHOENIX/archive/refs/tags/latest.zip -o PHOENIX-latest.zip -L`
    * `unzip PHOENIX-latest.zip`
    * `cd PHOENIX-latest`
    * `python3 -m venv venv`
    * `source venv/bin/activate`
    * `pip install .`
  3. Build Phoenix (a prebuilt binary for the many different Linux distributions is hard to do). One executable serves every precision/backend/GUI combination; those are picked at runtime:
    * Headless GPU build (CUDA backend): `cmake -B build_gpu -S . -DBUILD_ARCH=gpu -DSFML=OFF -DARCH=all && cmake --build build_gpu -j8 --config Release`
    * With the SFML GUI (needs the SFML dependencies): `cmake -B build_gui -S . -DBUILD_ARCH=gpu -DSFML=ON -DARCH=all && cmake --build build_gui -j8 --config Release`
    * Without an NVIDIA toolkit, add `-DPHOENIX_BACKEND_CUDA=OFF -DPHOENIX_BACKEND_VULKAN=ON` to build the Vulkan backend.
    * Then choose `--precision fp16|fp32|fp64`, `--backend cuda|vulkan` and `--gpu <n>` per run (or the matching `pyphoenix(...)` arguments).
  4. Start Jupyter Notebook server
    * `source venv/bin/activate`
    * `jupyter notebook`
    * a web browser window should open. If this is not the case, manually copy the url shown in the terminal into a web browser and navigate to `PHOENIX-latest/examples`
    * in the subdirectories, e.g., `example_1` you can find jupyter notebooks to try out PHOENIX

### Reading results from Python (`pyphoenix`)

A run writes its matrices and time series into its `--path` (from `result_path=`, default
`phoenix_tmp/<n>/`). A headless run (`headless=True`, the default) writes into that folder
directly; a GUI run (`headless=False`) nests each launch in `<--path>/run_NNN/`. The result helpers
resolve that difference for you:

```python
ph = pyphoenix(backend="vulkan", precision="fp64")   # headless=True by default
ph.run(config)

ph.get_result_path()          # effective output dir (newest run_NNN/, else the workspace)
ph.get_workspace_path()       # the raw --path
ph.print_results()            # pretty-print every available file/folder
ph.list_results()             # [(relative_path, size_bytes, mtime), ...]
ph.latest()                   # path of the newest file
ph.latest("wavefunction")     # newest file matching that name

# Best-effort loading: exact -> "wavefunction_*" -> "*wavefunction*"
psi    = ph.load("wavefunction")         # (N, N) complex array (txt/npy/ash all handled)
scalar = ph.load("scalar")               # {column_name: ndarray}
plus   = ph.load("wavefunction_plus")    # an exact component
both   = ph.load_all("wavefunction")     # {"wavefunction_plus": ..., "wavefunction_minus": ...}
init   = ph.load("initial_wavefunction") # initial-state dump
proj   = ph.load("run.phoenix")          # a .phoenix archive -> PhoenixProject
```

`load`/`find` raise a `FileNotFoundError` that lists the patterns it tried and the files that are
available when nothing matches. Matrix `.txt` files are returned as reconstructed complex (or
real) arrays; `.npy`/`.ash` are read directly; headerful tables return `{column: ndarray}`.

> `gpscalar` has a single state (`psi` -> `wavefunction_plus`); `gptetm` has two
> (`wavefunction_plus` / `wavefunction_minus`), so use `load_all("wavefunction")` there.
