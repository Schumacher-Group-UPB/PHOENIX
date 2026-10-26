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
    * Then choose `--precision fp16|fp32|fp64`, `--backend cuda|vulkan` and `--gpu <n>` per run (or pass the same flags through `pyphoenix.run([...])`).
  4. Start Jupyter Notebook server
    * `source venv/bin/activate`
    * `jupyter notebook`
    * a web browser window should open. If this is not the case, manually copy the url shown in the terminal into a web browser and navigate to `PHOENIX-latest/examples`
    * in the subdirectories, e.g., `example_1` you can find jupyter notebooks to try out PHOENIX

### Running and reading results from Python (`pyphoenix`)

`pyphoenix` is a thin launcher: pass the same argument list you would type in a terminal.

```python
import pyphoenix as px

binary = px.find_binary(directory="D:/PHOENIX/bin")
run = px.run([
    "-headless", "--precision", "fp64",
    "--system", "gpscalar", "gamma_c", 0.15,
    "--N", 256, 256, "--L", 20, 20,
    "--tmax", 500, "--tstep", 0.01,
    "--output", "every", 5, "ps", "psi", "scalar",
], binary=binary, path="results")
```

The wrapper appends `--outputFileType npy`, so every matrix is a plain NumPy file.
`path="results"` injects `--path`; without it the solver's own default applies.

Reading is a separate step, so it also works after a kernel restart:

```python
runs = px.results("results")              # scan the run directory, no re-run
result = runs.latest()
psi    = result.load("psi")               # (N_r, N_c) complex array
scalar = result.load_table("scalar.txt")  # {column_name: ndarray}
stats  = result.load_analysis("psi_norm_stats.csv")
frames = result.history()                 # matrices written by --historyMatrix
```

Batches use PHOENIX's own `--runs` mode, one process for all configurations:

```python
batch = px.run_batch([args_a, args_b, args_c], root="runs", name="scan",
                     skip_existing=True)
for result in px.results(batch.root):
    psi = result.load("psi")
```

`px.results(path)` can be filtered by position (`runs.get(3)`), name/regex
(`runs.get(r"scan_0\d+")`), configuration (`runs.get(["g_c", "1.0"])`,
`runs.get(g_c=1.0, precision="fp32")`) or predicate, and `runs.summary()` prints
the matching runs.

Generated input matrices are written with `px.save_matrix(array, "potential.npy")`.
`px.load_matrix(path)` reads `.npy`, `.ash`, and legacy `.txt` files.

> Output names are the declared matrix names: `gpscalar` writes `psi` / `n`; `gptetm` writes
> `psi_plus` / `psi_minus` / `n_plus` / `n_minus`.  The solver's FFT child slots are
> `psi_fft` (gpscalar) and `psi_plus_fft` / `psi_minus_fft` (gptetm).
