### Prebuilt Binaries
We provide prebuilt binaries with every release on the [releases page](https://github.com/Schumacher-Group-UPB/PHOENIX/releases).

#### Release bundles

Each release provides one self-contained archive per platform and backend
combination. Extract an archive into a single folder — it contains the
executable and the Slang compiler PHOENIX uses to JIT-compile its kernels at
runtime.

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
  3. Build Phoenix (because a prebuilt binary for the many difefrent Linux distributions is hard to do):
    * For GPU with fp64 precision: `cmake -B build_gpu_fp64 -S . -DBUILD_ARCH=gpu -DPRECISION=fp64 -DSFML=OFF -DARCH=all && cmake --build build_gpu_fp64 -j8 --config Release`
    * For GPU with fp32 precision: `cmake -B build_gpu_fp32 -S . -DBUILD_ARCH=gpu -DPRECISION=fp32 -DSFML=OFF -DARCH=all && cmake --build build_gpu_fp32 -j8 --config Release`
  4. Start Jupyter Notebook server
    * `source venv/bin/activate`
    * `jupyter notebook`
    * a web browser window should open. If this is not the case, manually copy the url shown in the terminal into a web browser and navigate to `PHOENIX-latest/examples`
    * in the subdirectories, e.g., `example_1` you can find jupyter notebooks to try out PHOENIX
