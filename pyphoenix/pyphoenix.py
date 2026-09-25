# This is a basic wrapper for PHOENIX for use for example in Jupyter Notebooks

import glob
import os
import platform
import re
import shutil
import subprocess
import sys
import threading

from IPython.display import clear_output

from pyphoenix import results as _results
from pyphoenix.project import PROFILES, PhoenixProject, load_phoenix

# PHOENIX ships as ONE executable: precision, compute backend and GUI are all
# runtime choices (see `PHOENIX --help`). There is no CPU backend and no
# fp32/fp64 or GUI/non-GUI binary split any more.
_VALID_PRECISION = ("fp16", "fp32", "fp64")
_VALID_BACKEND = ("cuda", "vulkan")

# Executable stems PHOENIX can ship as. A development build is `PHOENIX` /
# `PHOENIX_GUI`; a release bundle appends the compiled-in backend set, e.g.
# `PHOENIX_GUI_cuda_vulkan` (see .github/workflows/release-*.yml). Ordered by
# preference: a plain headless build first, backend-suffixed release bundles
# after it.
_PHOENIX_STEMS = (
    "PHOENIX",
    "PHOENIX_GUI",
    "PHOENIX_cuda",
    "PHOENIX_vulkan",
    "PHOENIX_cuda_vulkan",
    "PHOENIX_GUI_cuda",
    "PHOENIX_GUI_vulkan",
    "PHOENIX_GUI_cuda_vulkan",
)


# Independent output/measurement channels accepted by `--output <channel> every`.
_OUTPUT_CHANNELS = ("gui", "points", "cuts", "stats", "history")


def _cadence_tokens(v):
    """Render one cadence value as the `every <X> [unit]` clause tokens.

    Accepts a dict ``{"every": X, "unit": "ps"}``, a ``[X, unit]`` sequence, or a
    bare ``X``. Returns ``[]`` for ``None``/``True`` (nothing to emit).
    """
    if v is None or v is True:
        return []
    if isinstance(v, dict):
        if v.get("every") is None:
            return []
        toks = ["every", str(v["every"])]
        if v.get("unit") is not None:
            toks.append(str(v["unit"]))
        return toks
    if isinstance(v, (list, tuple)):
        return [str(e) for e in v]
    return ["every", str(v)]


def _normalize_envelope_slot(name):
    """Fold legacy envelope-slot spellings onto the declared snake_case slot.

    System definitions declare slots in snake_case (``fft_mask``), while older
    notebooks used camelCase (``fftMask``) and sometimes a per-component suffix
    (``fft_mask_plus``). Both collapse to the declared slot name; e.g. gptetm
    declares the single grouped slot ``fft_mask`` covering its plus/minus
    matrices, so ``fftMask``/``fft_mask_plus``/``fft_mask_minus`` all mean it.
    """
    text = re.sub(r"(?<!^)(?=[A-Z])", "_", str(name)).lower()
    for suffix in ("_plus", "_minus"):
        if text.endswith(suffix) and len(text) > len(suffix):
            return text[: -len(suffix)]
    return text


class pyphoenix:
    bin_path = None
    have_bin = None
    precision = None
    backend = None
    gpu_id = None

    def __init__(self, precision="fp32", backend=None, gpu_id=None, headless=True,
                 tetm=False, system=None, binary=None, hint_path=None,
                 result_path=None, doprint=True, debug=False):
        if precision not in _VALID_PRECISION:
            raise ValueError(
                "precision must be one of %s (got %r)" % (_VALID_PRECISION, precision))
        if backend is not None and backend not in _VALID_BACKEND:
            raise ValueError(
                "backend must be None or one of %s (got %r)" % (_VALID_BACKEND, backend))

        self.precision = precision
        self.backend = backend
        self.gpu_id = gpu_id
        self.headless = headless
        self.debug = debug
        self.tetm = tetm
        self.system = system if system is not None else ("gptetm" if tetm else "gpscalar")
        self.doprint = doprint

        self.have_bin = False
        self.bin_path = None
        self.slangc = None
        self._binary_error = None

        if result_path is None:
            os.makedirs("phoenix_tmp", exist_ok=True)
            itmp = 0
            tmpdir = os.path.join("phoenix_tmp", str(itmp))
            while os.path.isdir(tmpdir):
                itmp = itmp + 1
                tmpdir = os.path.join("phoenix_tmp", str(itmp))

            self.result_path = os.path.abspath(tmpdir)
        else:
            self.result_path = os.path.abspath(result_path)

        if binary is not None:
            self.find_binary(None, explicit=binary)
        elif hint_path is not None:
            self.find_binary(os.path.abspath(hint_path))
        elif "PHOENIX_PATH" in os.environ:
            self.find_binary(os.path.abspath(os.environ["PHOENIX_PATH"]))
        else:
            self.find_binary(os.path.abspath("../.."))

    def get_workspace_path(self):
        """The raw ``--path`` workspace (the parent of any ``run_NNN/`` folders)."""
        return self.result_path

    def get_result_path(self):
        """The effective output directory of the latest run.

        Headless runs write into the ``--path`` workspace directly; GUI runs
        (``headless=False``) nest each launch under ``<--path>/run_NNN/``. This
        returns the newest ``run_NNN/`` when present, else the workspace, so a
        plotting cell works for both.
        """
        return _results.latest_dir(self.result_path)

    def list_results(self, recursive=False):
        """List ``[(rel_path, size, mtime)]`` in the effective output directory."""
        return _results.list_results(self.result_path, recursive=recursive)

    def print_results(self, recursive=False):
        """Print the available result files/folders and return the listing."""
        return _results.print_results(self.result_path, recursive=recursive)

    def latest(self, pattern=None):
        """Path of the newest result file (optionally filtered by *pattern*)."""
        return _results.latest_file(self.result_path, pattern=pattern)

    def load(self, query=None, exact=False):
        """Best-effort load of a result (see :func:`pyphoenix.results.load`)."""
        return _results.load(self.result_path, query=query, exact=exact)

    def load_all(self, query, exact=False):
        """Load every result matching *query* as ``{stem: parsed}``."""
        return _results.load_all(self.result_path, query=query, exact=exact)

    @staticmethod
    def _console(text):
        """Write to stdout without raising on a non-UTF-8 terminal."""
        try:
            sys.stdout.write(text)
        except UnicodeEncodeError:
            enc = sys.stdout.encoding or "utf-8"
            sys.stdout.write(text.encode(enc, "replace").decode(enc))

    # --- binary discovery ---------------------------------------------------

    @staticmethod
    def _matches_stem(path):
        name = os.path.basename(path)
        if platform.system() == "Windows" and name.lower().endswith(".exe"):
            name = name[:-4]
        return name in _PHOENIX_STEMS

    @staticmethod
    def _stem_rank(path):
        name = os.path.basename(path)
        if platform.system() == "Windows" and name.lower().endswith(".exe"):
            name = name[:-4]
        try:
            return _PHOENIX_STEMS.index(name)
        except ValueError:
            return len(_PHOENIX_STEMS)

    @staticmethod
    def _runs(exe):
        try:
            proc = subprocess.run([exe, "--help"], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, timeout=60)
            return proc.returncode == 0
        except Exception:
            return False

    @staticmethod
    def _slangc_beside(exe):
        top = os.path.dirname(exe)
        for name in ("slangc.exe", "slangc"):
            for base in (top, os.path.join(top, "bin")):
                candidate = os.path.join(base, name)
                if os.path.isfile(candidate):
                    return candidate
        return None

    @staticmethod
    def _slangc_from_env_or_path():
        env = os.environ.get("PHOENIX_SLANGC")
        if env and os.path.isfile(env):
            return env
        return shutil.which("slangc") or shutil.which("slangc.exe")

    def find_binary(self, hint_path, explicit=None):
        """Locate a usable PHOENIX executable.

        The newest PHOENIX is a single runtime-configurable executable, so this
        looks for any of the known executable stems (dev `PHOENIX` / `PHOENIX_GUI`
        plus the backend-suffixed release names) rather than selecting a
        precision/GUI variant. Candidates that ship their own `slangc` beside
        them are preferred, because PHOENIX JIT-compiles its kernels at runtime
        and cannot run without Slang. There is no download fallback: point
        `binary=`, `hint_path=` or `PHOENIX_PATH` at an extracted bundle.
        """
        self.bin_path = None
        self.slangc = None
        self.have_bin = False
        self._binary_error = None

        candidates = []
        if explicit is not None:
            exe = os.path.abspath(explicit)
            if os.path.isfile(exe):
                candidates.append(exe)
            else:
                self._binary_error = "Explicit PHOENIX binary not found: " + exe
                if self.debug:
                    print(self._binary_error)
                return
        else:
            root = os.path.abspath(hint_path)
            for path in glob.glob(os.path.join(root, "**", "PHOENIX*"), recursive=True):
                if os.path.isfile(path) and self._matches_stem(path):
                    candidates.append(os.path.abspath(path))

        seen = set()
        ordered = []
        for candidate in candidates:
            if candidate not in seen:
                seen.add(candidate)
                ordered.append(candidate)

        runnable = []
        for candidate in ordered:
            if self._runs(candidate):
                runnable.append((candidate, self._slangc_beside(candidate)))

        if not runnable:
            self._binary_error = (
                "No working PHOENIX binary found. Point pyphoenix at a build or an "
                "extracted release bundle (the executable plus its Slang compiler): "
                "pass binary=<path>, hint_path=<dir>, or set PHOENIX_PATH.")
            if self.debug:
                print(self._binary_error)
            return

        # Prefer a bundle that carries its own slangc, then the canonical stems.
        runnable.sort(key=lambda entry: (0 if entry[1] else 1, self._stem_rank(entry[0])))
        self.bin_path, bundled_slangc = runnable[0]
        self.have_bin = True
        self.slangc = bundled_slangc or self._slangc_from_env_or_path()
        if self.debug:
            print("Binary found at", self.bin_path)
            if self.slangc:
                print("Using slangc at", self.slangc)

    # --- runstring construction --------------------------------------------

    def _project_tokens(self, save_phoenix):
        """Trailing `--project export ...` tokens for a runstring.

        Delegating to the binary keeps Python and C++ from diverging on the
        `.phoenix` format. `save_phoenix` may be True, a profile name, a path, or
        a (path, profile) pair.
        """
        tokens = ["--project", "export"]
        value = save_phoenix
        if value is True:
            pass
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            path, prof = value
            if path:
                tokens.append(str(path))
            if prof in PROFILES:
                tokens += ["profile", prof]
        else:
            value = str(value)
            if value in PROFILES:
                tokens += ["profile", value]
            else:
                tokens.append(value)
        return tokens

    def _build_tokens(self, config, save_phoenix=None):
        """Serialise a config dict to the PHOENIX argv list.

        System parameters are supplied inline after the system name
        (`config["system"]` = `["gpscalar", "gamma_c", 0.005, ...]`); envelope
        slots are one `--envelope <slot> <args...>` block each, either a single
        flat list or a list of blocks. All other keys emit the generic
        `--<key> <values...>` form (grid/time/output/backend/...). The runtime
        precision/backend/GPU/headless selection of the instance is appended last.
        """
        cfg = dict(config)
        tokens = [self.bin_path or "PHOENIX"]

        # System selection. `config["system"]` carries the name/path plus inline
        # `<param> <value>` pairs and wins over the instance default.
        system = cfg.pop("system", None)
        envelopes = cfg.pop("envelope", None)
        if system is None:
            tokens += ["--system", str(self.system)]
        elif isinstance(system, (list, tuple)):
            tokens.append("--system")
            tokens += [str(e) for e in system]
        else:
            tokens += ["--system", str(system)]

        for k in cfg:
            # Output/FFT cadence: these take the unit-aware grammar
            #   --output [every <X> [it|ps|s]] [<channel> every <X> [it|ps|s]] <keys...>
            #   --fft    [every <X> [it|ps|s]]
            # A dict value {every, unit, keys} is the structured form; the
            # independent channels gui/points/cuts/stats/history take a nested
            # cadence. A list of dicts emits one --output flag per block (they
            # accumulate); a flat list is passed through as raw tokens.
            if k == "output":
                v = cfg[k]
                if isinstance(v, list) and v and all(isinstance(b, dict) for b in v):
                    blocks = v
                else:
                    blocks = [v]
                for b in blocks:
                    tokens.append("--output")
                    if isinstance(b, dict):
                        if b.get("every") is not None:
                            tokens += ["every", str(b["every"])]
                            if b.get("unit") is not None:
                                tokens.append(str(b["unit"]))
                        keys = b.get("keys")
                        if keys is not None:
                            tokens += [str(e) for e in
                                       (keys if isinstance(keys, (list, tuple)) else [keys])]
                        for ch in _OUTPUT_CHANNELS:
                            ctoks = _cadence_tokens(b.get(ch))
                            if ctoks:
                                tokens += [ch] + ctoks
                    elif isinstance(b, (list, tuple)):
                        tokens += [str(e) for e in b]
                    else:
                        tokens.append(str(b))
                continue
            if k == "fft":
                tokens.append("--fft")
                v = cfg[k]
                if isinstance(v, dict):
                    if v.get("every") is not None:
                        tokens += ["every", str(v["every"])]
                        if v.get("unit") is not None:
                            tokens.append(str(v["unit"]))
                elif isinstance(v, (list, tuple)):
                    tokens += [str(e) for e in v]
                elif v is not None and v is not True:
                    tokens.append(str(v))
                continue
            tokens.append("--" + str(k))
            if isinstance(cfg[k], (list, tuple)):
                tokens += [str(e) for e in cfg[k]]
            else:
                tokens.append(str(cfg[k]))

        # Envelope slots. `envelopes` is either one flat block
        #   ["pulse", 1, "add", "width", 10, 10]
        # or a list of blocks (one `--envelope <slot> ...` per block):
        #   [["pulse", ...], ["pump", ...]]
        if envelopes is not None:
            blocks = envelopes
            if blocks and not isinstance(blocks[0], (list, tuple)):
                blocks = [blocks]
            for block in blocks:
                block = list(block)
                if block:
                    block[0] = _normalize_envelope_slot(block[0])
                tokens.append("--envelope")
                tokens += [str(e) for e in block]

        tokens += ["--path", self.result_path]
        if self.backend:
            tokens += ["--backend", str(self.backend)]
        if self.gpu_id is not None:
            tokens += ["--gpu", str(self.gpu_id)]
        if self.precision:
            tokens += ["--precision", str(self.precision)]
        if self.headless:
            tokens.append("-headless")
        if save_phoenix is not None:
            tokens += self._project_tokens(save_phoenix)
        return tokens

    def build_runstring(self, config, save_phoenix=None):
        """The runstring as a single human-readable string (for display/tests)."""
        return " ".join(self._build_tokens(config, save_phoenix))

    # --- execution ----------------------------------------------------------

    def run(self, config, save_phoenix=None):
        if not self.have_bin:
            raise RuntimeError(self._binary_error or (
                "No PHOENIX binary available. Pass binary=<path>, hint_path=<dir>, "
                "or set PHOENIX_PATH."))
        os.makedirs(self.result_path, exist_ok=True)
        argv = self._build_tokens(config, save_phoenix=save_phoenix)

        if self.debug:
            print(" ".join(argv))

        env = os.environ.copy()
        # The runtime resolves slangc from the executable dir, then
        # PHOENIX_SLANGC, then PATH. Pinning it to the bundle we found keeps a
        # stale binary from silently picking up the wrong compiler.
        if self.slangc:
            env["PHOENIX_SLANGC"] = self.slangc
        if self.gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)

        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   env=env, text=True, encoding="utf-8", errors="replace")

        # Drain stderr on a thread so a full pipe can never deadlock the run.
        err_lines = []
        drain = threading.Thread(
            target=lambda: err_lines.extend(iter(process.stderr.readline, "")),
            daemon=True)
        drain.start()

        out_block = []
        out_lines = []
        for line in process.stdout:
            out_lines.append(line)
            if not self.doprint:
                continue
            if self.debug:
                self._console(line)
                continue
            if ("T =" in line or "Progress:" in line or "Current System:" in line
                    or "Runtime:" in line or "Time per ps:" in line):
                out_block.append(line)
            if "Time per ps:" in line:
                clear_output(wait=True)
                for buffered in out_block:
                    self._console(buffered)
                out_block = []

        process.wait()
        drain.join()
        self.stdout = "".join(out_lines)
        self.stderr = "".join(err_lines)

        if process.returncode != 0:
            print("Something went wrong. Please consult https://github.com/Schumacher-Group-UPB/PHOENIX. You can open an issue at https://github.com/Schumacher-Group-UPB/PHOENIX/issues/new.")
            print("Please check the error output:")
            self._console(self.stderr)
        return process.returncode
