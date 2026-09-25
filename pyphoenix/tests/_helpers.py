"""Shared, non-collected test helpers for the pyphoenix suite.

The fake PHOENIX launcher is used by several modules (runner, sweep) and by the
pytest fixtures in :mod:`conftest`; keeping it here avoids four copies of the
same platform-specific launcher logic. The module name starts with an underscore
so pytest does not try to collect it as a test module.
"""

from __future__ import annotations

import os
import stat
import sys


def make_fake_phoenix(tmpdir, script_body, stem="PHOENIX_fake"):
    """Write *script_body* as a Python file and return a launcher for it.

    On Windows the launcher is a ``.cmd`` shim; elsewhere a POSIX shell script
    with the executable bit set. Both forward all arguments to the script.
    """

    tmpdir = os.fspath(tmpdir)
    script = os.path.join(tmpdir, stem + ".py")
    with open(script, "w", encoding="utf-8") as handle:
        handle.write(script_body)
    if os.name == "nt":
        launcher = os.path.join(tmpdir, stem + ".cmd")
        with open(launcher, "w", encoding="utf-8") as handle:
            handle.write('@"%s" "%s" %%*\n' % (sys.executable, script))
    else:
        launcher = os.path.join(tmpdir, stem)
        with open(launcher, "w", encoding="utf-8") as handle:
            handle.write('#!/bin/sh\nexec "%s" "%s" "$@"\n' % (sys.executable, script))
        os.chmod(launcher, os.stat(launcher).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return launcher


FAKE_PHOENIX_SIMPLE = r'''
import os
import sys


def _opts(argv):
    out = {}
    for i, token in enumerate(argv):
        if token.startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            out[token] = argv[i + 1]
    return out


def main(argv):
    if "--help" in argv:
        print("Compiled into this binary: cuda, vulkan.")
        print("fp16 fp32 fp64")
        return 0
    opts = _opts(argv)
    path = opts.get("--path", ".")
    os.makedirs(path, exist_ok=True)
    print("Current System: gpscalar")
    print("T = 0.5")
    with open(os.path.join(path, "scalar.txt"), "w", encoding="utf-8") as fh:
        fh.write("index t\n0 0\n1 0.5\n")
    with open(os.path.join(path, "wavefunction_plus.txt"), "w", encoding="utf-8") as fh:
        fh.write("# SIZE 2 2 LX 1 LY 1 DX 1 DY 1 TIME 0.5 :: PHOENIX_ MATRIX\n1 0\n0 1\n")
    print("Time per ps: 0.01")
    print("Runtime: 0.5")
    if "--fail" in argv:
        return 2
    return 0


sys.exit(main(sys.argv[1:]))
'''


def write_matrix(path, *, shape=(2, 3), time=0.5, complex_=False):
    """Write a small canonical-header matrix via the public writer."""

    import numpy as np

    from pyphoenix.io import save_matrix

    rows, cols = shape
    if complex_:
        data = (np.arange(rows * cols).reshape(rows, cols)
                + 1j * (np.arange(rows * cols).reshape(rows, cols) + 1))
    else:
        data = np.arange(rows * cols, dtype=float).reshape(rows, cols)
    save_matrix(data, path, dx=0.5, dy=0.5, lx=1.0, ly=1.0, time=time)
    return data


_ANALYSIS_HEADERS = {
    "series": ("time_ps,abs,re,im,arg", ["0,1,1,0,0", "1,2,0,2,1.5"]),
    "spectrum": ("freq_1ps,mag,phase", ["0.1,5,0.5", "0.2,6,0.6"]),
    "peaks": ("track,t,freq_1ps,amplitude,fwhm_1ps,q,rel_power",
              ["t0,0,0.1,2,0.01,100,0.5", "t1,1,0.2,3,0.02,90,0.6"]),
    "stats": ("time_ps,max_abs,max_abs2,min_re,max_re,min_im,max_im,mean_abs",
              ["0,1,1,-1,1,-1,1,0.5"]),
    "kymograph": ("time_ps,x_0,x_1,x_2", ["0,1,2,3", "1,4,5,6"]),
    "kfft": ("frame,k_1um,mag,phase", ["0,0.1,1,0", "0,0.2,1,0", "1,0.1,2,0", "1,0.2,2,0"]),
    "tfft": ("freq_1ps,x,mag,phase", ["0.1,0,0.1,0", "0.1,1,0.1,0", "0.2,0,0.2,0", "0.2,1,0.2,0"]),
}


def write_analysis(path, kind, stem="p"):
    """Write a synthetic ``analysis/<stem>_<kind>.csv`` file; return its path."""

    header, rows = _ANALYSIS_HEADERS[kind]
    path = os.fspath(path)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(header + "\n" + "\n".join(rows) + "\n")
    return path
