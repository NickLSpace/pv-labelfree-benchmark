"""
PNG-only figure output (optional; existing modules are not modified).

Several existing modules save every figure twice (``.png`` and ``.pdf``).  ``enable()`` wraps
``matplotlib.figure.Figure.savefig`` so that calls with a ``.pdf`` / ``.svg`` / ``.eps`` target are skipped
(nothing is written), while ``.png`` targets are written as before.  ``disable()`` restores the original
function.  Call ``enable()`` once at the top of the notebook, before any figure is saved.
"""
from __future__ import annotations

import os

_ORIG = None
SKIP = (".pdf", ".svg", ".eps", ".ps")
skipped: list = []


def enable(skip=SKIP, verbose: bool = False) -> None:
    global _ORIG
    import matplotlib.figure as mf
    if _ORIG is not None:
        return
    _ORIG = mf.Figure.savefig

    def savefig(self, fname, *args, **kwargs):
        fmt = kwargs.get("format")
        if isinstance(fname, (str, os.PathLike)):
            ext = os.path.splitext(os.fspath(fname))[1].lower()
            if ext in skip or (fmt and f".{fmt.lower()}" in skip):
                skipped.append(os.fspath(fname))
                if verbose:
                    print(f"[png-only] skipped {fname}")
                return None
        return _ORIG(self, fname, *args, **kwargs)

    mf.Figure.savefig = savefig


def disable() -> None:
    global _ORIG
    import matplotlib.figure as mf
    if _ORIG is not None:
        mf.Figure.savefig = _ORIG
        _ORIG = None


def remove_existing_pdfs(fig_dir: str = "results/figures") -> int:
    """Delete figure PDFs left over from earlier runs (returns the number of removed files)."""
    n = 0
    if os.path.isdir(fig_dir):
        for root, _, files in os.walk(fig_dir):
            for f in files:
                if f.lower().endswith(".pdf"):
                    os.remove(os.path.join(root, f)); n += 1
    return n
