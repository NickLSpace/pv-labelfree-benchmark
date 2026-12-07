"""pv_fuzzy_brier on the cached fixture results of sections 10/12: Murphy identity, bounds, outputs.

Run:  python tests/brier_test.py
"""
import os
import time

import numpy as np
from _new_common import HERE, load_cached
import pv_fuzzy_brier as pfb

OUT = os.path.join(HERE, "out_new", "brier")


def main():
    t0 = time.time()
    fx, ss = load_cached()
    if fx is None:
        return
    res = pfb.run_brier(fx, ss_res=ss, cfg=pfb.BrierConfig(n_bins=10, n_boot=200), out_dir=OUT,
                        fig_dir=os.path.join(OUT, "fig"))
    for k in ("brier_long", "murphy"):
        assert k in res.tables and len(res.tables[k]), k
    M = res.tables["murphy"]
    chk = [c for c in M.columns if "check" in str(c).lower() or "identity" in str(c).lower()]
    if chk:
        assert np.nanmax(np.abs(M[chk[0]].to_numpy(float))) < 1e-8, "Murphy identity violated"
    # toy: perfect forecast -> 0, uniform forecast -> 1 - 1/K
    Y = np.eye(4)[np.random.default_rng(0).integers(0, 4, 200)]
    assert abs(pfb.brier_rows(Y, Y).mean()) < 1e-12
    assert abs(pfb.brier_rows(np.full_like(Y, 0.25), Y).mean() - 0.75) < 1e-12
    m = pfb.murphy(np.full_like(Y, 0.25), Y)
    assert abs(m["check"]) < 1e-10
    figs = pfb.plot_all(res, os.path.join(OUT, "fig"))
    assert figs and any(f.startswith("fig_brier_") for f in os.listdir(os.path.join(OUT, "fig")))
    tex = pfb.export_latex(res, OUT)
    assert tex and all(os.path.exists(p) for p in tex.values())
    pfb.show(res)
    print(f"brier_test OK ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
