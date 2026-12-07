"""pv_absorption_fix on the n_pv=30 fixture (one masked seed, 2 epochs): neighbour sets, colour classes,
frozen weights, operating points at the S0 budget and output tables/figures.

Run:  python tests/absorption_test.py   (about 10 min on 2 CPUs)
"""
import os
import time

import numpy as np
from _new_common import CACHE, HERE, fixture, load_cached
import pv_absorption_fix as paf

OUT = os.path.join(HERE, "out_new", "absorption")


def main():
    t0 = time.time()
    fx, ss = load_cached()
    if fx is None:
        return
    D, C = fixture()
    pv = list(D["pv_cols"])
    groups = paf.colour_groups(C, len(pv))
    allm = np.concatenate(groups)
    assert sorted(allm.tolist()) == list(range(len(pv))), "colour classes must partition the plants"
    nb = paf.pv_neighbours(C, pv)
    assert all(i not in set(v.tolist()) for i, v in nb.items()), "a plant is its own neighbour"
    mm = paf.frozen_masked_models(D, C, seeds=[0], cache_dir=CACHE, epochs=2, train_stride=8, device="cpu")
    fp = mm[0].fingerprint()
    res = paf.run_absorption(D, C, mm, ss_res=ss, fx_res=fx, placement_seeds=(0,),
                             cfg=paf.AbsorptionConfig(n_boot=200, n_perm=200), out_dir=OUT)
    assert mm[0].fingerprint() == fp
    for k in ("operating_points", "scenario_recall", "paired"):
        assert k in res.tables and len(res.tables[k]), k
    paf.show(res)
    paf.plot_all(res, os.path.join(OUT, "fig"))
    paf.export_latex(res, OUT)
    print(f"absorption_test OK ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
