"""pv_ablation_components: graph variants (self-loops, no prior, shuffled) keep the node set; a mini run of
variants A, B, C, F (2 seeds, 2 epochs) on the n_pv=30 fixture with frozen weights and the 2x2 table.

Run:  python tests/ablation_components_test.py   (about 15 min on 2 CPUs)
"""
import os
import time

import numpy as np
from _new_common import CACHE, HERE, fixture
import pv_ablation_components as pac

OUT = os.path.join(HERE, "out_new", "ablation")


def main():
    t0 = time.time()
    D, C = fixture()
    g = C["graph_mv"]
    n = len(g.node_names)
    g0 = pac.make_graph(g, "none")
    assert np.all(np.asarray(g0.edge_index)[0] == np.asarray(g0.edge_index)[1]) and np.asarray(g0.edge_index).shape[1] == n
    g1 = pac.make_graph(g, "no_prior")
    assert np.all(np.asarray(g1.edge_phys_logit) == 0) and np.array_equal(g1.edge_index, g.edge_index)
    g2 = pac.make_graph(g, "shuffled")
    assert np.asarray(g2.edge_index).shape == np.asarray(g.edge_index).shape
    assert not np.array_equal(g2.edge_index, g.edge_index)
    assert np.array_equal(np.sort(np.bincount(np.asarray(g2.edge_index)[0], minlength=n)),
                          np.sort(np.bincount(np.asarray(g.edge_index)[0], minlength=n))), "degree sequence changed"
    assert g2.node_names == g.node_names
    vm = pac.train_variants(D, C, seeds=[0, 1], variants=["A", "B", "C", "F"], cache_dir=CACHE, epochs=2,
                            train_stride=8, device="cpu")
    res = pac.run_ablation(D, C, vm, placement_seeds=(0,), n_boot=200, n_perm=200, out_dir=OUT)
    for k in ("detection", "test_mae", "paired"):
        assert k in res.tables and len(res.tables[k]), k
    assert "factorial_2x2" not in res.tables or not {"A", "B", "C", "D"} - set(vm), "2x2 needs A-D"
    pac.show(res)
    pac.plot_all(res, os.path.join(OUT, "fig"))
    pac.export_latex(res, OUT)
    print(f"ablation_components_test OK ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
