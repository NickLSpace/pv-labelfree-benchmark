"""Server run (server/pv_server.py, server/pv_server_run.py) on the synthetic fixture, CPU.

1. Mini orchestrator run with real job processes: section-5 training (2 seeds) and the section-10
   placement jobs (2 placements), resume markers, status.
2. Section 10: merge of the placement parts == sequential run_semisynthetic (all frames and tables).
3. Section 25: merge of the (variant, seed) parts == sequential run_ablation (events, summary, tables).
4. State store (shared / est scopes, required states).
5. The generated server notebooks are valid (nbformat) and parse.

Run:  python tests/server_test.py     (about 4-5 min on 2 CPUs)
"""
import json
import os
import pickle
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT, os.path.join(ROOT, "server")):
    if p not in sys.path:
        sys.path.insert(0, p)
import warnings  # noqa: E402
warnings.filterwarnings("ignore")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import pandas as pd  # noqa: E402
from pandas.testing import assert_frame_equal  # noqa: E402

import _semisynth_fixture as fxt  # noqa: E402
import pv_server as pvs  # noqa: E402

RUN = os.path.join(HERE, "out_server")
SEEDS, PLACEMENTS, HIDDEN, EPOCHS, STRIDE = [0, 1], [0, 1], 8, 1, 16


def frames_equal(a, b, what):
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    assert list(a.columns) == list(b.columns), (what, list(a.columns), list(b.columns))
    assert_frame_equal(a, b, check_dtype=False, obj=what)


def main():
    t0 = time.time()
    shutil.rmtree(RUN, ignore_errors=True)
    shared = os.path.join(RUN, "shared")
    cache = os.path.join(shared, "results", "cache")
    os.makedirs(cache)
    D, C = fxt.make(n_pv=14, cohorts=True)
    pickle.dump(D, open(os.path.join(cache, "data.pkl"), "wb"))
    pickle.dump(C, open(os.path.join(cache, "clusters.pkl"), "wb"))
    os.makedirs(os.path.join(RUN, "_done"))
    open(os.path.join(RUN, "_done", "00_prep.ok"), "w").write("fixture\n")     # notebook 00 replaced by the fixture

    # ---- 1. orchestrator: training + section-10 parts as separate processes
    env = dict(os.environ, PV_HIDDEN=str(HIDDEN), PV_EPOCHS=str(EPOCHS), PV_TRAIN_STRIDE=str(STRIDE),
               PYTHONPATH=os.pathsep.join([HERE, ROOT, os.environ.get("PYTHONPATH", "")]))  # fixture classes are pickled
    cmd = [sys.executable, os.path.join(ROOT, "server", "pv_server_run.py"), "--root", RUN, "--gpus", "0", "--slots", "2",
           "--threads", "1", "--seeds", ",".join(map(str, SEEDS)), "--placements", ",".join(map(str, PLACEMENTS)),
           "--hidden", str(HIDDEN), "--epochs", str(EPOCHS), "--train-stride", str(STRIDE), "--poll", "0.5",
           "--only", "00_prep", "train_s5_multiview", "eval_s10"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(r.stdout[-2500:]); print(r.stderr[-2500:])
    assert r.returncode == 0, "orchestrator run failed"
    for s in SEEDS:
        assert os.path.exists(os.path.join(cache, f"run_multiview_{s}.pkl"))
        assert os.path.exists(os.path.join(cache, f"stgnn_frozen_multiview_{s}.pt"))
    for ps in PLACEMENTS:
        assert os.path.exists(pvs.semisynth_part_path(shared, ps))
    r2 = subprocess.run(cmd, env=env, capture_output=True, text=True)        # resume: nothing left to do
    assert r2.returncode == 0 and "0 to do" in r2.stdout, r2.stdout[-800:]
    st = subprocess.run(cmd[:2] + ["--root", RUN, "--gpus", "0", "--status", "--seeds", "0,1", "--placements", "0,1"],
                        env=env, capture_output=True, text=True)
    assert st.returncode == 0 and "done" in st.stdout, st.stdout
    print(f"[1] orchestrator OK ({time.time() - t0:.0f}s)")

    # ---- 2. section 10: merged parts == sequential run
    import pv_kalman as kf
    import pv_semisynth_eval as sse
    models = pvs.frozen_base(D, C, SEEDS, cache, HIDDEN, "cpu")
    A = pvs.anomaly_A(D, C, cache, SEEDS)
    seq = sse.run_semisynthetic(D, C, models, placement_seeds=PLACEMENTS, estimators=("sps", "kalman"), A=A,
                                kalman_cfg=kf.KalmanConfig(), cache_dir=None)
    mer = pvs.load_or_run_semisynth(D, C, models, PLACEMENTS, A=A, kalman_cfg=kf.KalmanConfig(), cache_dir=None,
                                    root=shared)
    for f in ("events", "classes", "false_alarms", "background", "b1", "degradation", "labels", "integrity"):
        frames_equal(getattr(seq, f), getattr(mer, f), f"section 10: {f}")
    assert sorted(seq.tables) == sorted(mer.tables)
    for k in seq.tables:
        frames_equal(seq.tables[k], mer.tables[k], f"section 10 table {k}")
    assert seq.meta["placement_seeds"] == mer.meta["placement_seeds"] and sorted(seq.plans) == sorted(mer.plans)
    assert sorted(seq.examples) == sorted(mer.examples)
    print(f"[2] section 10 merge == sequential: {len(seq.events)} event rows, {len(seq.tables)} tables "
          f"({time.time() - t0:.0f}s)")

    # ---- 3. section 25: merged parts == sequential run
    import pv_ablation_components as pac
    keys = ["A", "B"]
    vm = pac.train_variants(D, C, seeds=SEEDS, variants=keys, cache_dir=cache, epochs=EPOCHS, train_stride=STRIDE,
                            hidden=HIDDEN, device="cpu", base_models=models)
    seq25 = pac.run_ablation(D, C, vm, placement_seeds=PLACEMENTS, out_dir=None)
    parts = {(k, s): pac.run_ablation(D, C, {k: {s: vm[k][s]}}, placement_seeds=PLACEMENTS, out_dir=None)
             for k in keys for s in SEEDS}
    mer25 = pvs.merge_ablation(parts, keys, SEEDS, PLACEMENTS, out_dir=None)
    for f in ("events", "summary", "mae"):
        frames_equal(getattr(seq25, f), getattr(mer25, f), f"section 25: {f}")
    assert sorted(seq25.tables) == sorted(mer25.tables)
    for k in seq25.tables:
        frames_equal(seq25.tables[k], mer25.tables[k], f"section 25 table {k}")
    for k in ("placements", "variants", "seeds", "train_time_s", "n_boot", "n_perm", "alpha"):
        assert seq25.meta[k] == mer25.meta[k], k
    # the job writes exactly these parts; load_or_run_ablation merges them
    for (k, s), r_ in parts.items():
        pvs.atomic_pickle(r_, pvs.ablation_part_path(shared, k, s))
    mer25b, _ = pvs.load_or_run_ablation(D, C, SEEDS, keys, PLACEMENTS, out_dir=None, root=shared)
    frames_equal(seq25.events, mer25b.events, "section 25 via load_or_run_ablation")
    print(f"[3] section 25 merge == sequential: {len(seq25.events)} event rows, {len(seq25.tables)} tables "
          f"({time.time() - t0:.0f}s)")

    # ---- 4. state store and finalize_p20 (shared core + per-estimator tables)
    pvs.configure(shared, os.path.join(RUN, "est_sps"))
    pvs.save("probe", {"x": 1}); pvs.save("probe", {"x": 2}, scope="est")
    assert pvs.load("probe")["x"] == 1 and pvs.load("probe", scope="est")["x"] == 2
    assert pvs.load("missing") is None
    try:
        pvs.load("missing", required=True); raise AssertionError("required state not checked")
    except FileNotFoundError:
        pass
    import pv_eta_slowfast as psf
    core = psf.SFResult.__new__(psf.SFResult) if hasattr(psf, "SFResult") else None
    print(f"[4] state store OK; SFResult available: {core is not None} ({time.time() - t0:.0f}s)")

    # ---- 5. generated notebooks
    import ast
    import nbformat
    import build_server_notebooks as bsn  # noqa: F401  (tools/ on the path below)
    nb_dir = os.path.join(ROOT, "server", "notebooks")
    names = sorted(f for f in os.listdir(nb_dir) if f.endswith(".ipynb"))
    assert len(names) == 17, names
    for f in names:
        nb = nbformat.read(os.path.join(nb_dir, f), as_version=4)
        nbformat.validate(nb)
        for c in nb.cells:
            if c.cell_type == "code":
                ast.parse("".join(l for l in c.source.splitlines(True) if not l.lstrip().startswith(("%", "!"))))
        src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        assert "hidden=32" not in src and "hidden=64" not in src, f
        assert "epochs=15" not in src, f
    T = __import__("pv_server_run").build_dag([0, 1, 42, 77, 4700], [0, 1, 2])
    nbs = {t.target for t in T.values() if t.kind == "nb"}
    assert nbs == set(names), set(names) ^ nbs
    assert sum(t.target.startswith("train") for t in T.values()) == 90
    print(f"[5] {len(names)} notebooks valid; DAG: {len(T)} tasks ({time.time() - t0:.0f}s)")
    print(f"server_test OK ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    main()
