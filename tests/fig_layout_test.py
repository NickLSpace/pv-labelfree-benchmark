"""pv_fig_layout: vertical two-panel figures and no overlaps of labels with the plots.

1. Unit checks of the 1 x 2 -> 2 x 1 change (returned shape, sharing, ratios, size, labels).
2. Synthetic figures with a legend over the data and crowded panels: overlaps are removed.
3. All figures of the notebook modules redrawn from cached fixture results (sections 10-16, 18,
   the fuzzy comparison of section 6 and, if present, the inputs captured by _layout_capture.py from
   the slow tests: report, RUL, sensitivity, Brier, absorption, slow-fast, ablation, SPS vs Kalman):
   * original layout (audit only) -> overlaps found;
   * with pv_fig_layout -> no overlaps, every 1 x 2 figure is 2 x 1;
   PNG files: tests/out_layout/png/{before,after}/.

Run:  python tests/fig_layout_test.py
"""
import glob
import os
import pickle
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import warnings  # noqa: E402
warnings.filterwarnings("ignore")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pv_fig_layout as fl  # noqa: E402

PNG = os.path.join(HERE, "out_layout", "png")
CAP = os.path.join(HERE, "out_layout", "capture")


# --------------------------------------------------------------------------- 1. unit checks
def unit():
    fl.enable()
    try:
        f, a = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
        assert a.shape == (2,) and tuple(f.get_size_inches().round(2)) == (8.4, 9.2)
        p0, p1 = a[0].get_position(), a[1].get_position()
        assert p0.y0 > p1.y1 and abs(p0.x0 - p1.x0) < 1e-9, "panels must be one above the other"
        assert a[0].get_shared_y_axes().joined(a[0], a[1])
        f, a = plt.subplots(1, 2, figsize=(9, 3), squeeze=False, gridspec_kw=dict(width_ratios=[1.4, 1]))
        assert a.shape == (1, 2)
        h0, h1 = a[0, 0].get_position().height, a[0, 1].get_position().height
        assert abs(h0 / h1 - 1.4) < 0.02, h0 / h1
        f, a = plt.subplots(1, 2, sharex="col", sharey="row")
        assert not a[0].get_shared_x_axes().joined(a[0], a[1]) and a[0].get_shared_y_axes().joined(a[0], a[1])
        f, a = plt.subplots(1, 2, sharex=True)
        assert all(t.get_visible() for t in a[0].get_xticklabels()), "upper panel keeps its tick labels"
        f, a = plt.subplots(1, 2, subplot_kw=dict(polar=True)); assert a[0].name == "polar"
        f, a = plt.subplots(1, 3); assert a[0].get_position().y0 == a[2].get_position().y0, "1x3 unchanged"
        f, a = plt.subplots(2, 2); assert a.shape == (2, 2)
        f = plt.figure(figsize=(10, 4)); a = f.subplots(1, 2); assert a[0].get_position().y0 > a[1].get_position().y1
        plt.close("all")
    finally:
        fl.disable()
    print("[1] 1x2 -> 2x1: shapes, sharing, ratios, size, labels OK")


# --------------------------------------------------------------------------- 2. synthetic figures
def synthetic():
    x = np.linspace(0, 1, 200)

    def legend_fig():
        f, ax = plt.subplots(figsize=(5, 3))
        for k in range(6):
            ax.plot(x, np.sin(6 * x + k) * (1 - x) + k * 0.15, label=f"series {k}")
        ax.legend(loc="center", ncol=2)
        return f

    def crowded_fig():
        f, ax = plt.subplots(2, 3, figsize=(6, 3.5))
        for a in ax.ravel():
            a.bar(np.arange(12), np.arange(12) ** 2)
            a.set_xticks(np.arange(12)); a.set_xticklabels([f"label {i}" for i in range(12)], rotation=45)
            a.set_title("A rather long panel title"); a.set_xlabel("x axis label")
        f.suptitle("Figure title")
        return f

    d = tempfile.mkdtemp()
    fl.enable(audit_only=True)
    for fn in (legend_fig, crowded_fig):
        f = fn(); assert fl.audit(f), f"{fn.__name__}: the test figure must contain overlaps"
        plt.close(f)
    fl.disable()
    fl.enable()
    for fn in (legend_fig, crowded_fig):
        f = fn(); f.savefig(os.path.join(d, fn.__name__ + ".png"), dpi=80)
        assert fl.report[-1][1] and not fl.report[-1][2], (fn.__name__, fl.report[-1])
        plt.close(f)
    fl.disable()
    shutil.rmtree(d)
    print("[2] synthetic overlaps (legend over data, crowded ticks/titles) removed")


# --------------------------------------------------------------------------- 3. module figures
def calls():
    """(name, callable(fig_dir)) of every plotting entry point with cached inputs."""
    out = []

    def from_pkl(path, mod, fn="plot_all"):
        if os.path.exists(path):
            m = __import__(mod)
            res = pickle.load(open(path, "rb"))
            out.append((f"{mod}.{fn}", lambda d, m=m, res=res: getattr(m, fn)(res, d)))

    R = os.path.join(HERE, "results")
    from_pkl(os.path.join(R, "semisynth", "semisynth_result.pkl"), "pv_semisynth_eval")      # section 10
    from_pkl(os.path.join(R, "fixes", "fixes_result.pkl"), "pv_fixes_eval")                  # section 12
    from_pkl(os.path.join(R, "fcm", "fcm_result.pkl"), "pv_fcm_ablation")                    # section 13
    from_pkl(os.path.join(R, "value", "value_result.pkl"), "pv_stgnn_value")                 # section 14
    from_pkl(os.path.join(HERE, "out_modal", "modal_result.pkl"), "pv_modal_eval")           # section 15
    from_pkl(os.path.join(HERE, "out_fmm", "modal_result.pkl"), "pv_modal_eval")             # section 16
    from_pkl(os.path.join(HERE, "out_config", "config_result.pkl"), "pv_semisynth_config")   # section 18

    # section 6: fuzzy comparison figures (synthetic inputs of the documented format)
    import run_fuzzy_comparison as rfc
    rng = np.random.default_rng(0)
    abl = pd.DataFrame([dict(method=m, variant=v, mean_entropy=rng.uniform(0.2, 1.2),
                             agreement_with_crisp=rng.uniform(0.5, 1)) for m in
                        ("crisp", "fuzzy_full", "no_physics", "no_cohort", "no_weather") for v in rfc.VARIANTS])
    allr = {}
    for v in rfc.VARIANTS:
        for c in ("crisp", "fuzzy_full"):
            for s in rfc.SEEDS:
                mem = pd.DataFrame(rng.dirichlet(np.ones(len(rfc.CLASS_NAMES)), 300), columns=rfc.CLASS_NAMES)
                allr[(v, c, s)] = dict(plant_summary=mem.iloc[:40], memberships=mem)

    def fz(d, fn, arg):
        rfc.FIG = d
        getattr(rfc, fn)(arg)
    out += [("run_fuzzy_comparison.plot_ablation_heatmap", lambda d: fz(d, "plot_ablation_heatmap", abl)),
            ("run_fuzzy_comparison.plot_radar", lambda d: fz(d, "plot_radar", allr)),
            ("run_fuzzy_comparison.plot_confusion", lambda d: fz(d, "plot_confusion", allr))]

    # inputs captured from the slow tests (python tests/_layout_capture.py tests/<name>_test.py)
    for p in sorted(glob.glob(os.path.join(CAP, "*.pkl"))):
        test, mod, fn = os.path.basename(p)[:-4].split("__")
        try:
            a, k = pickle.load(open(p, "rb"))
        except Exception as exc:
            print("  skip", p, exc); continue
        m = __import__(mod)

        def run(d, m=m, fn=fn, a=a, k=k):
            a, k = list(a), dict(k)
            if fn == "plot_all" and len(a) >= 2:
                a[1] = d
            elif fn == "plot_all":
                k["fig_dir"] = d
            elif fn in ("plot_forest", "plot_comparison"):
                path = os.path.join(d, f"{fn}.png")
                if len(a) >= 2:
                    a[1] = path
                else:
                    k["path"] = path
            else:                                     # pv_report.fig_*(..., out)
                if "out" in k:
                    k["out"] = d
                else:
                    a[-1] = d
            return getattr(m, fn)(*a, **k)
        out.append((f"{mod}.{fn} [{test}]", run))
    return out


def module_figures():
    import pv_png_only
    pv_png_only.enable()                              # as in the notebooks
    rows = []
    for name, fn in calls():
        res = {}
        for mode in ("before", "after"):
            d = os.path.join(PNG, mode, name.replace(" ", "_").replace("[", "").replace("]", ""))
            os.makedirs(d, exist_ok=True)
            fl.report.clear(); fl.log.clear()
            fl.enable(audit_only=(mode == "before"))
            try:
                fn(d)
            finally:
                fl.disable(); plt.close("all")
            res[mode] = (list(fl.report), list(fl.log))
        rb, ra = res["before"][0], res["after"][0]
        nb = sum(bool(b) for _, b, _ in rb)
        na = sum(bool(a) for _, _, a in ra)
        vert = sum(a == "1x2 -> 2x1" for _, a in res["after"][1])
        rows.append(dict(entry=name, figures=len(ra), with_overlaps_original=nb, with_overlaps_new=na,
                         two_panel_made_vertical=vert))
        for f, _, a in ra:
            if a:
                print("  REMAINING", name, os.path.basename(f), sorted({x[0] for x in a}))
    pv_png_only.disable()
    T = pd.DataFrame(rows)
    print(T.to_string(index=False))
    T.to_csv(os.path.join(HERE, "out_layout", "fig_layout_report.csv"), index=False)
    assert T["figures"].sum() > 0
    assert T["with_overlaps_new"].sum() == 0, "labels still overlap the plots"
    print(f"[3] {T['figures'].sum()} figures of {len(T)} entry points: overlaps in the original layout "
          f"{T['with_overlaps_original'].sum()}, now 0; 1x2 -> 2x1: {T['two_panel_made_vertical'].sum()}")


def main():
    t0 = time.time()
    shutil.rmtree(PNG, ignore_errors=True)
    unit()
    synthetic()
    module_figures()
    print(f"fig_layout_test OK ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
