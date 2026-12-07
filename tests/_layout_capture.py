"""Run a test script and store the inputs of its plotting functions (tests/out_layout/capture/*.pkl),
so that fig_layout_test.py can redraw the figures without retraining."""
import importlib, os, pickle, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import matplotlib; matplotlib.use("Agg")
OUT = os.path.join(HERE, "out_layout", "capture"); os.makedirs(OUT, exist_ok=True)
TARGETS = {"pv_absorption_fix": ["plot_all"], "pv_eta_slowfast": ["plot_all"], "pv_ablation_components": ["plot_all"],
           "pv_rul_semisynth": ["plot_all"], "pv_semisynth_sensitivity": ["plot_all"], "pv_rul": ["plot_forest"],
           "pv_estimator_comparison": ["plot_comparison"], "pv_fuzzy_brier": ["plot_all"],
           "pv_report": ["fig_coverage", "fig_sensor", "fig_pr_cohorts", "fig_degradation", "fig_cluster_metrics",
                         "fig_clusters", "fig_weather", "fig_graph", "fig_dynamic_graph", "fig_stgnn", "fig_anomaly", "fig_sps"]}
test = os.path.basename(sys.argv[1]).replace(".py", "")


def wrap(mod, name, f):
    def g(*a, **k):
        p = os.path.join(OUT, f"{test}__{mod}__{name}.pkl")
        if not os.path.exists(p):
            try:
                pickle.dump((a, k), open(p, "wb"))
            except Exception as exc:
                print("capture failed", mod, name, exc)
        return f(*a, **k)
    return g


for mod, names in TARGETS.items():
    m = importlib.import_module(mod)
    for n in names:
        setattr(m, n, wrap(mod, n, getattr(m, n)))
sys.argv = [sys.argv[1]]
runpy.run_path(sys.argv[0], run_name="__main__")
