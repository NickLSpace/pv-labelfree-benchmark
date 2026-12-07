"""pv_report figures on the semi-synthetic fixture (input capture for fig_layout_test)."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import matplotlib; matplotlib.use("Agg")
import _semisynth_fixture as fxt
import pv_report as rep
D, C = fxt.make(n_pv=14, cohorts=True)
out = tempfile.mkdtemp()
for n in ("fig_coverage", "fig_sensor", "fig_pr_cohorts", "fig_degradation", "fig_clusters", "fig_weather",
          "fig_graph", "fig_dynamic_graph"):
    try:
        getattr(rep, n)(*((C, out) if n == "fig_weather" else (D, C, out) if n in ("fig_clusters", "fig_graph", "fig_dynamic_graph") else (D, out)))
        print("ok", n)
    except Exception as exc:
        print("FAIL", n, repr(exc)[:200])
