"""Shared helpers of the tests of the additional modules (Brier, absorption, slow-fast, ablation, PNG-only)."""
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import matplotlib  # noqa: E402
matplotlib.use("Agg")

FIX_PKL = os.path.join(HERE, "results", "fixes", "fixes_result.pkl")
SS_PKL = os.path.join(HERE, "results", "semisynth", "semisynth_result.pkl")
CACHE = os.path.join(HERE, "out_new", "cache")


def load_cached():
    """Results of sections 10 and 12 on the n_pv=30 fixture (written by notebook_section10/12 tests)."""
    if not (os.path.exists(FIX_PKL) and os.path.exists(SS_PKL)):
        print("SKIP: run tests/notebook_section10_test.py and notebook_section12_13_test.py first "
              f"({FIX_PKL}, {SS_PKL})")
        return None, None
    return pickle.load(open(FIX_PKL, "rb")), pickle.load(open(SS_PKL, "rb"))


def fixture():
    import _semisynth_fixture as fxt
    return fxt.make(n_pv=30, cohorts=True)
