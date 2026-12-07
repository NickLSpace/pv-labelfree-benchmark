"""pv_eta_slowfast.

Part 1 (fast, always): re-estimation fit_slow on a controlled panel (30 stations, 36 months, seasonality,
plant-specific rates, optional fleet step of -5 % and common rate of -0.5 %/yr): the fleet term must recover
the step and the rate bias must stay small; without the fleet term the step is attributed to degradation.
Part 2 (PV_FULL=1): P20 on the n_pv=30 fixture with one seed and 2 epochs; frozen weights are verified.

Run:  python tests/eta_slowfast_test.py      |  PV_FULL=1 python tests/eta_slowfast_test.py
"""
import os
import time

import numpy as np
import pandas as pd
from _new_common import CACHE, HERE, fixture
import pv_eta_slowfast as sf


def panel(step, common, rep):
    idx = pd.date_range("2021-01-01", "2023-12-31 23:00", freq="h")
    months = pd.date_range("2021-01-01", "2023-12-01", freq="MS")
    tau = ((months + pd.Timedelta(days=15) - idx[0]).total_seconds().to_numpy() / (365.25 * 86400))
    rng = np.random.default_rng(rep)
    n = 30
    r = np.where(np.arange(n) < 14, -rng.uniform(0.5, 2, n) / 100, 0) + common
    G = 0.02 * np.sin(2 * np.pi * tau) + np.where(months >= "2022-07-01", np.log(1 + step), 0)
    Y = np.log(1 + r[None] * tau[:, None]) + G[:, None] + rng.normal(0, 0.01, (len(months), n)) \
        + rng.normal(0, 0.02, n)[None]
    Ym = pd.DataFrame(Y, index=months, columns=[f"p{i}" for i in range(n)])
    true = (np.log(1 + r * tau[-1]) - np.log(1 + r * tau[0])) / (tau[-1] - tau[0])
    return Ym, Ym * 0 + 200, idx, months, tau, true


def fit_stats(step, common, rep, **kw):
    Ym, Nm, idx, months, tau, true = panel(step, common, rep)
    f = sf.fit_slow(Ym, Nm, idx, sf.SFConfig(), **kw)
    ld = f.log_d()
    est = (ld.iloc[-1] - ld.iloc[0]).to_numpy() / (tau[-1] - tau[0])
    g = f.g()
    return 100 * float((est - true).mean()), float(g[months >= "2022-07-01"].mean() / g[months < "2022-07-01"].mean() - 1)


def part1():
    for step, common in [(0, 0), (-0.05, 0), (-0.05, -0.005), (0, -0.005)]:
        b, g = fit_stats(step, common, 0)
        print(f"step {step:+.2f}, common {common:+.3f}: rate bias {b:+.3f} p.p./yr, g change {g:+.4f}")
        assert abs(b) < 0.35, (step, common, b)
        assert abs(g - step) < 0.012, (step, common, g)
    b0, _ = fit_stats(-0.05, 0, 0, use_g=False)
    print(f"no fleet term, step -0.05: rate bias {b0:+.3f} p.p./yr")
    assert b0 < -1.0
    # fitted values are invariant to the transfer of the degenerate component (exact LAD step)
    th = sf._lad(np.array([1.0, 2.0, 3.0]), np.array([[1.0], [2.0], [3.0]]), np.ones(3))
    assert abs(th[0] - 1.0) < 1e-8


def part2():
    D, C = fixture()
    import pv_rul_semisynth as prs
    m = sf.frozen_sf_models(D, C, seeds=[0], cache_dir=CACHE, epochs=2, train_stride=8, device="cpu")
    fp = m[0].fingerprint()
    res = sf.run_p20(D, C, m, placement_seeds=(0,), sensitivity=False, out_dir=os.path.join(HERE, "out_new", "eta_sf"),
                     ss_cfg=prs.RULSSConfig(n_boot=200, n_perm=200, rul_boot=200, estimators=()))
    assert m[0].fingerprint() == fp and res.meta["weights_unchanged"]
    for k in ("overall", "comparison", "step_recovery"):
        assert k in res.tables and len(res.tables[k]), k
    print(res.tables["comparison"].round(3).to_string())
    print(res.tables["step_recovery"].round(3).to_string())
    sf.plot_all(res, os.path.join(HERE, "out_new", "eta_sf", "fig"))
    sf.export_latex(res, os.path.join(HERE, "out_new", "eta_sf"))


def main():
    t0 = time.time()
    part1()
    if os.environ.get("PV_FULL") == "1":
        part2()
    print(f"eta_slowfast_test OK ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
