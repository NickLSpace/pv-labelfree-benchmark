"""
Probabilistic evaluation of the fuzzy (Mamdani) layer: multiclass Brier score, climatology
baseline, Murphy decomposition and reliability diagrams (independent, optional module).

The existing modules store only the argmax class and the largest membership of the fuzzy layer
(``pv_semisynth_eval._classify``: ``fuzzy``, ``fuzzy_mu``).  The full membership vector is
recomputed here from the stored event descriptors with ``pv_fuzzy.fuzzy_classify_batch``, which is
deterministic and runs on the CPU: no model is retrained and no forward pass is repeated.
Nothing in the existing pipeline imports this module.

Two evaluation levels (semi-synthetic data only, the true class is known there):

    a. ORACLE intervals  - the true intervals of the injected plant-level events
                           (``fx_res.oracle``, section 12), original and calibrated rules.
                           Main evaluation: the calibration of the layer is assessed
                           independently of the detector errors.
    b. DETECTED events   - detections S0 (section 10 detector, original rules) and S4
                           (section 12 detector, calibrated rules) of ``fx_res.classes``:
                           the whole chain "detector + fuzzy layer".  The membership vectors of
                           all detections credited to one event are averaged per (placement,
                           model seed, event).  As in the share of correct classes of section 12
                           (``pv_fixes_eval._class_share``), the "all" row of a detected level also
                           contains the detected fleet events (fleet-wide GHI shift).

Scores
------
* Brier score BS = mean_n sum_k (p_nk - y_nk)^2   (0 = perfect, 2 = worst; 6 classes).
* Baseline: climatology, p_k = frequency of the true classes in the evaluated set
  (the reference forecast of the Brier skill score BSS = 1 - BS / BS_clim).  The constant uniform
  forecast (BS = 1 - 1/6) and the crisp rules as a one-hot forecast are reported for reference.
* 95 % CI: percentile cluster bootstrap over injected events, cluster = (placement, event_id),
  as for the detection metrics in ``pv_metrics_stats``.
* Murphy decomposition (one-vs-rest per class, summed over classes, equal-width bins):
  BS = REL - RES + UNC + WBV, with REL = reliability, RES = resolution, UNC = uncertainty and
  WBV = within-bin variance term of the binning (reported so that the identity is exact).
* Reliability diagram: top-label confidence max_k p_k vs. accuracy, and the pooled one-vs-rest
  curve, in equal-width bins.

Typical notebook use (after section 12):

    import pv_fuzzy_brier as fzb
    br = fzb.run_brier(fx_res, ss_res=ss_res, out_dir="results/brier", fig_dir="results/figures")
    fzb.show(br); fzb.export_latex(br, "results/brier")
"""
from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

FEATURES = ("zero_frac", "mean_ratio", "flatness", "mean_ghi", "mean_hour", "duration_h",
            "rel_ratio", "edge_gap", "clip_score", "lowlight_gap")
CLUSTER = ["placement", "event_id"]
ALL_ROW = "All plant-level events"

LEVELS = {
    "oracle_full": "Oracle intervals, original rules",
    "oracle_cal": "Oracle intervals, calibrated rules",
    "det_S0": "Detected, S0 (original rules)",
    "det_S4": "Detected, S4 (calibrated rules)",
    "det_P10": "Detected, P10 (section 10, original rules)",
}
SHORT = {"oracle_full": "Oracle, orig.", "oracle_cal": "Oracle, calib.", "det_S0": "S0, orig.",
         "det_S4": "S4, calib.", "det_P10": "P10, orig."}

TITLES = {
    "classification_brier": "Fuzzy cause typing: share of correct classes and multiclass Brier score "
                            "(lower is better) by scenario; climatology Brier score as the baseline",
    "brier_long": "Multiclass Brier score of the fuzzy layer by evaluation level and scenario "
                  "(95% cluster-bootstrap CI over events)",
    "murphy": "Murphy decomposition of the Brier score (one-vs-rest, summed over classes)",
}


@dataclass
class BrierConfig:
    n_bins: int = 10
    n_boot: int = 2000
    seed: int = 0
    min_rows: int = 3          # fewer rows -> metric reported as NaN


@dataclass
class BrierResult:
    rows: pd.DataFrame                         # one row per scored item with p_<class>, y, level
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    reliability: pd.DataFrame = field(default_factory=pd.DataFrame)
    meta: dict = field(default_factory=dict)


# ============================================================================ membership vectors
def _class_names():
    import pv_fuzzy as fz
    return list(fz.CLASS_NAMES)


def _scen_title(s: str) -> str:
    import pv_semisynth_gen as ssg
    return ssg.SCENARIOS[s].title if s in ssg.SCENARIOS else str(s)


def _expected(s: str) -> str:
    import pv_semisynth_gen as ssg
    return ssg.SCENARIOS[s].expected_name


def configs_from_fixes(fx_res) -> Dict[str, object]:
    """Fuzzy configurations of section 12: 'full' (original rules) and 'calibrated'."""
    import pv_fuzzy as fz
    cfg = {"full": fz.FuzzyConfig()}
    cal = (getattr(fx_res, "meta", {}) or {}).get("fuzzy_calibration")
    if cal is not None:
        cfg["calibrated"] = fz.FuzzyConfig(rule_set="calibrated", calibration=cal)
    return cfg


def memberships(feat: pd.DataFrame, cfg) -> pd.DataFrame:
    """Full membership vector (one column per class) for stored event descriptors."""
    import pv_fuzzy as fz
    X = feat.copy()
    for c in FEATURES:
        if c not in X:
            X[c] = np.nan
    X[list(FEATURES)] = X[list(FEATURES)].astype(float)
    if "rel_ratio" in X:
        X["rel_ratio"] = X["rel_ratio"].fillna(X["mean_ratio"])
    X[list(FEATURES)] = X[list(FEATURES)].fillna(0.0)
    return fz.fuzzy_classify_batch(X, cfg)


def crisp_onehot(feat: pd.DataFrame) -> pd.DataFrame:
    import pv_clustering as clu
    names = _class_names()
    lab = feat.apply(clu._label_center, axis=1).values
    return pd.DataFrame([[1.0 if lab[i] == n else 0.0 for n in names] for i in range(len(lab))],
                        index=feat.index, columns=names)


def _frame(level: str, feat: pd.DataFrame, P: pd.DataFrame, scenario: pd.Series, crisp: Optional[pd.DataFrame],
           extra: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    names = _class_names()
    out = pd.DataFrame({"level": level, "scenario": scenario.values,
                        "placement": feat["placement"].values, "event_id": feat["event_id"].values},
                       index=range(len(feat)))
    if extra is not None:
        for c in extra.columns:
            out[c] = extra[c].values
    out["y"] = [_expected(s) for s in out["scenario"]]
    for i, n in enumerate(names):
        out[f"p{i}"] = P[n].to_numpy(float)
        out[f"c{i}"] = crisp[n].to_numpy(float) if crisp is not None else np.nan
    return out


def oracle_rows(fx_res, cfgs: Dict[str, object]) -> pd.DataFrame:
    O = getattr(fx_res, "oracle", pd.DataFrame())
    if not len(O):
        return pd.DataFrame()
    O = O.reset_index(drop=True)
    cr = crisp_onehot(O)
    parts = []
    for key, rule in (("oracle_full", "full"), ("oracle_cal", "calibrated")):
        if rule not in cfgs:
            continue
        parts.append(_frame(key, O, memberships(O, cfgs[rule]), O["scenario"], cr,
                            O[["strength", "duration"]] if {"strength", "duration"} <= set(O) else None))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _detected_rows(cls: pd.DataFrame, E: pd.DataFrame, level: str, cfg, check_col: Optional[str] = "fuzzy"
                   ) -> pd.DataFrame:
    """Average membership over the detections of each (placement, model seed, event)."""
    names = _class_names()
    if not len(cls):
        return pd.DataFrame()
    c = cls[cls["kind"] == "detected"].reset_index(drop=True)
    if not len(c):
        return pd.DataFrame()
    P = memberships(c, cfg)
    if check_col in c:
        agree = float(np.mean(P.idxmax(1).to_numpy() == c[check_col].astype(str).to_numpy()))
        if agree < 0.999:
            print(f"[brier] {level}: recomputed argmax agrees with the stored class in {agree:.1%} of rows")
    cr = crisp_onehot(c)
    key = ["placement", "model_seed", "event_id"]
    scen = E[key + ["scenario"]].drop_duplicates(key)
    d = pd.concat([c[key].reset_index(drop=True), P.reset_index(drop=True).add_prefix("p|"),
                   cr.reset_index(drop=True).add_prefix("c|")], axis=1)
    g = d.groupby(key, as_index=False).mean(numeric_only=True)
    g = g.merge(scen, on=key, how="inner")
    if not len(g):
        return pd.DataFrame()
    Pm = pd.DataFrame({n: g[f"p|{n}"].to_numpy() for n in names})
    Cm = pd.DataFrame({n: (g[f"c|{n}"].to_numpy() >= 0.5).astype(float) for n in names})
    feat = g[["placement", "event_id"]].copy()
    return _frame(level, feat, Pm, g["scenario"], Cm, g[["model_seed"]])


def detected_rows(fx_res, cfgs: Dict[str, object], methods: Sequence[str] = ("S0", "S4")) -> pd.DataFrame:
    cls, E = getattr(fx_res, "classes", pd.DataFrame()), getattr(fx_res, "events", pd.DataFrame())
    if not len(cls) or not len(E):
        return pd.DataFrame()
    steps = {s["key"]: s for s in (fx_res.meta or {}).get("steps", [])}
    parts = []
    for m in methods:
        rule = steps.get(m, {}).get("fuzzy", "full" if m == "S0" else "calibrated")
        if rule not in cfgs:
            continue
        cm = cls[cls["method"] == m]
        em = E[E["method"] == m] if "method" in E else E
        parts.append(_detected_rows(cm, em, f"det_{m}", cfgs[rule]))
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def p10_rows(ss_res) -> pd.DataFrame:
    """Section 10 detections (original rules) as an additional level."""
    import pv_fuzzy as fz
    if ss_res is None or not len(getattr(ss_res, "classes", [])):
        return pd.DataFrame()
    return _detected_rows(ss_res.classes, ss_res.events, "det_P10", fz.FuzzyConfig())


# ============================================================================ scores
def _P(X: pd.DataFrame, pref: str = "p") -> np.ndarray:
    k = len(_class_names())
    return X[[f"{pref}{i}" for i in range(k)]].to_numpy(float)


def _Y(X: pd.DataFrame) -> np.ndarray:
    names = _class_names()
    return np.stack([(X["y"] == n).to_numpy(float) for n in names], 1)


def brier_rows(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return ((P - Y) ** 2).sum(1)


def _cluster_ci(X: pd.DataFrame, num: np.ndarray, den: np.ndarray, n_boot: int, seed: int, transform=None):
    """Ratio sum(num)/sum(den) with a cluster bootstrap over (placement, event_id)."""
    from pv_metrics_stats import _boot_counts, _q
    cl = pd.MultiIndex.from_frame(X[CLUSTER].astype(str)).factorize()[0]
    ncl = int(cl.max()) + 1
    N = np.bincount(cl, weights=num, minlength=ncl)
    Dn = np.bincount(cl, weights=den, minlength=ncl)
    f = transform or (lambda v: v)
    est = float(f(N.sum() / max(Dn.sum(), 1e-12)))
    Cb = _boot_counts(ncl, n_boot, np.random.default_rng(seed))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = f((Cb @ N) / np.where(Cb @ Dn > 0, Cb @ Dn, np.nan))
    lo, hi = _q(boot)
    return est, lo, hi, ncl


def murphy(P: np.ndarray, Y: np.ndarray, n_bins: int = 10) -> dict:
    """Multiclass Murphy decomposition, one-vs-rest per class, summed over classes."""
    edges = np.linspace(0, 1, n_bins + 1)
    rel = res = unc = wbv = 0.0
    N = len(P)
    for k in range(P.shape[1]):
        p, o = P[:, k], Y[:, k]
        ob = o.mean()
        unc += ob * (1 - ob)
        b = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
        for j in range(n_bins):
            m = b == j
            if not m.any():
                continue
            nb, pb, oj = m.sum(), p[m].mean(), o[m].mean()
            rel += nb / N * (pb - oj) ** 2
            res += nb / N * (oj - ob) ** 2
            # within-bin term: (1/N) sum (p - pb)^2 - 2 (p - pb)(o - oj), exact for the binned identity
            wbv += (((p[m] - pb) ** 2).sum() - 2 * ((p[m] - pb) * (o[m] - oj)).sum()) / N
    bs = float(brier_rows(P, Y).mean())
    return dict(BS=bs, REL=float(rel), RES=float(res), UNC=float(unc), WBV=float(wbv),
                check=float(rel - res + unc + wbv - bs))


def reliability_curve(P: np.ndarray, Y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    conf = P.max(1)
    acc = (P.argmax(1) == Y.argmax(1)).astype(float)
    for kind, p, o in (("top-label", conf, acc), ("one-vs-rest", P.ravel(), Y.ravel())):
        b = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
        for j in range(n_bins):
            m = b == j
            rows.append(dict(kind=kind, bin=j, lo=edges[j], hi=edges[j + 1], n=int(m.sum()),
                             mean_p=float(p[m].mean()) if m.any() else np.nan,
                             freq=float(o[m].mean()) if m.any() else np.nan))
    return pd.DataFrame(rows)


def _scores(X: pd.DataFrame, clim: np.ndarray, cfg: BrierConfig) -> dict:
    P, Y = _P(X), _Y(X)
    b = brier_rows(P, Y)
    bc = brier_rows(np.broadcast_to(clim, P.shape), Y)
    one = np.ones(len(X))
    est, lo, hi, ncl = _cluster_ci(X, b, one, cfg.n_boot, cfg.seed)
    bss, blo, bhi, _ = _cluster_ci(X, b, bc, cfg.n_boot, cfg.seed, transform=lambda v: 1 - v)
    Cr = _P(X, "c")
    crisp = float(brier_rows(Cr, Y).mean()) if np.isfinite(Cr).all() else np.nan
    acc = float(np.mean(P.argmax(1) == Y.argmax(1)))
    return {"N": len(X), "Events": ncl, "Share correct (argmax)": acc, "Brier": est, "Brier CI low": lo,
            "Brier CI high": hi, "Brier, climatology": float(bc.mean()), "BSS": bss, "BSS CI low": blo,
            "BSS CI high": bhi, "Brier, uniform": 1 - 1 / P.shape[1], "Brier, crisp one-hot": crisp}


# ============================================================================ orchestration
def run_brier(fx_res, ss_res=None, cfg: Optional[BrierConfig] = None, out_dir: Optional[str] = "results/brier",
              fig_dir: Optional[str] = "results/figures", include_p10: bool = False) -> BrierResult:
    """include_p10=True adds the section-10 detections (``ss_res``) as a separate level; by default
    S0 of section 12 is used, which is the same detector on the same placements."""
    cfg = cfg or BrierConfig()
    cfgs = configs_from_fixes(fx_res)
    parts = [oracle_rows(fx_res, cfgs), detected_rows(fx_res, cfgs), p10_rows(ss_res) if include_p10 else pd.DataFrame()]
    R = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame()
    res = BrierResult(rows=R, meta=dict(levels=[l for l in LEVELS if len(R) and l in set(R["level"])],
                                        n_bins=cfg.n_bins, n_boot=cfg.n_boot,
                                        calibrated_rules="calibrated" in cfgs))
    if not len(R):
        return res
    res.tables, res.reliability = build_tables(res, cfg, fx_res)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        R.to_csv(os.path.join(out_dir, "brier_rows.csv"), index=False)
        res.reliability.to_csv(os.path.join(out_dir, "brier_reliability.csv"), index=False)
        for k, t in res.tables.items():
            t.to_csv(os.path.join(out_dir, f"brier_{k}.csv"), index=False)
    if fig_dir:
        plot_all(res, fig_dir)
    return res


def build_tables(res: BrierResult, cfg: BrierConfig, fx_res=None):
    import pv_semisynth_gen as ssg
    R = res.rows
    names = _class_names()
    long, mur, rel = [], [], []
    for lev in [l for l in LEVELS if l in set(R["level"])]:
        X = R[R["level"] == lev]
        Y = _Y(X)
        clim = Y.mean(0)                                   # climatology of the evaluated set
        order = [s for s in ssg.SCENARIOS if s in set(X["scenario"])]
        for s in order + ["all"]:
            g = X if s == "all" else X[X["scenario"] == s]
            if len(g) < cfg.min_rows:
                continue
            long.append({"Level": LEVELS[lev], "Scenario": ALL_ROW if s == "all" else _scen_title(s),
                         **_scores(g, clim, cfg)})
        P = _P(X)
        m = murphy(P, Y, cfg.n_bins)
        mur.append({"Level": LEVELS[lev], "N": len(X), "Brier": m["BS"], "Reliability": m["REL"],
                    "Resolution": m["RES"], "Uncertainty": m["UNC"], "Within-bin term": m["WBV"],
                    "Identity residual": m["check"]})
        rc = reliability_curve(P, Y, cfg.n_bins)
        rel.append(rc.assign(level=lev))
    L = pd.DataFrame(long)
    T = {"brier_long": L, "murphy": pd.DataFrame(mur)}
    # wide table for Results: share correct (existing definition where available) + Brier + baseline
    wide = None
    if len(L):
        scen = [ssg.SCENARIOS[s].title for s in ssg.SCENARIOS] + [ALL_ROW]
        wide = pd.DataFrame({"Scenario": [s for s in scen if s in set(L["Scenario"])]})
        base = None
        old = (getattr(fx_res, "tables", {}) or {}).get("classification") if fx_res is not None else None
        for lev in [l for l in LEVELS if l in set(R["level"])]:
            g = L[L["Level"] == LEVELS[lev]].set_index("Scenario")
            if lev.startswith("oracle") and "N" not in wide:
                wide["N (oracle)"] = wide["Scenario"].map(g["N"])
            acc = g["Share correct (argmax)"]
            if old is not None and LEVELS[lev] in old.columns:       # keep the section-12 definition of the share
                acc = old.set_index("Scenario")[LEVELS[lev]]
            wide[f"{SHORT[lev]}: share"] = wide["Scenario"].map(acc)
            wide[f"{SHORT[lev]}: BS"] = wide["Scenario"].map(g["Brier"])
            if base is None and lev.startswith("oracle"):
                base = g["Brier, climatology"]
        if base is not None:
            wide["BS climatology (oracle)"] = wide["Scenario"].map(base)
        T["classification_brier"] = wide
    return T, pd.concat(rel, ignore_index=True) if rel else pd.DataFrame()


# ============================================================================ display / figures / export
def show(res: BrierResult, digits: int = 3):
    try:
        from IPython.display import display
    except Exception:                                   # pragma: no cover
        display = print
    for k in ("classification_brier", "brier_long", "murphy"):
        if len(res.tables.get(k, [])):
            print(TITLES[k]); display(res.tables[k].round(digits))


def plot_all(res: BrierResult, fig_dir: Optional[str] = "results/figures") -> Dict[str, object]:
    import matplotlib.pyplot as plt
    figs = {}
    rc = res.reliability
    levs = [l for l in LEVELS if len(rc) and l in set(rc["level"])]
    if not levs:
        return figs
    fig, axes = plt.subplots(2, len(levs), figsize=(3.1 * len(levs), 5.8), squeeze=False)
    for j, lev in enumerate(levs):
        for i, kind in enumerate(("top-label", "one-vs-rest")):
            ax = axes[i][j]
            g = rc[(rc["level"] == lev) & (rc["kind"] == kind) & (rc["n"] > 0)]
            ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--")
            ax.plot(g["mean_p"], g["freq"], marker="o", ms=4, color="#1f4e79")
            ax2 = ax.twinx()
            ax2.bar((g["lo"] + g["hi"]) / 2, g["n"], width=0.08, alpha=0.2, color="grey")
            ax2.set_yticks([])
            ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
            ax.set_title(f"{SHORT[lev]} ({kind})", fontsize=8)
            if i == 1:
                ax.set_xlabel("Forecast probability", fontsize=8)
            if j == 0:
                ax.set_ylabel("Observed frequency" if kind == "one-vs-rest" else "Accuracy", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle("Reliability diagrams of the fuzzy layer (bars: number of items per bin)", fontsize=9)
    fig.tight_layout()
    figs["reliability"] = fig
    M = res.tables.get("murphy", pd.DataFrame())
    if len(M):
        fig2, ax = plt.subplots(figsize=(1.4 * len(M) + 2.5, 3.2))
        x = np.arange(len(M)); w = 0.2
        for i, (c, col) in enumerate((("Brier", "#1f4e79"), ("Reliability", "#c55a11"),
                                      ("Resolution", "#548235"), ("Uncertainty", "#7f7f7f"))):
            ax.bar(x + (i - 1.5) * w, M[c], w, label=c, color=col)
        lab = {v: SHORT[k] for k, v in LEVELS.items()}
        ax.set_xticks(x); ax.set_xticklabels([lab.get(l, l) for l in M["Level"]], fontsize=8)
        ax.set_ylabel("Score"); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7, ncol=4, frameon=False)
        ax.set_title("Murphy decomposition: BS = REL - RES + UNC (+ within-bin term)", fontsize=9)
        fig2.tight_layout()
        figs["murphy"] = fig2
    if fig_dir:
        os.makedirs(fig_dir, exist_ok=True)
        for k, f in figs.items():
            f.savefig(os.path.join(fig_dir, f"fig_brier_{k}.png"), dpi=200, bbox_inches="tight")
    return figs


def _fmt_ci(t: pd.DataFrame, col: str) -> pd.Series:
    return [f"{v:.3f} [{a:.3f}, {b:.3f}]" if np.isfinite(v) else "--"
            for v, a, b in zip(t[col], t[f"{col} CI low"], t[f"{col} CI high"])]


def export_latex(res: BrierResult, out_dir: str = "results/brier") -> Dict[str, str]:
    import pv_semisynth_eval as sse
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for k, t in res.tables.items():
        if not len(t):
            continue
        tt = t.copy()
        if k == "brier_long":
            tt["Brier [95% CI]"] = _fmt_ci(tt, "Brier"); tt["BSS [95% CI]"] = _fmt_ci(tt, "BSS")
            tt = tt[["Level", "Scenario", "N", "Events", "Share correct (argmax)", "Brier [95% CI]",
                     "Brier, climatology", "BSS [95% CI]", "Brier, crisp one-hot"]]
        tex = sse.df_to_latex(tt, TITLES[k] + ".", f"tab:brier_{k}", digits=3)
        p = os.path.join(out_dir, f"brier_{k}.tex")
        with open(p, "w", encoding="utf-8") as f:
            f.write(tex)
        paths[k] = p
    return paths


def zip_outputs(out_dir: str = "results/brier", fig_dir: str = "results/figures", name: str = "brier_results.zip") -> str:
    z = os.path.join(out_dir, name)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(os.listdir(out_dir)):
            if f.endswith((".tex", ".csv")):
                zf.write(os.path.join(out_dir, f), f)
        if fig_dir and os.path.isdir(fig_dir):
            for f in sorted(os.listdir(fig_dir)):
                if f.startswith("fig_brier_") and f.endswith(".png"):
                    zf.write(os.path.join(fig_dir, f), f)
    return z
