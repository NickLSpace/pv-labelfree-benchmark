"""
Component ablation of SS-PI-STGNN: graph x physics (2 x 2), graph prior, shuffled graph, alpha_ph
(independent, optional module; notebook section 25).  Existing modules and checkpoints are not modified.

Variants (same architecture, hyper-parameters, data split and training budget as the frozen model):
    A    full model: multi-view graph, physical edge prior, alpha_ph = 0.5 (default); the frozen models of
         section 10 are reused when passed in ``base_models``
    B    graph, no physics term (alpha_ph = 0)
    C    no graph (self-loops only, no message passing), physics term
    D    no graph, no physics term
    E    graph without the physical edge prior (edge_phys_logit = 0)
    F    shuffled graph: PV node identities permuted in the edge list (same degree sequence and edge types)
    G10  alpha_ph = 10
    G100 alpha_ph = 100
Every variant is trained once per seed, frozen (own checkpoint ``stgnn_ablation_<variant>_<seed>.pt``) and
evaluated with ``pv_semisynth_eval.run_semisynthetic`` on the same placements (detection only), plus the
test MAE on the real 2023 data.  Pre-specified paired comparisons vs A (recall, F1) with cluster bootstrap,
permutation p-values and Holm correction.  2 x 2 main effects of graph and physics are reported from the
A-D cells.

Typical notebook use (after section 10):

    import pv_ablation_components as pac
    abl = pac.train_variants(D, C, seeds=train_seeds, cache_dir="results/cache", device=DEVICE,
                             base_models=ss_models)
    abl_res = pac.run_ablation(D, C, abl, placement_seeds=PLACEMENT_SEEDS, out_dir="results/ablation")
    pac.show(abl_res); pac.plot_all(abl_res); pac.export_latex(abl_res)
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import time
import zipfile
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

BOUNDARY = "2023-01-01"
DEFAULT_ALPHA = 0.5


@dataclass(frozen=True)
class Variant:
    key: str
    label: str
    graph: str = "full"          # full | none | no_prior | shuffled
    alpha_phys: float = DEFAULT_ALPHA


VARIANTS = {v.key: v for v in [
    Variant("A", "A: graph + physics (full model)"),
    Variant("B", "B: graph, no physics (alpha_ph = 0)", alpha_phys=0.0),
    Variant("C", "C: no graph, physics", graph="none"),
    Variant("D", "D: no graph, no physics", graph="none", alpha_phys=0.0),
    Variant("E", "E: graph without physical prior", graph="no_prior"),
    Variant("F", "F: shuffled graph", graph="shuffled"),
    Variant("G10", "G10: alpha_ph = 10", alpha_phys=10.0),
    Variant("G100", "G100: alpha_ph = 100", alpha_phys=100.0),
]}
COMPARISONS = [(f"{k} vs A", k, "A") for k in ("B", "C", "D", "E", "F", "G10", "G100")]


def _log(*a):
    print(time.strftime("%H:%M:%S"), "[ablation]", *a, flush=True)


# ============================================================================ graphs
def make_graph(g, mode: str, seed: int = 0):
    """Modified copy of the PVGraph (node set, node types and meta unchanged)."""
    n_nodes = len(g.node_names)
    if mode == "full":
        return g
    if mode == "none":
        ii = np.arange(n_nodes)
        return dataclasses.replace(g, edge_index=np.stack([ii, ii]).astype(np.asarray(g.edge_index).dtype),
                                   edge_type=np.zeros(n_nodes, dtype=np.asarray(g.edge_type).dtype),
                                   edge_weight=np.ones(n_nodes, dtype=np.float32),
                                   edge_phys_logit=np.zeros(n_nodes, dtype=np.float32))
    if mode == "no_prior":
        return dataclasses.replace(g, edge_phys_logit=np.zeros_like(np.asarray(g.edge_phys_logit)))
    if mode == "shuffled":
        n_pv = int(g.meta["n_pv"])
        perm = np.arange(n_nodes)
        perm[:n_pv] = np.random.default_rng(seed + 9001).permutation(n_pv)
        ei = perm[np.asarray(g.edge_index)]
        return dataclasses.replace(g, edge_index=ei)
    raise ValueError(mode)


def variant_C(C: dict, v: Variant, seed: int = 0) -> dict:
    return dict(C, graph_mv=make_graph(C["graph_mv"], v.graph, seed))


def checkpoint_path(cache_dir: str, key: str, seed: int) -> str:
    return os.path.join(cache_dir, f"stgnn_ablation_{key}_{seed}.pt")


# ============================================================================ training
def train_one(D, C, v: Variant, seed: int, window=48, hidden=32, epochs=15, train_stride=1, device=None,
              save_to: Optional[str] = None):
    import pv_semisynth_eval as sse
    from pv_physics_graph import data_signature
    from pv_stgnn_unsupervised import UnsupervisedSTGNN
    C2 = variant_C(C, v)
    kw = sse.pipe_kwargs(D, C2, "multiview", window, hidden, seed, device)
    g = kw.pop("graph")
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        pipe = UnsupervisedSTGNN(D["df"], g, D["phys"], alpha_phys=v.alpha_phys, **kw)
        pipe.split(BOUNDARY, val_fraction=0.1)
        pipe.fit(epochs=epochs, batch_size=64, patience=3, train_stride=train_stride, verbose=False)
        pipe.calibrate(q=0.995, cal_stride=2)
    ck = sse.make_checkpoint(pipe, dict(variant="multiview", ablation=v.key, graph_mode=v.graph,
                                        alpha_phys=v.alpha_phys, seed=seed, window=window, hidden=hidden,
                                        epochs=epochs, train_stride=train_stride, train_time_s=round(time.time() - t0, 1),
                                        **data_signature(D, BOUNDARY)))
    if save_to:
        sse.save_checkpoint(ck, save_to)
    return sse.FrozenSTGNN(ck, D, C2, "multiview", window, hidden, seed, device, source=f"ablation {v.key} (trained)")


def train_variants(D, C, seeds: Sequence[int] = (0,), variants: Sequence[str] = tuple(VARIANTS),
                   cache_dir: str = "results/cache", window=48, hidden=32, epochs=15, train_stride=1, device=None,
                   base_models: Optional[dict] = None) -> Dict[str, dict]:
    """{variant: {seed: FrozenSTGNN}}; A reuses ``base_models`` (frozen models of section 10) when given."""
    import torch
    import pv_semisynth_eval as sse
    out = {}
    for key in variants:
        v = VARIANTS[key]
        C2 = variant_C(C, v)
        ms = {}
        for s in seeds:
            if key == "A" and base_models and s in base_models:
                ms[s] = base_models[s]; continue
            p = checkpoint_path(cache_dir, key, s)
            m = None
            if os.path.exists(p):
                ck = torch.load(p, map_location="cpu", weights_only=False)
                st, why = sse.check_checkpoint(ck, D, C2, "multiview")
                if st not in ("incompatible", "data"):
                    m = sse.FrozenSTGNN(ck, D, C2, "multiview", window, hidden, s, device,
                                        source=f"checkpoint {os.path.basename(p)}")
                else:
                    _log(f"{os.path.basename(p)}: {why}; retraining")
            if m is None:
                _log(f"variant {key}, seed {s}: training ({epochs} epochs)")
                m = train_one(D, C, v, s, window, hidden, epochs, train_stride, device, p)
            ms[s] = m
            _log(f"variant {key}, seed {s}: {m.source}, sha256[:16] = {m.fingerprint()}")
        out[key] = ms
    return out


# ============================================================================ evaluation
@dataclass
class AblationResult:
    events: pd.DataFrame
    summary: pd.DataFrame
    mae: pd.DataFrame
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def _test_mae(mdl, D) -> dict:
    pipe = mdl.build(D["df"], D["phys"])
    e = pipe.node_errors("test")
    out = {}
    for k, mk in (("forecast", "mask_f"), ("recon", "mask_r"), ("physics", "mask_f")):
        x, m = e[k], e[mk]
        out[f"{k}_MAE_pct_rated"] = float(x[m].mean() * 100) if m.any() else np.nan
    del pipe
    return out


def run_ablation(D, C, variant_models: Dict[str, dict], placement_seeds: Sequence[int] = (0, 1, 2),
                 n_boot: int = 2000, n_perm: int = 2000, alpha: float = 0.05,
                 out_dir: Optional[str] = "results/ablation") -> AblationResult:
    import pv_semisynth_eval as sse
    import pv_semisynth_sensitivity as sss
    t0 = time.time()
    E_all, S_all, M_all = [], [], []
    for key, models in variant_models.items():
        v = VARIANTS[key]
        C2 = variant_C(C, v)
        fps = {s: m.fingerprint() for s, m in models.items()}
        with contextlib.redirect_stdout(io.StringIO()):
            r = sse.run_semisynthetic(D, C2, models, placement_seeds=placement_seeds, estimators=(), A=None,
                                      cache_dir=None, keep_examples=False)
        E = r.events.assign(variant=key, label=v.label)
        E_all.append(E)
        for s in models:
            e, fa = E[E["model_seed"] == s], r.false_alarms[r.false_alarms["model_seed"] == s]
            S_all.append(dict(variant=key, label=v.label, model_seed=s, **sss.summarise(e, fa, [])))
            M_all.append(dict(variant=key, label=v.label, model_seed=s, **_test_mae(models[s], D)))
        assert all(models[s].fingerprint() == fps[s] for s in models), "weights changed"
        _log(f"variant {key}: {len(models)} seeds evaluated ({time.time() - t0:.0f}s)")
    res = AblationResult(events=pd.concat(E_all, ignore_index=True), summary=pd.DataFrame(S_all),
                         mae=pd.DataFrame(M_all),
                         meta=dict(placements=list(placement_seeds), variants=list(variant_models),
                                   seeds={k: list(m) for k, m in variant_models.items()},
                                   train_time_s={k: {s: m.ckpt["meta"].get("train_time_s") for s, m in ms.items()}
                                                 for k, ms in variant_models.items()},
                                   n_boot=n_boot, n_perm=n_perm, alpha=alpha, seconds=round(time.time() - t0)))
    res.tables = build_tables(res)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        res.events.to_csv(os.path.join(out_dir, "ablation_events.csv"), index=False)
        for k, t in res.tables.items():
            t.to_csv(os.path.join(out_dir, f"ablation_{k}.csv"), index=False)
    return res


def build_tables(res: AblationResult) -> Dict[str, pd.DataFrame]:
    import pv_metrics_stats as pms
    import pv_fixes_eval as fx
    T = {}
    order = {k: i for i, k in enumerate(VARIANTS)}
    S = res.summary
    num = [c for c in S.columns if c not in ("variant", "label", "model_seed") and pd.api.types.is_numeric_dtype(S[c])]
    A = S.groupby(["variant", "label"])[num].agg(["mean", "std"])
    rows = []
    for (k, lab), r in A.iterrows():
        d = {"Variant": lab, "Seeds": int(S[S["variant"] == k]["model_seed"].nunique())}
        for c in ("recall", "precision", "F1", "clean_fa", "delay_h", "R_partial_loss", "R_outage", "R_shading",
                  "R_clipping", "R_overgen", "R_lowlight", "R_ghi_shift"):
            if (c, "mean") in r:
                nm = fx._COLS.get(c, fx.SCN_TITLE.get(c[2:], c) if c.startswith("R_") else c)
                d[nm] = r[(c, "mean")]
                if c in ("recall", "F1"):
                    d[nm + " (SD)"] = r[(c, "std")]
        d["_o"] = order[k]
        rows.append(d)
    T["detection"] = pd.DataFrame(rows).sort_values("_o").drop(columns="_o").reset_index(drop=True)
    M = res.mae.groupby(["variant", "label"])[[c for c in res.mae.columns if c.endswith("pct_rated")]].mean()
    M = M.reset_index(); M["_o"] = M["variant"].map(order)
    T["test_mae"] = M.sort_values("_o").drop(columns=["_o", "variant"]).rename(columns={
        "label": "Variant", "forecast_MAE_pct_rated": "Forecast MAE, % rated", "recon_MAE_pct_rated":
            "Reconstruction MAE, % rated", "physics_MAE_pct_rated": "Physics residual MAE, % rated"})
    # 2 x 2 main effects (mean over seeds)
    rc = S.groupby("variant")[["recall", "F1"]].mean()
    if {"A", "B", "C", "D"} <= set(rc.index):
        eff = []
        for met in ("recall", "F1"):
            a, b, c, d = (rc.loc[x, met] for x in "ABCD")
            eff.append({"Metric": met, "Graph effect ((A+B)-(C+D))/2": (a + b - c - d) / 2,
                        "Physics effect ((A+C)-(B+D))/2": (a + c - b - d) / 2,
                        "Interaction ((A-B)-(C-D))/2": ((a - b) - (c - d)) / 2})
        T["factorial_2x2"] = pd.DataFrame(eff)
    # paired comparisons vs A
    E = pms._det_frame(res.events.assign(method=res.events["variant"])) if len(res.events) else pd.DataFrame()
    rows = []
    for name, a, b in COMPARISONS:
        if len(E) and a in set(E["method"]) and b in set(E["method"]):
            Ea, Eb = E[E["method"] == a], E[E["method"] == b]
            for met in ("Recall", "F1"):
                t = pms.paired_test(Ea, Eb, ["placement", "model_seed", "event_id"], met,
                                    res.meta.get("n_boot", 2000), res.meta.get("n_perm", 2000))
                if t.get("n"):
                    rows.append({"Comparison": f"{VARIANTS[a].label} vs A", "Metric": met, "N": t["n"],
                                 "Variant": t["a"], "Full model": t["b"], "Delta": t["d"], "CI low": t["lo"],
                                 "CI high": t["hi"], "p (permutation)": t["p"]})
    P = pd.DataFrame(rows)
    if len(P):
        P["p (Holm)"] = pms.holm(P["p (permutation)"])
        al = res.meta.get("alpha", 0.05)
        P["Result"] = ["no difference shown" if not (r["p (Holm)"] < al and (r["CI low"] > 0 or r["CI high"] < 0))
                       else ("variant better" if r["Delta"] > 0 else "full model better") for _, r in P.iterrows()]
    T["paired"] = P
    T["design"] = pd.DataFrame([{"Variant": v.label, "Graph": v.graph, "alpha_ph": v.alpha_phys,
                                 "Seeds": len(res.meta["seeds"].get(k, [])),
                                 "Training time per seed, s": np.nanmean([x for x in res.meta["train_time_s"]
                                                                         .get(k, {}).values() if x is not None]
                                                                        or [np.nan])}
                                for k, v in VARIANTS.items() if k in res.meta["variants"]])
    return T


# ============================================================================ display / figures / export
TITLES = {
    "design": "Component ablation: variants",
    "detection": "Component ablation: detection on semi-synthetic data (mean over seeds)",
    "factorial_2x2": "Component ablation: 2 x 2 main effects of graph and physics",
    "test_mae": "Component ablation: test MAE on the real 2023 data",
    "paired": "Component ablation: paired comparisons with the full model (Holm-adjusted)",
}


def show(res: AblationResult, digits: int = 3):
    try:
        from IPython.display import display
    except Exception:                                                     # pragma: no cover
        display = print
    for k in TITLES:
        t = res.tables.get(k)
        if t is not None and len(t):
            print(TITLES[k]); display(t.round(digits))


def plot_all(res: AblationResult, fig_dir: Optional[str] = "results/figures") -> Dict[str, object]:
    import matplotlib.pyplot as plt
    figs = {}
    S = res.summary
    if len(S):
        order = [k for k in VARIANTS if k in set(S["variant"])]
        fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
        for a_, met, ttl in ((ax[0], "recall", "Recall (main events)"), (ax[1], "F1", "F1")):
            g = S.groupby("variant")[met]
            m, sd = g.mean().reindex(order), g.std().reindex(order).fillna(0)
            a_.bar(range(len(order)), m, yerr=sd, capsize=3,
                   color=["#1f4e79" if k == "A" else "#9dc3e6" for k in order])
            a_.set_xticks(range(len(order))); a_.set_xticklabels(order)
            a_.set_title(ttl, fontsize=9); a_.grid(axis="y", alpha=0.3); a_.set_ylim(0, 1)
        fig.suptitle("Component ablation (mean and SD over seeds)", fontsize=10)
        fig.tight_layout(); figs["detection"] = fig
        sc = [c for c in S.columns if c.startswith("R_")]
        if sc:
            import pv_fixes_eval as fx
            M = S.groupby("variant")[sc].mean().reindex(order)
            fig2, ax2 = plt.subplots(figsize=(max(7.5, 0.85 * len(sc) + 1.5), 3.8))
            im = ax2.imshow(M.to_numpy(float), vmin=0, vmax=1, cmap="Blues", aspect="auto")
            ax2.set_yticks(range(len(order))); ax2.set_yticklabels(order)
            ax2.set_xticks(range(len(sc)))
            def _lab(c):
                k = c[2:]
                if k.isdigit():
                    return f"Strength {k} %\n(all types)"
                return fx.SCN_TITLE.get(k, k).replace(" (", "\n(")
            ax2.set_xticklabels([_lab(c) for c in sc], fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    v = M.iat[i, j]
                    if np.isfinite(v):
                        ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                                 color="white" if v > 0.6 else "black")
            fig2.colorbar(im, ax=ax2, fraction=0.03); ax2.set_title("Recall by scenario", fontsize=9)
            fig2.tight_layout(); figs["scenarios"] = fig2
    if fig_dir:
        os.makedirs(fig_dir, exist_ok=True)
        for k, f in figs.items():
            f.savefig(os.path.join(fig_dir, f"fig_ablation_{k}.png"), dpi=200, bbox_inches="tight")
    return figs


def export_latex(res: AblationResult, out_dir: str = "results/ablation") -> Dict[str, str]:
    import pv_semisynth_eval as sse
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for k, t in res.tables.items():
        if t is None or not len(t):
            continue
        p = os.path.join(out_dir, f"ablation_{k}.tex")
        with open(p, "w", encoding="utf-8") as f:
            f.write(sse.df_to_latex(t, TITLES.get(k, k) + ".", f"tab:ablation_{k}", digits=3))
        paths[k] = p
    return paths


def zip_outputs(out_dir: str = "results/ablation", fig_dir: str = "results/figures",
                name: str = "ablation_results.zip") -> str:
    z = os.path.join(out_dir, name)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(os.listdir(out_dir)):
            if f.endswith((".tex", ".csv")):
                zf.write(os.path.join(out_dir, f), f)
        if fig_dir and os.path.isdir(fig_dir):
            for f in sorted(os.listdir(fig_dir)):
                if f.startswith("fig_ablation_") and f.endswith(".png"):
                    zf.write(os.path.join(fig_dir, f), f)
    return z
