"""Server run of the SS-PI-STGNN notebook on several GPUs (default: 4 x RTX 3090, hidden = 64).

Independent add-on: none of the existing modules or notebooks is modified, and the notebooks work
without this file.  It provides

* a small state store (pickled results that are passed between the split notebooks);
* GPU jobs that train every frozen model once (one model per process) and warm the forward-pass
  caches that the original modules already read (file names are those of the modules, keyed by the
  weight fingerprint; a cache miss only costs time, it never changes a result);
* two partial evaluations with exact merges: section 10 by event placement and section 25 by
  (variant, model seed).  The merged objects equal the sequential ones (tests/server_merge_test.py);
* helpers that are needed because some functions do not expose ``hidden``.

Model training does not depend on the beta1 estimator (SPS / Kalman filter), and sections 10-18, 20,
22, 23 and 25 do not read it either (sections 10, 18 and 20 evaluate both estimators internally).
They are therefore computed once in ``<root>/shared`` and used by both estimator runs; only
sections 1-9, 19 and the tables of section 24 are computed per estimator (``<root>/est_<name>``).

Command line (used by pv_server_run.py):
    python server/pv_server.py job --name train_s5 --kw '{"variant": "multiview", "seed": 0}'
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
import pickle
import shutil
import sys
import time
from dataclasses import replace
from typing import Dict, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
for _p in (CODE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BOUNDARY = "2023-01-01"
DEFAULT_SEEDS = (0, 1, 42, 77, 4700)
DEFAULT_PLACEMENTS = (0, 1, 2)
ABL_VARIANTS = ("A", "B", "C", "D", "E", "F", "G10", "G100")
FCM_TRAINED = ("fcm_hard", "fcm_soft")
MM_VARIANTS = ("mm_early", "mm_graph")
SF_KINDS = ("main", "noplus", "sigcal")
PARTS = os.path.join("results", "server_parts")
MODAL_INPUTS = "server_modal_inputs.pkl"


def _log(*a):
    print(time.strftime("%H:%M:%S"), "[server]", *a, flush=True)


# ============================================================================ run parameters (environment)
def env_list(name: str, default: Sequence[int]) -> list:
    v = os.environ.get(name, "").strip()
    return [int(x) for x in v.replace(" ", "").split(",") if x != ""] if v else list(default)


def params() -> dict:
    root = os.path.abspath(os.path.expanduser(os.environ.get("PV_SERVER_ROOT", "runs/h64")))
    return dict(root=root, shared=os.path.join(root, "shared"),
                hidden=int(os.environ.get("PV_HIDDEN", "64")), epochs=int(os.environ.get("PV_EPOCHS", "15")),
                train_stride=int(os.environ.get("PV_TRAIN_STRIDE", "1")),
                seeds=env_list("PV_TRAIN_SEEDS", DEFAULT_SEEDS), placements=env_list("PV_PLACEMENTS", DEFAULT_PLACEMENTS),
                device=os.environ.get("PV_DEVICE") or None, fixture=os.environ.get("PV_FIXTURE") == "1")


def limit_threads(n: Optional[int] = None):
    """Caps torch threads (run_pipeline.run_variant calls torch.set_num_threads(os.cpu_count()), which
    oversubscribes the CPU when 16 processes share the server)."""
    import torch
    n = int(n or os.environ.get("OMP_NUM_THREADS") or 2)
    torch.set_num_threads(n)
    if not getattr(torch, "_pv_server_capped", False):
        _orig = torch.set_num_threads
        torch.set_num_threads = lambda k: _orig(min(int(k), n))
        torch._pv_server_capped = True
    torch.backends.cudnn.benchmark = False
    return n


def device() -> str:
    import torch
    return os.environ.get("PV_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================ state store
_STATE = {"shared": None, "est": None}


def configure(shared_root: str, est_root: Optional[str] = None):
    _STATE["shared"] = os.path.abspath(shared_root)
    _STATE["est"] = os.path.abspath(est_root) if est_root else None


def _state_dir(scope: str) -> str:
    root = _STATE.get(scope) or (params()["shared"] if scope == "shared" else None)
    if root is None:
        raise RuntimeError(f"state scope {scope!r} is not configured")
    return os.path.join(root, "results", "state")


def atomic_pickle(obj, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def save(name: str, obj, scope: str = "shared") -> str:
    p = os.path.join(_state_dir(scope), f"{name}.pkl")
    atomic_pickle(obj, p)
    _log(f"state saved: {name} ({scope})")
    return p


def exists(name: str, scope: str = "shared") -> bool:
    return os.path.exists(os.path.join(_state_dir(scope), f"{name}.pkl"))


def load(name: str, scope: str = "shared", default=None, required: bool = False):
    p = os.path.join(_state_dir(scope), f"{name}.pkl")
    if not os.path.exists(p):
        if required:
            raise FileNotFoundError(f"{p}: run the notebook that produces {name!r} first")
        return default
    with open(p, "rb") as f:
        return pickle.load(f)


def load_dc(cache_dir: str = "results/cache"):
    with open(os.path.join(cache_dir, "data.pkl"), "rb") as f:
        D = pickle.load(f)
    with open(os.path.join(cache_dir, "clusters.pkl"), "rb") as f:
        C = pickle.load(f)
    return D, C


def load_modal_inputs(cache_dir: str = "results/cache"):
    """(M_inv, SH, KU) written by notebook 00 (None if the inverter data are missing)."""
    p = os.path.join(cache_dir, MODAL_INPUTS)
    if not os.path.exists(p):
        return None, None, None
    with open(p, "rb") as f:
        d = pickle.load(f)
    return d.get("M"), d.get("SH"), d.get("KU")


def copy_cache_for_estimator(shared_root: str, est_root: str, seeds: Optional[Sequence[int]] = None) -> int:
    """Copies data, clusters, the section-5 runs and their frozen checkpoints into <est_root>/results/cache
    (copies, not links: run_from_dataframe rewrites data.pkl).  Only finished files are copied: a section-5
    checkpoint is written before its run_<variant>_<seed>.pkl, other checkpoints are not needed here."""
    src = os.path.join(shared_root, "results", "cache")
    dst = os.path.join(est_root, "results", "cache")
    os.makedirs(dst, exist_ok=True)
    seeds = list(seeds) if seeds is not None else params()["seeds"]
    names = ["data.pkl", "clusters.pkl"]
    for v in ("baseline", "multiview"):
        for s_ in seeds:
            if os.path.exists(os.path.join(src, f"run_{v}_{s_}.pkl")):
                names += [f"run_{v}_{s_}.pkl", f"stgnn_frozen_{v}_{s_}.pt"]
    n = 0
    for f in names:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f)); n += 1
    return n


# ============================================================================ shared helpers
def anomaly_A(D, C, cache_dir: str = "results/cache", seeds: Sequence[int] = DEFAULT_SEEDS) -> Optional[dict]:
    """K-means anomaly clusters exactly as run_pipeline.stage_anomaly_sps (reference: multi-view run of the
    first seed).  Only ``A["anom"]`` is read by section 10; it does not depend on the estimator."""
    import pv_clustering as clu
    f = os.path.join(cache_dir, f"run_multiview_{list(seeds)[0]}.pkl")
    if not os.path.exists(f):
        return None
    with open(f, "rb") as fh:
        ref = pickle.load(fh)
    feat0 = clu.anomaly_event_features(ref["events"], D["df"], D["phys"], D["pv_cols"], C["wr"].regime)
    anom = clu.anomaly_clusters(feat0) if len(feat0) >= 10 else None
    return dict(anom_feat=feat0, anom=anom)


def frozen_base(D, C, seeds, cache_dir="results/cache", hidden=64, dev=None, train_missing=False):
    import pv_semisynth_eval as sse
    with contextlib.redirect_stdout(io.StringIO()):
        return sse.frozen_models(D, C, seeds=list(seeds), variant="multiview", cache_dir=cache_dir, window=48,
                                 hidden=hidden, device=dev, train_missing=train_missing)


def semisynth_reals(D, C, placements):
    import pv_semisynth_gen as ssg
    import pv_semisynth_eval as sse
    gen = ssg.GenConfig(boundary=sse.BOUNDARY)
    plans = {ps: ssg.plan_semisynthetic(D, C, seed=ps, cfg=gen) for ps in placements}
    return plans, {ps: ssg.apply_plan(D, C, p) for ps, p in plans.items()}


def sf_ablation_models(D, C, seeds=(0,), cache_dir="results/cache", epochs=15, train_stride=1, device=None,
                       sfc=None, hidden=64) -> Dict[str, dict]:
    """pv_eta_slowfast.ablation_models with ``hidden`` (the original always uses hidden = 32)."""
    import pv_eta_slowfast as psf
    sfc = sfc or psf.SFConfig()
    return {psf.SRC_NOPLUS: psf.frozen_sf_models(D, C, seeds, cache_dir, hidden=hidden, epochs=epochs,
                                                 train_stride=train_stride, sfc=replace(sfc, alpha_plus=0.0),
                                                 variant="noplus", device=device),
            psf.SRC_SIGCAL: psf.sigmoid_calibrated_models(D, C, seeds, cache_dir, hidden=hidden, epochs=epochs,
                                                          train_stride=train_stride, device=device, sfc=sfc)}


# ============================================================================ section 10: partial runs + exact merge
def semisynth_part_path(root: str, ps: int) -> str:
    return os.path.join(root, PARTS, f"semisynth_p{ps}.pkl")


def merge_semisynth(parts: Sequence, eval_cfg=None):
    """Concatenates per-placement SemiSynthResult objects in placement order and rebuilds the tables;
    equal to run_semisynthetic over all placements (rows are produced placement by placement)."""
    import pandas as pd
    import pv_semisynth_eval as sse
    eval_cfg = eval_cfg or sse.EvalConfig()
    p0 = parts[0]

    def cat(attr):
        xs = [getattr(p, attr) for p in parts if len(getattr(p, attr))]
        return pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()

    integ = p0.integrity.copy()
    if len(integ):
        ok = {}
        for p in parts:
            for r in p.integrity.itertuples():
                ok[r.model_seed] = ok.get(r.model_seed, True) and bool(r.unchanged)
        integ["unchanged"] = integ["model_seed"].map(ok).astype(bool)
    meta = dict(p0.meta)
    meta["placement_seeds"] = [ps for p in parts for ps in p.meta["placement_seeds"]]
    plans = {}
    for p in parts:
        plans.update(p.plans)
    out = sse.SemiSynthResult(events=cat("events"), classes=cat("classes"), false_alarms=cat("false_alarms"),
                              background=cat("background"), b1=cat("b1"), degradation=cat("degradation"),
                              labels=cat("labels"), plans=plans, examples=p0.examples, integrity=integ, meta=meta)
    out.tables = sse.build_tables(out, eval_cfg)
    return out


def load_or_run_semisynth(D, C, models, placement_seeds, A=None, kalman_cfg=None, cache_dir="results/semisynth",
                          root: str = "."):
    """Section 10: merge of the placement parts written by the server jobs; without them the original
    sequential run_semisynthetic."""
    import pv_semisynth_eval as sse
    paths = [semisynth_part_path(root, ps) for ps in placement_seeds]
    if all(os.path.exists(p) for p in paths):
        parts = [pickle.load(open(p, "rb")) for p in paths]
        fps = {ms: m.fingerprint() for ms, m in models.items()}
        for p in parts:
            got = dict(zip(p.integrity["model_seed"], p.integrity["sha256_16"]))
            if got != fps:
                raise ValueError(f"section 10 part {p.meta['placement_seeds']}: other model weights ({got} vs {fps})")
        out = merge_semisynth(parts)
        _log(f"section 10: merged {len(parts)} placement parts (server jobs)")
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            atomic_pickle(out, os.path.join(cache_dir, "semisynth_result.pkl"))
        return out
    _log("section 10: no server parts, sequential run")
    return sse.run_semisynthetic(D, C, models, placement_seeds=placement_seeds, estimators=("sps", "kalman"), A=A,
                                 kalman_cfg=kalman_cfg, cache_dir=cache_dir)


# ============================================================================ section 25: partial runs + exact merge
def ablation_part_path(root: str, key: str, seed: int) -> str:
    return os.path.join(root, PARTS, f"ablation_{key}_{seed}.pkl")


def merge_ablation(parts: Dict[tuple, object], variants: Sequence[str], seeds: Sequence[int],
                   placement_seeds: Sequence[int], n_boot: int = 2000, n_perm: int = 2000, alpha: float = 0.05,
                   out_dir: Optional[str] = "results/ablation"):
    """Merges per-(variant, seed) AblationResult objects; row order is restored to the sequential one
    (variant, placement, model seed; original order inside each group), then the tables are rebuilt."""
    import pandas as pd
    import pv_ablation_components as pac
    variants = [k for k in variants if all((k, s) in parts for s in seeds)]
    vr = {k: i for i, k in enumerate(variants)}
    pr = {ps: i for i, ps in enumerate(placement_seeds)}
    sr = {s: i for i, s in enumerate(seeds)}
    E = pd.concat([parts[(k, s)].events for k in variants for s in seeds], ignore_index=True)
    if len(E):
        key = (E["variant"].map(vr) * 10 ** 6 + E["placement"].map(pr) * 10 ** 3 + E["model_seed"].map(sr))
        E = E.iloc[key.argsort(kind="mergesort").to_numpy()].reset_index(drop=True)
    S = pd.concat([parts[(k, s)].summary for k in variants for s in seeds], ignore_index=True)
    M = pd.concat([parts[(k, s)].mae for k in variants for s in seeds], ignore_index=True)
    meta = dict(placements=list(placement_seeds), variants=list(variants), seeds={k: list(seeds) for k in variants},
                train_time_s={k: {s: parts[(k, s)].meta["train_time_s"][k].get(s) for s in seeds} for k in variants},
                n_boot=n_boot, n_perm=n_perm, alpha=alpha,
                seconds=int(sum(parts[(k, s)].meta.get("seconds", 0) for k in variants for s in seeds)))
    res = pac.AblationResult(events=E, summary=S, mae=M, meta=meta)
    res.tables = pac.build_tables(res)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        res.events.to_csv(os.path.join(out_dir, "ablation_events.csv"), index=False)
        for k, t in res.tables.items():
            t.to_csv(os.path.join(out_dir, f"ablation_{k}.csv"), index=False)
    return res


def load_or_run_ablation(D, C, seeds, variants, placement_seeds, out_dir="results/ablation", cache_dir="results/cache",
                         epochs=15, train_stride=1, hidden=64, device=None, base_models=None, root: str = "."):
    """Section 25: merge of the (variant, seed) parts of the server jobs; otherwise the original route
    (train_variants + run_ablation, with ``hidden``)."""
    import pv_ablation_components as pac
    paths = {(k, s): ablation_part_path(root, k, s) for k in variants for s in seeds}
    if all(os.path.exists(p) for p in paths.values()):
        parts = {ks: pickle.load(open(p, "rb")) for ks, p in paths.items()}
        _log(f"section 25: merged {len(parts)} (variant, seed) parts (server jobs)")
        return merge_ablation(parts, variants, seeds, placement_seeds, out_dir=out_dir), None
    _log("section 25: no server parts, sequential run")
    models = pac.train_variants(D, C, seeds=seeds, variants=variants, cache_dir=cache_dir, epochs=epochs,
                                train_stride=train_stride, hidden=hidden, device=device, base_models=base_models)
    return pac.run_ablation(D, C, models, placement_seeds=placement_seeds, out_dir=out_dir), models


# ============================================================================ section 24: per-estimator tables
def finalize_p20(core, rulss_res=None, rul_res=None, cfg=None, D=None, out_dir: Optional[str] = "results/eta_sf"):
    """run_p20 reads rul_res only in build_tables: the estimator-independent core (shared) plus the
    per-estimator rul_res give exactly run_p20(..., rul_res=rul_res)."""
    import pv_eta_slowfast as psf
    res = copy.deepcopy(core)
    og = core.tables.get("overgen_absorption")
    res.tables = psf.build_tables(res, rulss_res, rul_res, cfg, D)
    if og is not None:
        res.tables["overgen_absorption"] = og
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        res.rows.to_csv(os.path.join(out_dir, "eta_sf_rows.csv"), index=False)
        for k, t in res.tables.items():
            t.to_csv(os.path.join(out_dir, f"eta_sf_{k}.csv"), index=False)
    return res


# ============================================================================ jobs
class SkipJob(Exception):
    """The job is not applicable (e.g. no inverter data); the notebooks skip the section as well."""


class Ctx:
    """Job context: runs inside <root>/shared so that every relative path equals the notebook's."""

    def __init__(self):
        self.p = params()
        os.makedirs(self.p["shared"], exist_ok=True)
        os.chdir(self.p["shared"])
        self.cache = os.path.join("results", "cache")
        self.dev = device()
        self._D = self._C = None
        self._M = None

    @property
    def D(self):
        if self._D is None:
            self._D, self._C = load_dc(self.cache)
        return self._D

    @property
    def C(self):
        self.D
        return self._C

    def modal(self):
        if self._M is None:
            self._M = load_modal_inputs(self.cache)
        if self._M[0] is None:
            raise SkipJob("no inverter data (sections 15-16 are skipped by the notebooks as well)")
        return self._M

    def base(self, seeds):
        return frozen_base(self.D, self.C, seeds, self.cache, self.p["hidden"], self.dev)


def job_train_s5(ctx: Ctx, variant: str, seed: int):
    """Section 5: exactly run_pipeline.stage_stgnn for one (variant, seed): run_<variant>_<seed>.pkl and the
    frozen checkpoint stgnn_frozen_<variant>_<seed>.pt (read by sections 5-25)."""
    import run_pipeline as rp
    f = os.path.join(ctx.cache, f"run_{variant}_{seed}.pkl")
    if os.path.exists(f):
        return "cached"

    class _Args:
        pass
    a = _Args()
    a.window, a.hidden, a.epochs, a.train_stride, a.ft_days = 48, ctx.p["hidden"], ctx.p["epochs"], ctx.p["train_stride"], 30
    a.device = ctx.dev
    a.ckpt_path = os.path.join(ctx.cache, f"stgnn_frozen_{variant}_{seed}.pt")
    r = rp.run_variant(ctx.D, ctx.C, variant, seed, a)
    atomic_pickle(r, f)
    return f"trained in {r['train_time_s']:.0f}s"


def job_train_fcm(ctx: Ctx, var: str, seed: int):
    import pv_fcm_ablation as fca
    cfg = fca.AblationConfig(m=2.0, across=0.5, budgets=(0.5, 1.0, 2.0, 5.0))   # section 13.0
    wf, tf = fca.weather_fcm(ctx.D, ctx.C, cfg.m), fca.tech_fcm(ctx.D, ctx.C, cfg.m)
    Cv = fca.make_variant_C(ctx.D, ctx.C, var, wf, tf, cfg.across)
    m = fca.variant_models(ctx.D, Cv, var, [seed], ctx.cache, ctx.p["epochs"], ctx.p["train_stride"], 48,
                           ctx.p["hidden"], ctx.dev, None)[seed]
    return m.source


def job_train_mm(ctx: Ctx, var: str, seed: int):
    import pv_stgnn_multimodal as smm
    M, _, _ = ctx.modal()
    m = smm.frozen_mm_models(ctx.D, ctx.C, M, seeds=[seed], mm_variant=var, cache_dir=ctx.cache, hidden=ctx.p["hidden"],
                             epochs=ctx.p["epochs"], train_stride=ctx.p["train_stride"], device=ctx.dev)[seed]
    return m.source


def job_train_fmm(ctx: Ctx, seed: int):
    import pv_stgnn_factorized as pfm
    M, SH, KU = ctx.modal()
    m = pfm.frozen_fmm_models(ctx.D, ctx.C, M, seeds=[seed], cache_dir=ctx.cache, hidden=ctx.p["hidden"],
                              epochs=ctx.p["epochs"], train_stride=ctx.p["train_stride"], device=ctx.dev,
                              fmm_cfg=pfm.FMMConfig(epochs=8, stride=3), S=SH, K=KU)[seed]   # section 16.0
    return m.source


def job_train_masked(ctx: Ctx, seed: int):
    import pv_absorption_fix as paf
    m = paf.frozen_masked_models(ctx.D, ctx.C, seeds=[seed], cache_dir=ctx.cache, hidden=ctx.p["hidden"],
                                 epochs=ctx.p["epochs"], train_stride=ctx.p["train_stride"], device=ctx.dev)[seed]
    return m.source


def job_train_sf(ctx: Ctx, kind: str, seed: int):
    import pv_eta_slowfast as psf
    sfc = psf.SFConfig()                                                   # section 24.0
    kw = dict(hidden=ctx.p["hidden"], epochs=ctx.p["epochs"], train_stride=ctx.p["train_stride"], device=ctx.dev)
    if kind == "main":
        m = psf.frozen_sf_models(ctx.D, ctx.C, [seed], ctx.cache, sfc=sfc, variant="main", **kw)[seed]
    elif kind == "noplus":
        m = psf.frozen_sf_models(ctx.D, ctx.C, [seed], ctx.cache, sfc=replace(sfc, alpha_plus=0.0), variant="noplus",
                                 **kw)[seed]
    else:
        m = psf.sigmoid_calibrated_models(ctx.D, ctx.C, [seed], ctx.cache, sfc=sfc, **kw)[seed]
    return m.source


def job_train_abl(ctx: Ctx, key: str, seed: int):
    import pv_ablation_components as pac
    m = pac.train_variants(ctx.D, ctx.C, seeds=[seed], variants=[key], cache_dir=ctx.cache, epochs=ctx.p["epochs"],
                           train_stride=ctx.p["train_stride"], hidden=ctx.p["hidden"], device=ctx.dev)[key][seed]
    return m.source


def job_eval_s10(ctx: Ctx, ps: int):
    """Section 10 for one placement (all frozen models, SPS and Kalman filter)."""
    import pv_kalman as kf_mod
    import pv_semisynth_eval as sse
    models = ctx.base(ctx.p["seeds"])
    A = anomaly_A(ctx.D, ctx.C, ctx.cache, ctx.p["seeds"])
    r = sse.run_semisynthetic(ctx.D, ctx.C, models, placement_seeds=[ps], estimators=("sps", "kalman"), A=A,
                              kalman_cfg=kf_mod.KalmanConfig(), cache_dir=None, keep_examples=True)
    atomic_pickle(r, semisynth_part_path(".", ps))
    return f"{len(r.events)} event rows"


def job_warm_s11(ctx: Ctx, seed: int):
    """Raw forward passes of sections 11 and 12 (sensitivity and fixes caches; reused by 13 and 14)."""
    import pv_fixes_eval as fx
    import pv_semisynth_sensitivity as sss
    mdl = ctx.base([seed])[seed]
    _, reals = semisynth_reals(ctx.D, ctx.C, ctx.p["placements"])
    fp = mdl.fingerprint()
    os.makedirs("results/sensitivity", exist_ok=True)
    f = os.path.join("results/sensitivity", f"raw_{seed}_{fp}.pkl")
    if not os.path.exists(f):
        atomic_pickle(sss.collect_model(mdl, ctx.D, reals, sss.SensConfig().batch_size), f)
    fx.collect({seed: mdl}, ctx.D, reals, "results/fixes", "results/sensitivity", fx.FixesConfig().batch_size)
    return fp


def job_warm_s13(ctx: Ctx, var: str, seed: int):
    import pv_fcm_ablation as fca
    import pv_fixes_eval as fx
    cfg = fca.AblationConfig(m=2.0, across=0.5, budgets=(0.5, 1.0, 2.0, 5.0))
    wf, tf = fca.weather_fcm(ctx.D, ctx.C, cfg.m), fca.tech_fcm(ctx.D, ctx.C, cfg.m)
    Cv = fca.make_variant_C(ctx.D, ctx.C, var, wf, tf, cfg.across)
    mods = fca.variant_models(ctx.D, Cv, var, [seed], ctx.cache, ctx.p["epochs"], ctx.p["train_stride"], 48,
                              ctx.p["hidden"], ctx.dev, None)
    _, reals = semisynth_reals(ctx.D, ctx.C, ctx.p["placements"])
    cfx = fx.FixesConfig(eta_mode=cfg.eta_mode, min_len_after=cfg.min_len)
    fx.collect(mods, ctx.D, reals, "results/fixes", None, cfx.batch_size)
    return mods[seed].fingerprint()


def job_warm_s14(ctx: Ctx, seed: int):
    import pv_fixes_eval as fx
    import pv_stgnn_value as sv
    mdl = ctx.base([seed])[seed]
    plans, _ = semisynth_reals(ctx.D, ctx.C, ctx.p["placements"])
    reals_h = {f"hard{ps}": sv.apply_hard(ctx.D, p, sv.plan_hard(p, ps), ps) for ps, p in plans.items()}
    sv.collect_hard({seed: mdl}, reals_h, "results/value", fx.FixesConfig().batch_size)
    return mdl.fingerprint()


def job_warm_modal(ctx: Ctx, section: int, kind: str, seed: int):
    """Raw forward passes of pv_modal_eval.run_modal for one model (sections 15 and 16), same files."""
    import pv_fixes_eval as fx
    import pv_modal_eval as me
    import pv_semisynth_modal_gen as smg
    import pv_stgnn_multimodal as smm
    M, SH, KU = ctx.modal()
    if section == 15:
        gen, out = smg.ModalGenConfig(boundary=BOUNDARY), "results/modal"
    else:
        gen, out = smg.ModalGenConfig(scenarios=tuple(smg.MODAL_SCENARIOS) + ("new_obstruction",)), "results/fmm"
    plans = {ps: smg.plan_modal(ctx.D, ctx.C, M, ps, gen) for ps in ctx.p["placements"]}
    reals = {f"m{ps}": smg.apply_modal(ctx.D, M, p) for ps, p in plans.items()}
    raw = os.path.join(out, "raw")
    os.makedirs(raw, exist_ok=True)
    if kind == "base":
        fx.collect({seed: ctx.base([seed])[seed]}, ctx.D, reals, raw, None, 64, True)
        return "base"
    if kind == "mm_fact":
        import pv_stgnn_factorized as pfm
        mdl = pfm.frozen_fmm_models(ctx.D, ctx.C, M, seeds=[seed], cache_dir=ctx.cache, hidden=ctx.p["hidden"],
                                    device=ctx.dev, train_missing=False, fmm_cfg=pfm.FMMConfig(epochs=8, stride=3),
                                    S=SH, K=KU)[seed]
    else:
        mdl = smm.frozen_mm_models(ctx.D, ctx.C, M, seeds=[seed], mm_variant=kind, cache_dir=ctx.cache,
                                   hidden=ctx.p["hidden"], device=ctx.dev, train_missing=False)[seed]
    f = os.path.join(raw, f"raw_{kind}_{seed}_{mdl.fingerprint()}_{me._sig(reals)}.pkl")
    if not os.path.exists(f):
        atomic_pickle(smm.collect_mm(mdl, ctx.D, reals), f)
    for tag_, drop_ in me.ROBUST_DROPS.get(kind, []):
        f2 = f.replace(".pkl", "_nomodal.pkl" if tag_ == "no modal channels" else f"_{tag_.replace(' ', '_')}.pkl")
        if not os.path.exists(f2):
            atomic_pickle(smm.collect_mm(mdl, ctx.D, reals, drop=drop_), f2)
    return os.path.basename(f)


def job_eval_s25(ctx: Ctx, key: str, seed: int):
    """Section 25 for one (variant, seed): train_variants (cached checkpoint) + run_ablation."""
    import pv_ablation_components as pac
    base = ctx.base([seed]) if key == "A" else None
    vm = pac.train_variants(ctx.D, ctx.C, seeds=[seed], variants=[key], cache_dir=ctx.cache, epochs=ctx.p["epochs"],
                            train_stride=ctx.p["train_stride"], hidden=ctx.p["hidden"], device=ctx.dev, base_models=base)
    r = pac.run_ablation(ctx.D, ctx.C, vm, placement_seeds=ctx.p["placements"], out_dir=None)
    atomic_pickle(r, ablation_part_path(".", key, seed))
    return f"{len(r.events)} event rows"


JOBS = {k[4:]: v for k, v in globals().items() if k.startswith("job_")}


def run_job(name: str, kw: dict) -> str:
    limit_threads()
    ctx = Ctx()
    t0 = time.time()
    _log(f"job {name} {kw} on {ctx.dev} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '-')}, "
         f"hidden={ctx.p['hidden']}, epochs={ctx.p['epochs']})")
    try:
        out = JOBS[name](ctx, **kw)
    except SkipJob as exc:
        out = f"skipped: {exc}"
    _log(f"job {name} {kw} done in {time.time() - t0:.0f}s: {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--name", required=True, choices=sorted(JOBS))
    j.add_argument("--kw", default="{}")
    sub.add_parser("list")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        print("\n".join(sorted(JOBS)))
        return
    run_job(a.name, json.loads(a.kw))


if __name__ == "__main__":
    main()
