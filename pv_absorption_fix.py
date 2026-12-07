"""
Absorption of partial losses by eta_hat: score-level fixes and masked self-supervision
(independent, optional module; notebook section 23).

Problem
-------
The frozen SS-PI-STGNN sees the plant's own recent power in its input window, so a partial loss that
persists for hours to days is partly reproduced by the forecast / reconstruction heads and absorbed by
eta_hat; the recall of partial power loss is close to zero (sections 10-12).  Three remedies are compared
on the SAME semi-synthetic placements, at the SAME validation false-alarm budget as S2-S4 of section 12:

    (3) neighbour ratio   x_it = log[(P_i / P^exp_i) / median_{j in N(i)} (P_j / P^exp_j)], N(i) = technical
                          and behavioural neighbours of the multi-view graph (edge types 1 and 3; same
                          technical cluster if fewer than ``min_nb`` neighbours).  Removes the common weather
                          component; it is what PR+ does, on the graph of the model.  By construction it cannot
                          see fleet-wide events (GHI shift), which is reported separately.
    (4) weather-regime    the location m_i and scale s_i of the score are estimated per plant, clearness-index
        normalisation     bin k_t and hour of day (separate hourly profile for morning / evening shading)
                          instead of one number per plant: z_it = (x_it - m_i[k, h]) / s_i[k, h]; hierarchical
                          fall-back (plant x hour, plant x k_t, plant, technical cluster) for sparse cells and
                          for plants without train data.
    masking               a SEPARATE STGNN (same architecture and hyper-parameters as the frozen model, one
                          extra input channel = mask indicator) is trained to predict the power of masked nodes
                          from neighbours, irradiance and physics: in every batch all nodes of one colour class
                          of a greedy graph colouring are masked over the whole input window, so a masked node
                          never sees its own current level and its masked neighbours are never masked together
                          with it.  At inference every node is predicted once with its colour class masked
                          (one forward pass per colour class); the score is x_it = log[(P + eps) / (P_hat + eps)].

Methods (all with min_len = 2 and q chosen on validation at the S0 budget, as S2-S4):
    N4    own ratio log(P / P^exp) + (4)                 (normalisation only)
    N34   neighbour ratio (3) + (4)                      (control without learning)
    M     masked STGNN residual, one scale per plant     (masking only)
    M4    masked STGNN residual + (4)                    (main variant)

Methodological safeguards: injections only in 2023 (test); location / scale / thresholds from 2021-2022 only;
q from the validation part of 2021-2022 at the S0 budget (equal false alarms); the masked model has its own
checkpoints and fingerprints, the frozen detector of the paper is not touched; comparisons are pre-specified
(``COMPARISONS``) with paired cluster-bootstrap CIs, permutation p-values and Holm correction; plant-level and
fleet-level events are reported separately.

Typical notebook use (after section 12):

    import pv_absorption_fix as paf
    m_models = paf.frozen_masked_models(D, C, seeds=train_seeds, cache_dir="results/cache", device=DEVICE)
    ab_res = paf.run_absorption(D, C, m_models, ss_res=ss_res, fx_res=fx_res, out_dir="results/absorption")
    paf.show(ab_res); paf.plot_all(ab_res); paf.export_latex(ab_res)
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import os
import time
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

BOUNDARY = "2023-01-01"
IRR = "Irradiance (W/m2)"
METHOD_LABEL = {
    "N4": "N4: own ratio + regime/hour normalisation (4)",
    "N34": "N34: neighbour ratio (3) + (4), no learning",
    "M": "M: masked STGNN, one scale per plant",
    "M4": "M4: masked STGNN + (4)",
}
REF_LABEL = {"S0": "S0: frozen STGNN (section 10)", "S4": "S4: frozen STGNN after fixes (section 12)"}
COMPARISONS = [          # (name, A, B) - pre-specified before looking at the data
    ("Masking + (4) vs S0", "M4", "S0"),
    ("(3) + (4) vs S0", "N34", "S0"),
    ("Masking + (4) vs (3) + (4)", "M4", "N34"),
    ("Masking + (4) vs S4", "M4", "S4"),
    ("Effect of (4) within masking: M4 vs M", "M4", "M"),
    ("Effect of (3) without learning: N34 vs N4", "N34", "N4"),
]
LOSS_SCN = ("partial_loss", "shading", "clipping", "lowlight")


def _log(*a):
    print(time.strftime("%H:%M:%S"), "[absorption]", *a, flush=True)


@dataclass
class AbsorptionConfig:
    methods: Sequence[str] = ("N4", "N34", "M", "M4")
    min_len: int = 2
    kt_edges: Sequence[float] = (0.0, 0.3, 0.6, 0.8, 9.0)
    hours: Tuple[int, int] = (6, 19)            # daylight hours with their own profile
    min_cell: int = 30                          # hours per (plant, k_t, hour) cell
    smooth_h: int = 3                           # trailing mean of z over daylight hours
    day_frac: float = 0.05                      # P_exp > day_frac * P_rated
    day_ghi: float = 50.0
    min_nb: int = 3
    nb_types: Sequence[int] = (1, 3)            # peer and behavioural edges
    eps_frac: float = 0.02                      # eps = eps_frac * P_rated in the log ratio
    val_fraction: float = 0.1
    cal_stride: int = 4                         # masked model: calibration windows stride
    q_fixed: float = 0.995                      # used when no S0 budget is available
    n_boot: int = 2000
    n_perm: int = 2000
    alpha: float = 0.05
    batch_size: int = 64


# ============================================================================ graph helpers
def pv_neighbours(C: dict, pv: Sequence[str], types: Sequence[int] = (1, 3), min_nb: int = 3) -> Dict[int, np.ndarray]:
    g = C["graph_mv"]
    n = len(pv)
    ei, et = np.asarray(g.edge_index), np.asarray(g.edge_type)
    nb = {i: set() for i in range(n)}
    for s, d, t in zip(ei[0], ei[1], et):
        if s < n and d < n and s != d and int(t) in types:
            nb[int(d)].add(int(s))
    lab = C["tech"].labels.reindex(list(pv)).to_numpy() if C.get("tech") is not None else np.full(n, np.nan)
    for i in range(n):
        if len(nb[i]) < min_nb and pd.notna(lab[i]):
            nb[i] |= {j for j in range(n) if j != i and lab[j] == lab[i]}
    return {i: np.array(sorted(v), int) for i, v in nb.items()}


def colour_groups(C: dict, n_pv: int) -> List[np.ndarray]:
    """Greedy colouring of the undirected PV-PV graph (all edge types): independent sets of nodes."""
    import networkx as nx
    g = C["graph_mv"]
    G = nx.Graph(); G.add_nodes_from(range(n_pv))
    for s, d in zip(*np.asarray(g.edge_index)):
        if s < n_pv and d < n_pv and s != d:
            G.add_edge(int(s), int(d))
    col = nx.greedy_color(G, strategy="largest_first")
    k = max(col.values()) + 1 if col else 1
    return [np.array(sorted(i for i, c in col.items() if c == j), int) for j in range(k)]


# ============================================================================ masked STGNN
def _masked_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from pv_physics_graph import PhysicsInformedSTGNN
    from pv_stgnn_unsupervised import UnsupervisedSTGNN

    class MaskedSTGNN(UnsupervisedSTGNN):
        """UnsupervisedSTGNN with an extra mask-indicator channel and masked-node training."""

        def __init__(self, df, graph, phys, groups: Sequence[np.ndarray], alpha_mask: float = 1.0,
                     hidden: int = 32, tcn_layers: int = 4, gat_layers: int = 2, heads: int = 4,
                     window: int = 48, horizon: int = 1, lr: float = 1e-3, weight_decay: float = 1e-5, **kw):
            super().__init__(df, graph, phys, window=window, horizon=horizon, hidden=hidden, tcn_layers=tcn_layers,
                             gat_layers=gat_layers, heads=heads, lr=lr, weight_decay=weight_decay, **kw)
            in_ch = 5 + (0 if kw.get("context") is None else int(np.asarray(kw["context"]).shape[1])) + 1
            self.model = PhysicsInformedSTGNN(graph, in_ch=in_ch, hidden=hidden, tcn_layers=tcn_layers,
                                              gat_layers=gat_layers, heads=heads, window=window,
                                              horizon=horizon).to(self.dev)
            self.opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
            self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, factor=0.5, patience=3)
            self.groups = [np.asarray(g, int) for g in groups]
            self.alpha_mask = float(alpha_mask)
            self._rng = np.random.default_rng(int(kw.get("seed", 0)) + 7919)

        def _aug(self, x, group=None):
            B, N, Ch, T = x.shape
            ind = torch.zeros(B, N, 1, T, device=x.device, dtype=x.dtype)
            if group is not None and len(group):
                x = x.clone()
                gi = torch.as_tensor(group, device=x.device, dtype=torch.long)
                x[:, gi, 0, :] = 0.0
                ind[:, gi] = 1.0
            return torch.cat([x, ind], 2)

        def _forward_losses(self, b):
            b = {k: v.to(self.dev) for k, v in b.items()}
            g = self.groups[int(self._rng.integers(len(self.groups)))] if self.groups else None
            o = self.model(self._aug(b["x"], g), node_mask=b["edge_mask"])
            fore_el = F.smooth_l1_loss(o["forecast"], b["y"], reduction="none")
            rec_el = F.smooth_l1_loss(o["recon"], b["recon_target"], reduction="none")
            tm, nm = b["target_mask"], b["node_mask"]
            l_fore = self._masked_mean(fore_el, tm)
            l_rec = self._masked_mean(rec_el, nm)
            l_mask = torch.zeros((), device=self.dev)
            if g is not None and len(g):
                mm = torch.zeros(tm.shape[1], device=self.dev); mm[torch.as_tensor(g, device=self.dev)] = 1.0
                l_mask = self._masked_mean(fore_el, tm * mm[None, :, None]) + \
                    self._masked_mean(rec_el, nm * mm[None, :, None])
            eta = o["eta"][:, :self.n_pv]
            pmask = tm[:, :self.n_pv]
            resid = (eta * b["p_exp"] - b["p_meas"][:, :self.n_pv]) / self._p_scale
            l_phys = self._masked_mean(resid ** 2, pmask) * self.pw
            l_smooth = self._masked_mean((eta - 1.0) ** 2, pmask)
            total = l_fore + self.ar * l_rec + self.alpha_mask * l_mask + self.ap * l_phys + self.asm * l_smooth
            parts = dict(total=total.item(), forecast=l_fore.item(), recon=l_rec.item(), masked=l_mask.item(),
                         physics=l_phys.item(), eta_reg=l_smooth.item())
            return total, parts, o

        @torch.no_grad()
        def _raw_errors(self, b):
            b = {k: v.to(self.dev) for k, v in b.items()}
            o = self.model(self._aug(b["x"]), node_mask=b["edge_mask"])
            rec = (o["recon"] - b["recon_target"]).abs().mean(-1)
            fore = (o["forecast"] - b["y"]).abs().mean(-1)
            eta = o["eta"][:, :self.n_pv]
            phy = ((eta * b["p_exp"] - b["p_meas"][:, :self.n_pv]) / self._p_scale).abs().mean(-1)
            return dict(rec=rec, fore=fore, phy=phy, eta=eta.mean(-1), active=b["target_mask"].all(-1).bool())

    return MaskedSTGNN


def _pipe_kwargs(D, C, window=48, hidden=32, seed=0, device=None):
    from pv_semisynth_eval import pipe_kwargs
    kw = pipe_kwargs(D, C, "multiview", window, hidden, seed, device)
    for k in ("horizon", "tcn_layers", "gat_layers", "heads", "hidden", "window"):
        kw.pop(k, None)
    return kw


def masked_checkpoint_path(cache_dir: str, seed: int) -> str:
    return os.path.join(cache_dir, f"stgnn_masked_multiview_{seed}.pt")


def _blocked(*_a, **_k):
    raise RuntimeError("FrozenMaskedSTGNN: weights are frozen")


class FrozenMaskedSTGNN:
    """Masked STGNN with frozen weights (own checkpoint, SHA-256 fingerprint)."""

    def __init__(self, ckpt: dict, D: dict, C: dict, device=None, source: str = ""):
        self.ckpt, self.D, self.C, self.device, self.source = ckpt, D, C, device, source
        m = ckpt["meta"]
        self.seed, self.window, self.hidden = int(m["seed"]), int(m["window"]), int(m["hidden"])
        self.groups = [np.asarray(g, int) for g in m["groups"]]
        self._fp = self.fingerprint()

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for k in sorted(self.ckpt["model"]):
            h.update(k.encode()); h.update(self.ckpt["model"][k].numpy().tobytes())
        return h.hexdigest()[:16]

    def unchanged(self) -> bool:
        return self.fingerprint() == self._fp

    @classmethod
    def train(cls, D, C, seed=0, window=48, hidden=32, epochs=15, train_stride=1, alpha_mask=1.0, device=None,
              save_to=None, verbose=False):
        from pv_physics_graph import data_signature
        Masked = _masked_class()
        groups = colour_groups(C, len(D["pv_cols"]))
        kw = _pipe_kwargs(D, C, window, hidden, seed, device)
        g = kw.pop("graph")
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()) if not verbose else contextlib.nullcontext():
            pipe = Masked(D["df"], g, D["phys"], groups, alpha_mask, hidden=hidden, window=window, **kw)
            pipe.split(BOUNDARY, val_fraction=0.1)
            pipe.fit(epochs=epochs, batch_size=64, patience=3, train_stride=train_stride, verbose=verbose)
        ck = dict(model={k: v.detach().cpu().clone() for k, v in pipe.model.state_dict().items()},
                  meta=dict(seed=seed, window=window, hidden=hidden, epochs=epochs, train_stride=train_stride,
                            alpha_mask=alpha_mask, groups=[list(map(int, x)) for x in groups],
                            train_time_s=round(time.time() - t0, 1), history=pipe.history,
                            **data_signature(D, BOUNDARY)))
        if save_to:
            import torch
            os.makedirs(os.path.dirname(os.path.abspath(save_to)), exist_ok=True)
            torch.save(ck, save_to)
        return cls(ck, D, C, device, source="trained (masked self-supervision)")

    @classmethod
    def load(cls, path, D, C, device=None):
        import torch
        from pv_physics_graph import data_signature
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sha = ck["meta"].get("train_sha")
        if sha is not None and sha != data_signature(D, BOUNDARY)["train_sha"]:
            raise ValueError(f"{os.path.basename(path)}: trained on other data")
        return cls(ck, D, C, device, source=f"checkpoint {os.path.basename(path)}")

    def build(self, df, phys):
        Masked = _masked_class()
        kw = _pipe_kwargs(self.D, self.C, self.window, self.hidden, self.seed, self.device)
        g = kw.pop("graph")
        with contextlib.redirect_stdout(io.StringIO()):
            pipe = Masked(df, g, phys, self.groups, self.ckpt["meta"].get("alpha_mask", 1.0), hidden=self.hidden,
                          window=self.window, **kw)
            pipe.split(BOUNDARY, val_fraction=0.1)
        pipe.model.load_state_dict({k: v.to(pipe.dev) for k, v in self.ckpt["model"].items()})
        pipe.model.eval()
        for p in pipe.model.parameters():
            p.requires_grad_(False)
        pipe.fit = _blocked; pipe.online_fine_tune = _blocked; pipe.opt = None
        return pipe


def frozen_masked_models(D, C, seeds: Sequence[int] = (0,), cache_dir: str = "results/cache", window: int = 48,
                         hidden: int = 32, epochs: int = 15, train_stride: int = 1, alpha_mask: float = 1.0,
                         device=None, train_missing: bool = True) -> Dict[int, FrozenMaskedSTGNN]:
    out = {}
    for s in seeds:
        p = masked_checkpoint_path(cache_dir, s)
        m = None
        if os.path.exists(p):
            try:
                m = FrozenMaskedSTGNN.load(p, D, C, device)
            except ValueError as exc:
                _log(f"{exc}; retraining")
        if m is None:
            if not train_missing:
                raise FileNotFoundError(p)
            _log(f"seed {s}: training the masked STGNN ({epochs} epochs), then freezing")
            m = FrozenMaskedSTGNN.train(D, C, s, window, hidden, epochs, train_stride, alpha_mask, device, p)
        out[s] = m
        _log(f"masked seed {s}: {m.source}, {len(m.groups)} colour classes, sha256[:16] = {m.fingerprint()}")
    return out


def masked_predict(pipe, ds, idx: np.ndarray, groups: Sequence[np.ndarray], batch_size: int = 64) -> dict:
    """Power of every PV node predicted with its colour class masked (one pass per class)."""
    import torch
    n = pipe.n_pv
    mu = torch.as_tensor(ds.mu[0, :n], device=pipe.dev); sd = torch.as_tensor(ds.sd[0, :n], device=pipe.dev)
    pred, meas, act = [], [], []
    pipe.model.eval()
    with torch.no_grad():
        for b in pipe._loader(ds, idx, batch_size):
            b = {k: v.to(pipe.dev) for k, v in b.items()}
            P = torch.full((b["x"].shape[0], n), float("nan"), device=pipe.dev)
            for g in groups:
                o = pipe.model(pipe._aug(b["x"], g), node_mask=b["edge_mask"])
                gi = torch.as_tensor(g, device=pipe.dev, dtype=torch.long)
                P[:, gi] = o["forecast"][:, gi, 0] * sd[gi] + mu[gi]
            pred.append(P.cpu().numpy())
            meas.append(b["p_meas"][:, :n, 0].cpu().numpy())
            act.append(b["target_mask"][:, :n].all(-1).bool().cpu().numpy())
    pos = np.asarray(idx) + pipe.window + pipe.horizon - 1
    return dict(pred=np.concatenate(pred), meas=np.concatenate(meas), active=np.concatenate(act),
                pos=pos, ts=pd.DatetimeIndex(pipe.df.index[pos]))


# ============================================================================ time sets and raw signals
def time_sets(index: pd.DatetimeIndex, window: int = 48, val_fraction: float = 0.1) -> Dict[str, np.ndarray]:
    """Target-hour positions: calibration (train without validation), validation, test."""
    cut = int(index.searchsorted(pd.Timestamp(BOUNDARY)))
    tr = np.arange(window, cut)
    n_val = int(len(tr) * val_fraction)
    return {"cal": tr[:-n_val] if n_val else tr, "val": tr[-n_val:] if n_val else tr[:0],
            "test": np.arange(cut, len(index))}


def _masks(D: dict, df: pd.DataFrame, phys: dict, cfg: AbsorptionConfig):
    pv = list(D["pv_cols"])
    P = df[pv].to_numpy(float)
    Pe = np.asarray(phys["p_expected"], float)[:, :len(pv)]
    rated = np.array([max(float(D["rated"].get(c, 0.0) or 0.0) * 1000.0, 1e3) for c in pv])
    obs = D["observed"].reindex(index=df.index, columns=pv, fill_value=True).to_numpy(bool)
    act = (D["act"].reindex(index=df.index, columns=pv, fill_value=False).to_numpy(bool)
           if D.get("act") is not None else np.ones_like(obs))
    ghi = df[IRR].to_numpy(float)
    day = (Pe > cfg.day_frac * rated) & (np.nan_to_num(ghi)[:, None] > cfg.day_ghi)
    ok = obs & act & np.isfinite(P)
    return P, Pe, rated, ok, day


def _kt(D: dict, df: pd.DataFrame) -> np.ndarray:
    kt = D["kt"].reindex(df.index).to_numpy(float)
    g0 = D["df"][IRR].reindex(df.index).to_numpy(float); g1 = df[IRR].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(g0 > 1, g1 / g0, 1.0)
    return kt * f


def ratio_signal(D: dict, C: dict, df: pd.DataFrame, phys: dict, cfg: AbsorptionConfig, neighbour: bool) -> np.ndarray:
    """(T, n_pv) log ratio (own or relative to the graph neighbours); NaN outside valid daylight, 0 at night."""
    P, Pe, rated, ok, day = _masks(D, df, phys, cfg)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(ok & day, np.clip(P, 0, None) / np.maximum(Pe, 1e-6), np.nan)
    r = np.clip(r, 1e-3, 10.0)
    x = np.log(r)
    if neighbour:
        nb = pv_neighbours(C, D["pv_cols"], cfg.nb_types, cfg.min_nb)
        ref = np.full_like(r, np.nan)
        for i, js in nb.items():
            if len(js) >= 2:
                with np.errstate(all="ignore"):
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        m = np.nanmedian(r[:, js], axis=1)
                cnt = np.isfinite(r[:, js]).sum(1)
                ref[:, i] = np.where(cnt >= 2, m, np.nan)
        x = np.log(r / ref)
    night = ok & ~day
    return np.where(night, 0.0, x)


def masked_signal(models: Dict[int, FrozenMaskedSTGNN], D: dict, df: pd.DataFrame, phys: dict,
                  sets: Dict[str, np.ndarray], cfg: AbsorptionConfig, keys: Sequence[str]) -> Dict[int, np.ndarray]:
    """{seed: (T, n_pv) log[(P + eps) / (P_hat + eps)]} on the requested time sets (NaN elsewhere)."""
    P, Pe, rated, ok, day = _masks(D, df, phys, cfg)
    eps = cfg.eps_frac * rated
    out = {}
    for s, mdl in models.items():
        fp = mdl.fingerprint()
        pipe = mdl.build(df, phys)
        X = np.full(P.shape, np.nan)
        W = pipe.window + pipe.horizon - 1
        for k in keys:
            pos = sets[k][::cfg.cal_stride] if k == "cal" else sets[k]
            idx = pos - W
            idx = idx[idx >= 0]
            if not len(idx):
                continue
            r = masked_predict(pipe, pipe.ds_full, idx, mdl.groups, cfg.batch_size)
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.log((np.clip(r["meas"], 0, None) + eps) / (np.clip(r["pred"], 0, None) + eps))
            X[r["pos"]] = x
        X = np.where(ok & day, X, np.where(ok & ~day & np.isfinite(X), 0.0, np.nan))
        out[s] = X
        del pipe
        assert mdl.fingerprint() == fp, "masked STGNN weights changed"
    return out


# ============================================================================ normalisation (4)
def _robust(v: np.ndarray):
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan, 0
    m = float(np.median(v))
    return m, float(1.4826 * np.median(np.abs(v - m))), len(v)


@dataclass
class Normaliser:
    mode: str                                   # "kt_hour" | "station"
    loc: Dict[tuple, float]
    scale: Dict[tuple, float]
    edges: np.ndarray
    hours: Tuple[int, int]

    def apply(self, x: np.ndarray, kt: np.ndarray, hour: np.ndarray, labels: np.ndarray) -> np.ndarray:
        n = x.shape[1]
        kb = np.clip(np.digitize(np.nan_to_num(kt, nan=0.0), self.edges[1:-1]), 0, len(self.edges) - 2)
        hb = np.clip(hour, *self.hours)
        Z = np.full_like(x, np.nan)
        for j in range(n):
            m = np.full(len(x), np.nan); s = np.full(len(x), np.nan)
            for key_fn in self._chain(j, labels[j]):
                fill = np.isnan(m)
                if not fill.any():
                    break
                for t_key in set(zip(kb[fill], hb[fill])) if self.mode == "kt_hour" else [(0, 0)]:
                    k = key_fn(*t_key)
                    if k in self.loc:
                        sel = fill & ((kb == t_key[0]) & (hb == t_key[1]) if self.mode == "kt_hour" else True)
                        m[sel] = self.loc[k]; s[sel] = self.scale[k]
            Z[:, j] = (x[:, j] - m) / np.maximum(s, 1e-3)
        return Z

    def _chain(self, j, lab):
        if self.mode == "station":
            return [lambda a, b: ("p", j), lambda a, b: ("c", lab), lambda a, b: ("f",)]
        return [lambda a, b: ("pkh", j, a, b), lambda a, b: ("ph", j, b), lambda a, b: ("pk", j, a),
                lambda a, b: ("p", j), lambda a, b: ("ckh", lab, a, b), lambda a, b: ("c", lab), lambda a, b: ("f",)]


def fit_normaliser(x: np.ndarray, kt: np.ndarray, hour: np.ndarray, labels: np.ndarray, mode: str,
                   cfg: AbsorptionConfig) -> Normaliser:
    """Location / scale from the calibration hours only (daylight, finite)."""
    edges = np.asarray(cfg.kt_edges, float)
    kb = np.clip(np.digitize(np.nan_to_num(kt, nan=0.0), edges[1:-1]), 0, len(edges) - 2)
    hb = np.clip(hour, *cfg.hours)
    loc, sc = {}, {}

    def put(key, v):
        m, s, c = _robust(v)
        if c >= cfg.min_cell and np.isfinite(s) and s > 0:
            loc[key], sc[key] = m, s
    day = np.isfinite(x) & (x != 0.0)
    n = x.shape[1]
    for j in range(n):
        v = np.where(day[:, j], x[:, j], np.nan)
        put(("p", j), v)
        if mode == "kt_hour":
            for a in range(len(edges) - 1):
                put(("pk", j, a), v[kb == a])
            for b in range(cfg.hours[0], cfg.hours[1] + 1):
                put(("ph", j, b), v[hb == b])
                for a in range(len(edges) - 1):
                    put(("pkh", j, a, b), v[(kb == a) & (hb == b)])
    for lab in pd.unique(labels):
        cols = np.flatnonzero(labels == lab)
        v = np.where(day[:, cols], x[:, cols], np.nan)
        put(("c", lab), v.ravel())
        if mode == "kt_hour":
            for a in range(len(edges) - 1):
                for b in range(cfg.hours[0], cfg.hours[1] + 1):
                    put(("ckh", lab, a, b), v[(kb == a) & (hb == b)].ravel())
    put(("f",), np.where(day, x, np.nan).ravel())
    return Normaliser(mode, loc, sc, edges, tuple(cfg.hours))


def _smooth(z: np.ndarray, h: int) -> np.ndarray:
    if h <= 1:
        return z
    zz = np.where(z == 0.0, np.nan, z)          # night (0) not averaged with daylight
    s = pd.DataFrame(zz).rolling(h, min_periods=1).mean().to_numpy()
    return np.where(np.isfinite(zz), s, z)


# ============================================================================ families and evaluation
def _family(name: str, sets_x: Dict[object, np.ndarray], ts: Dict[object, pd.DatetimeIndex],
            active: Dict[object, np.ndarray], seed="-"):
    """pv_fixes_eval.Family for a score that is |z| on daylight hours, 0 at night, NaN when not scored."""
    import pv_fixes_eval as fx
    sets = {}
    for k, z in sets_x.items():
        comb = np.abs(z)
        sets[k] = dict(raw=dict(ts=ts[k], active=active[k]), comb=comb, zp=z, eta=np.full_like(comb, np.nan), nr=None)
    cal = sets["cal"]["comb"]
    cal_day = np.isfinite(cal) & (cal > 0)

    def thr_fn(q):
        t = fx._node_quantile_thr(cal, cal_day, float(q), 20)
        return {k: np.broadcast_to(t, v["comb"].shape) for k, v in sets.items()}
    return fx.Family(name, sets, thr_fn, model_seed=seed)


def _scores_for(method: str, D, C, frames: Dict[object, tuple], sets: Dict[str, np.ndarray], cfg: AbsorptionConfig,
                masked: Optional[Dict[int, Dict[object, np.ndarray]]] = None) -> Dict[object, Dict[object, np.ndarray]]:
    """{seed or '-': {set key: z (S, n_pv)}} for one method."""
    pv = list(D["pv_cols"])
    labels = C["tech"].labels.reindex(pv).fillna(-1).to_numpy() if C.get("tech") is not None else np.zeros(len(pv))
    idx = D["df"].index
    hour = idx.hour.to_numpy()
    kt0 = _kt(D, D["df"])
    mode = "station" if method == "M" else "kt_hour"
    if method in ("N4", "N34"):
        X = {k: ratio_signal(D, C, df, ph, cfg, neighbour=(method == "N34")) for k, (df, ph) in frames.items()}
        per_seed = {"-": X}
    else:
        per_seed = {s: m for s, m in (masked or {}).items()}
    out = {}
    for s, X in per_seed.items():
        xc = X["clean"]
        cal = sets["cal"]
        norm = fit_normaliser(xc[cal], kt0[cal], hour[cal], labels, mode, cfg)
        res = {}
        for key, (df, ph) in frames.items():
            kt = _kt(D, df)
            Z = norm.apply(X[key], kt, hour, labels)
            Z = _smooth(Z, cfg.smooth_h)
            if key == "clean":
                for sk in ("cal", "val", "test"):
                    res[sk if sk != "test" else "clean"] = Z[sets[sk]]
            else:
                res[key] = Z[sets["test"]]
        out[s] = res
    return out


def _budget(fx_res) -> Optional[float]:
    if fx_res is None or not len(getattr(fx_res, "points", [])):
        return None
    P = fx_res.points
    v = P.loc[P["method"] == "S0", "val_budget"] if "val_budget" in P else pd.Series(dtype=float)
    v = pd.to_numeric(v, errors="coerce").dropna()
    return float(v.mean()) if len(v) else None


@dataclass
class AbsorptionResult:
    points: pd.DataFrame
    curves: pd.DataFrame
    events: pd.DataFrame
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def run_absorption(D: dict, C: dict, masked_models: Optional[Dict[int, FrozenMaskedSTGNN]] = None, ss_res=None,
                   fx_res=None, placement_seeds: Sequence[int] = (0, 1, 2), cfg: Optional[AbsorptionConfig] = None,
                   gen_cfg=None, out_dir: Optional[str] = "results/absorption") -> AbsorptionResult:
    import pv_fixes_eval as fx
    import pv_semisynth_eval as sse
    import pv_semisynth_gen as ssg
    cfg = cfg or AbsorptionConfig()
    t0 = time.time()
    if ss_res is not None and getattr(ss_res, "plans", None):
        plans = dict(ss_res.plans)
    else:
        gen_cfg = gen_cfg or ssg.GenConfig(boundary=BOUNDARY)
        plans = {ps: ssg.plan_semisynthetic(D, C, seed=ps, cfg=gen_cfg) for ps in placement_seeds}
    reals = {ps: ssg.apply_plan(D, C, p) for ps, p in plans.items()}
    idx = D["df"].index
    sets = time_sets(idx, 48, cfg.val_fraction)
    frames = {"clean": (D["df"], D["phys"]), **{ps: (r.df, r.phys) for ps, r in reals.items()}}
    ts = {"cal": idx[sets["cal"]], "val": idx[sets["val"]], "clean": idx[sets["test"]],
          **{ps: idx[sets["test"]] for ps in reals}}
    ok_all = {}
    for key, (df, ph) in frames.items():
        _, _, _, ok, _ = _masks(D, df, ph, cfg)
        if key == "clean":
            ok_all.update(cal=ok[sets["cal"]], val=ok[sets["val"]], clean=ok[sets["test"]])
        else:
            ok_all[key] = ok[sets["test"]]
    budget = _budget(fx_res)
    fcfg = fx.FixesConfig(min_len_after=cfg.min_len)
    _log(f"placements {sorted(plans)}, validation budget {budget if budget is not None else 'n/a'} /1000 h")
    masked = {}
    cost = []
    methods = [m for m in cfg.methods if m in ("N4", "N34") or masked_models]
    if masked_models and any(m in methods for m in ("M", "M4")):
        for s, mdl in masked_models.items():
            t1 = time.time()
            Xs = {}
            for key, (df, ph) in frames.items():
                keys = ("cal", "val", "test") if key == "clean" else ("test",)
                Xs[key] = masked_signal({s: mdl}, D, df, ph, sets, cfg, keys)[s]
            masked[s] = Xs
            cost.append(dict(model_seed=s, colour_classes=len(mdl.groups), passes_per_window=len(mdl.groups),
                             train_time_s=mdl.ckpt["meta"].get("train_time_s", np.nan),
                             inference_time_s=round(time.time() - t1, 1), sha256_16=mdl.fingerprint()))
            _log(f"masked seed {s}: residuals on {len(frames)} frames ({time.time() - t1:.0f}s)")
    PT, CV, EV = [], [], []
    for m in methods:
        Z = _scores_for(m, D, C, frames, sets, cfg, masked if m in ("M", "M4") else None)
        for s, zs in Z.items():
            fam = _family(m, zs, ts, ok_all, s)
            if budget is not None:
                q, vr = fx._select_q(fam, cfg.min_len, budget, fcfg)
            else:
                q, vr = cfg.q_fixed, None
            thr = fam.thr_fn(q)
            B = {k: fx.make_bundle(v["comb"], thr[k], v["zp"], v["eta"], v["raw"], list(D["pv_cols"]), cfg.min_len)
                 for k, v in fam.sets.items()}
            tag = dict(method=m, label=METHOD_LABEL[m], model_seed=s)
            summ, E, FA, _ = fx._evaluate(D, C, reals, B["clean"], {ps: B[ps] for ps in reals}, cfg.min_len, tag)
            PT.append(dict(tag, q=q, min_len=cfg.min_len, val_fa=vr if vr is not None else fx._rate(B["val"]), **summ))
            EV.append(E)
            for qq in fcfg.qs:
                th = fam.thr_fn(qq)
                Bq = {k: fx.make_bundle(v["comb"], th[k], v["zp"], v["eta"], v["raw"], list(D["pv_cols"]), cfg.min_len)
                      for k, v in fam.sets.items() if k != "cal"}
                sq, _, _, _ = fx._evaluate(D, C, reals, Bq["clean"], {ps: Bq[ps] for ps in reals}, cfg.min_len, tag)
                CV.append(dict(tag, q=float(qq), **sq))
            _log(f"{m} seed {s}: q={q:.4f} recall={summ['recall']:.3f} partial loss="
                 f"{summ.get('R_partial_loss', np.nan):.3f} test FA={summ['clean_fa']:.2f} ({time.time() - t0:.0f}s)")
    if masked_models:
        for s, mdl in masked_models.items():
            assert mdl.unchanged(), "masked STGNN weights changed"
    res = AbsorptionResult(points=pd.DataFrame(PT), curves=pd.DataFrame(CV),
                           events=pd.concat(EV, ignore_index=True) if EV else pd.DataFrame(),
                           meta=dict(cfg=cfg.__dict__, placements=sorted(plans), budget=budget,
                                     masked_seeds=list(masked_models or {}), cost=cost,
                                     weights_unchanged=all(m.unchanged() for m in (masked_models or {}).values()),
                                     seconds=round(time.time() - t0)))
    res.tables = build_tables(res, fx_res, cfg)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        res.points.to_csv(os.path.join(out_dir, "absorption_points.csv"), index=False)
        res.curves.to_csv(os.path.join(out_dir, "absorption_curves.csv"), index=False)
        res.events.to_csv(os.path.join(out_dir, "absorption_events.csv"), index=False)
        for k, t in res.tables.items():
            t.to_csv(os.path.join(out_dir, f"absorption_{k}.csv"), index=False)
    _log(f"done in {time.time() - t0:.0f}s")
    return res


# ============================================================================ tables
def _ref_rows(fx_res) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if fx_res is None or not len(getattr(fx_res, "points", [])):
        return pd.DataFrame(), pd.DataFrame()
    P = fx_res.points[fx_res.points["method"].isin(["S0", "S4"])].copy()
    P["label"] = P["method"].map(REF_LABEL)
    E = fx_res.events[fx_res.events["method"].isin(["S0", "S4"])].copy()
    return P, E


def build_tables(res: AbsorptionResult, fx_res=None, cfg: Optional[AbsorptionConfig] = None) -> Dict[str, pd.DataFrame]:
    import pv_fixes_eval as fx
    import pv_metrics_stats as pms
    import pv_semisynth_gen as ssg
    cfg = cfg or AbsorptionConfig()
    T = {}
    Pref, Eref = _ref_rows(fx_res)
    P = pd.concat([Pref, res.points], ignore_index=True) if len(Pref) else res.points.copy()
    E = pd.concat([Eref, res.events], ignore_index=True) if len(Eref) else res.events.copy()
    order = ["S0", "S4"] + list(cfg.methods)
    num = [c for c in P.columns if c not in ("method", "label", "model_seed", "eta_mode", "zero_rule", "fuzzy_rules",
                                              "param", "placement") and pd.api.types.is_numeric_dtype(P[c])]
    A = P.groupby(["method", "label"], sort=False)[num].mean().reset_index()
    A["n_seeds"] = P.groupby(["method", "label"], sort=False)["model_seed"].nunique().values
    A["_o"] = A["method"].map({m: i for i, m in enumerate(order)}); A = A.sort_values("_o").drop(columns="_o")
    main = ["q", "min_len", "val_fa", "clean_fa", "bg_all", "recall", "precision", "F1", "delay_h"]
    T["operating_points"] = A[["label", "n_seeds"] + [c for c in main if c in A]].rename(
        columns={"label": "Method", "n_seeds": "Seeds", **fx._COLS})
    scn = [s for s in fx.SCN_ORDER if f"R_{s}" in A]
    T["scenario_recall"] = A[["label", "recall"] + [f"R_{s}" for s in scn]].rename(
        columns={"label": "Method", "recall": "Recall (all)", **{f"R_{s}": fx.SCN_TITLE[s] for s in scn}})
    # recall by strength for the loss scenarios (main events)
    g = E[(E["level"] == "plant") & (E["duration"] != "short") & E["scenario"].isin(LOSS_SCN)] if len(E) else E
    if len(g):
        t = g.groupby(["method", "scenario", "strength"])["detected"].mean().unstack("strength")
        t.columns = [f"Recall at {int(round(c * 100))} %" for c in t.columns]
        t = t.reset_index()
        t["_o"] = t["method"].map({m: i for i, m in enumerate(order)})
        t = t.sort_values(["scenario", "_o"]).drop(columns="_o")
        t.insert(0, "Method", t.pop("method").map({**REF_LABEL, **METHOD_LABEL}))
        t["scenario"] = t["scenario"].map(fx.SCN_TITLE)
        T["loss_by_strength"] = t.rename(columns={"scenario": "Scenario"})
    # paired, pre-specified comparisons (recall, F1), Holm within the family
    rows = []
    D_ = pms._det_frame(E) if len(E) else E
    have = set(D_["method"]) if len(D_) else set()
    for name, a, b in COMPARISONS:
        if a in have and b in have:
            Ea, Eb = pms._align_seeds(D_[D_["method"] == a], D_[D_["method"] == b])
            for subset, sel in (("all main events", None), ("partial power loss", "partial_loss")):
                A_, B_ = (Ea, Eb) if sel is None else (Ea[Ea["scenario"] == sel], Eb[Eb["scenario"] == sel])
                for met in (("Recall", "F1") if sel is None else ("Recall",)):
                    t = pms.paired_test(A_, B_, ["placement", "model_seed", "event_id"], met, cfg.n_boot, cfg.n_perm)
                    if t.get("n"):
                        rows.append({"Comparison (A vs B)": name, "Events": subset, "Metric": met, "N": t["n"],
                                     "A": t["a"], "B": t["b"], "Delta (A - B)": t["d"], "CI low": t["lo"],
                                     "CI high": t["hi"], "p (permutation)": t["p"],
                                     "Only A hit": t.get("only_a", pd.NA), "Only B hit": t.get("only_b", pd.NA)})
    Pd = pd.DataFrame(rows)
    if len(Pd):
        Pd["p (Holm)"] = pms.holm(Pd["p (permutation)"])
        Pd["Result"] = ["no difference shown" if not (r["p (Holm)"] < cfg.alpha and (r["CI low"] > 0 or r["CI high"] < 0))
                        else ("A better" if r["Delta (A - B)"] > 0 else "B better") for _, r in Pd.iterrows()]
    T["paired"] = Pd
    T["design"] = pd.DataFrame([
        {"Item": "Methods", "Value": "; ".join(METHOD_LABEL[m] for m in cfg.methods)},
        {"Item": "Operating point", "Value": f"min_len = {cfg.min_len}; q on validation at the S0 budget "
                                             f"({res.meta.get('budget'):.3f} /1000 h)" if res.meta.get("budget") is not None
         else f"min_len = {cfg.min_len}; q = {cfg.q_fixed}"},
        {"Item": "Normalisation (4)", "Value": f"plant x k_t bins {list(cfg.kt_edges)} x hour {cfg.hours}; "
                                               f">= {cfg.min_cell} h per cell; median / 1.4826 MAD"},
        {"Item": "Neighbours (3)", "Value": f"edge types {list(cfg.nb_types)} of the multi-view graph; "
                                            f"technical cluster if < {cfg.min_nb}"},
        {"Item": "Smoothing", "Value": f"trailing mean of z over {cfg.smooth_h} daylight hours"},
        {"Item": "Masked model seeds", "Value": ", ".join(map(str, res.meta.get("masked_seeds", []))) or "-"},
        {"Item": "Placements", "Value": ", ".join(map(str, res.meta.get("placements", [])))},
    ])
    if res.meta.get("cost"):
        T["cost"] = pd.DataFrame(res.meta["cost"])
    return T


# ============================================================================ display / figures / export
TITLES = {
    "design": "Absorption fixes: design",
    "operating_points": "Absorption fixes: operating points (mean over seeds; S0 and S4 from section 12)",
    "scenario_recall": "Absorption fixes: recall by scenario (main events)",
    "loss_by_strength": "Absorption fixes: recall of the loss scenarios by injected strength",
    "paired": "Absorption fixes: pre-specified paired comparisons (Holm-adjusted)",
    "cost": "Masked STGNN: colour classes, forward passes and run time per seed",
}


def show(res: AbsorptionResult, digits: int = 3):
    try:
        from IPython.display import display
    except Exception:                                   # pragma: no cover
        display = print
    for k in TITLES:
        if len(res.tables.get(k, [])):
            print(TITLES[k]); display(res.tables[k].round(digits) if hasattr(res.tables[k], "round") else res.tables[k])


def plot_all(res: AbsorptionResult, fig_dir: Optional[str] = "results/figures") -> Dict[str, object]:
    import matplotlib.pyplot as plt
    figs = {}
    S = res.tables.get("scenario_recall", pd.DataFrame())
    if len(S):
        cols = [c for c in S.columns if c not in ("Method",)]
        fig, ax = plt.subplots(figsize=(max(8, 1.25 * len(cols)), 3.6))
        w = 0.8 / len(S)
        pal = ["#7f7f7f", "#bfbfbf", "#c55a11", "#548235", "#7030a0", "#1f4e79"]
        for i, (_, r) in enumerate(S.iterrows()):
            ax.bar(np.arange(len(cols)) + i * w - 0.4 + w / 2, r[cols].astype(float), w, label=r["Method"],
                   color=pal[i % len(pal)])
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([c.replace(" (", "\n(") for c in cols], fontsize=7)
        ax.set_ylabel("Recall"); ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.25))
        ax.set_title("Recall by scenario at the S0 validation false-alarm budget", fontsize=9)
        fig.tight_layout()
        figs["scenario"] = fig
    L = res.tables.get("loss_by_strength", pd.DataFrame())
    if len(L):
        scs = list(L["Scenario"].unique())
        fig2, axes = plt.subplots(1, len(scs), figsize=(3.2 * len(scs), 3.2), sharey=True, squeeze=False)
        rc = [c for c in L.columns if c.startswith("Recall at")]
        x = [int(c.split()[-2]) for c in rc]
        for ax, sc in zip(axes[0], scs):
            for _, r in L[L["Scenario"] == sc].iterrows():
                ax.plot(x, r[rc].astype(float), marker="o", ms=3, label=r["Method"].split(":")[0])
            ax.set_title(sc, fontsize=8); ax.set_xlabel("Injected strength, %"); ax.grid(alpha=0.3)
            ax.set_ylim(-0.02, 1.02)
        axes[0][0].set_ylabel("Recall")
        h, l = axes[0][0].get_legend_handles_labels()
        fig2.legend(h, l, loc="lower center", ncol=len(l), fontsize=7, frameon=False)
        fig2.tight_layout(rect=(0, 0.1, 1, 1))
        figs["strength"] = fig2
    Cv = res.curves
    if len(Cv):
        fig3, ax = plt.subplots(figsize=(5.2, 3.6))
        for m, g in Cv.groupby("method", sort=False):
            a = g.groupby("q")[["clean_fa", "recall", "R_partial_loss" if "R_partial_loss" in g else "recall"]].mean()
            ax.plot(a["clean_fa"], a["recall"], marker="o", ms=3, label=METHOD_LABEL.get(m, m).split(":")[0])
        ax.set_xscale("symlog", linthresh=0.1); ax.set_xlabel("Test false alarms on controls, /1000 h")
        ax.set_ylabel("Recall (main events)"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        ax.set_title("Threshold curves of the absorption fixes", fontsize=9)
        fig3.tight_layout()
        figs["curves"] = fig3
    if fig_dir:
        os.makedirs(fig_dir, exist_ok=True)
        for k, f in figs.items():
            f.savefig(os.path.join(fig_dir, f"fig_absorption_{k}.png"), dpi=200, bbox_inches="tight")
    return figs


def export_latex(res: AbsorptionResult, out_dir: str = "results/absorption") -> Dict[str, str]:
    import pv_semisynth_eval as sse
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for k, t in res.tables.items():
        if not len(t):
            continue
        p = os.path.join(out_dir, f"absorption_{k}.tex")
        with open(p, "w", encoding="utf-8") as f:
            f.write(sse.df_to_latex(t, TITLES.get(k, k) + ".", f"tab:absorption_{k}", digits=3))
        paths[k] = p
    return paths


def zip_outputs(out_dir: str = "results/absorption", fig_dir: str = "results/figures",
                name: str = "absorption_results.zip") -> str:
    z = os.path.join(out_dir, name)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(os.listdir(out_dir)):
            if f.endswith((".tex", ".csv")):
                zf.write(os.path.join(out_dir, f), f)
        if fig_dir and os.path.isdir(fig_dir):
            for f in sorted(os.listdir(fig_dir)):
                if f.startswith("fig_absorption_") and f.endswith(".png"):
                    zf.write(os.path.join(fig_dir, f), f)
    return z
