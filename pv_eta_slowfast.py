"""
Unbounded slow-fast efficiency head: a SEPARATE retrained degradation model and control protocol P20
(independent, optional module; notebook section 24).  The frozen detection model is not touched.

Model (Methods, ``methods_eta_slowfast.tex``)
---------------------------------------------
    eta~_it = d_i(t) g(t) f_it,     tilde P^exp_it = k_i P^exp_it,
    d_i(t)  = exp(a_i + b_i tau + sum_k c_ik (tau - kappa_k)_+),   g(t) = exp(gamma_m(t)),  f_it = exp(u_it)
    L_sf    = a_ph w < ((eta~ k P^exp - P) / s_P)^2 > + a_f <u^2> + a_+ <(u)_+^2> + a_c sum|c| + a_g sum|d gamma|

* k_i: median of P / P^exp over clear daylight hours (k_t > 0.6) of the first 12 valid months (train only).
* u_it is the UNBOUNDED output of the eta head (``fc_eta`` before the logistic function), clamped to +-3.
* Training (2021-2022): encoder, graph, forecast and reconstruction losses as in the frozen model; the
  physics / smoothness terms are replaced by L_sf; a, b, c, gamma are trained jointly with the network.
* Evaluation: the network is frozen.  On every evaluated series (clean or modified, 2021-2023) only the
  slow parameters are re-estimated, on monthly robust values y_im = median_h [log(P / (k P^exp)) - u_ih]
  over valid clear daylight hours with |u| < u_max:
      min  sum_(i,m) (y_im - a_i - b_i tau_m - sum_k c_ik (tau_m - kappa_k)_+ - gamma_m)^2
           + l_c sum |c_ik| + l_g sum_m |gamma_m - gamma_(m-1)|,           gamma_0 = 0.
  b_i is NOT penalised: any linear trend, including a common fleet degradation, is represented by the b_i at
  zero cost, whereas the same drift in g costs l_g times its total variation; it therefore stays in d_i.
  A fleet-wide step cannot be represented by the piecewise-linear d_i; it costs l_g |step| once in g and
  leaves a misfit of order N_plants x months x step^2 otherwise, so it is assigned to g.  The degradation signal is S_i(m) = monthly d_i, averaged over seeds.

Protocol P20 (semi-synthetic RUL, the scenarios and paired ratio protocol of section 20 / pv_rul_semisynth):
    sources  "STGNN slow-fast", "Clear-sky ratio control" (median of P / (k P^exp) at k_t > 0.6, no learning)
    ablations "SF, no fleet term g", "SF, no breaks" (re-estimation level), "SF, no a_+" and
              "Sigmoid eta, calibrated P_exp" (retrained), sensitivity of the knots and l_c, l_g.
    The rows are compatible with ``pv_rul_semisynth.RULSSResult.rows`` and can be pooled with the
    sources of section 20 (PR, SPS, Kalman, sigmoid eta) for the tables and Holm-adjusted comparisons.
Additional outputs: decomposition example, estimated vs true rates, g(t) on the real fleet, share of injected
overgeneration absorbed by f (vs the sigmoid eta), sensitivity, real-fleet agreement, cost.

Typical notebook use (after section 20):

    import pv_eta_slowfast as sf
    sf_models = sf.frozen_sf_models(D, C, seeds=train_seeds, cache_dir="results/cache", device=DEVICE)
    sf_res = sf.run_p20(D, C, sf_models, rulss_res=rulss_res, rul_res=rul_res, ss_res=ss_res, frozen=models,
                        ablation_models=sf.ablation_models(D, C, seeds=train_seeds, device=DEVICE))
    sf.show(sf_res); sf.plot_all(sf_res); sf.export_latex(sf_res)
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import time
import zipfile
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import pv_rul as rul

BOUNDARY = "2023-01-01"
IRR = "Irradiance (W/m2)"
SRC_SF = "STGNN slow-fast"
SRC_CS = "Clear-sky ratio control"
SRC_NOG = "SF, no fleet term g"
SRC_NOBRK = "SF, no breaks"
SRC_NOPLUS = "SF, no a_+ penalty"
SRC_SIGCAL = "Sigmoid eta, calibrated P_exp"
MAIN_SOURCES = (SRC_SF, SRC_CS)
ABL_SOURCES = (SRC_NOG, SRC_NOBRK, SRC_NOPLUS, SRC_SIGCAL)


def _log(*a):
    print(time.strftime("%H:%M:%S"), "[eta-sf]", *a, flush=True)


@dataclass
class SFConfig:
    # training
    alpha_f: float = 1.0
    alpha_plus: float = 10.0
    alpha_c: float = 1e-3
    alpha_g: float = 1e-3
    u_clamp: float = 3.0
    knot_months: int = 6
    # calibration of P_exp
    kt_clear: float = 0.6
    calib_months: int = 12
    min_calib_hours: int = 50
    # re-estimation
    lam_c: float = 0.01                 # penalties in units of the SUM of squared monthly log residuals
    lam_g: float = 0.5                  # log-reweighted penalty on fleet-term jumps (see fit_slow)
    kt_min: float = 0.3
    u_max: float = 0.10
    min_month_hours: int = 50
    fit_iters: int = 1500
    fit_lr: float = 0.02
    season_harmonics: int = 2           # common annual harmonics s(tau) (unpenalised); 0 = off
    g_reweight: int = 3                 # reweighted-L1 rounds on g (log penalty: few large jumps beat a ramp)
    g_delta: float = 0.005              # scale of the log penalty, w = delta / (|dG| + delta)
    day_frac: float = 0.05
    # sensitivity (re-estimation level, main model)
    sens_knots: Sequence[int] = (3, 12)
    sens_lam: Sequence[float] = (0.1, 10.0)          # multipliers of (lam_c, lam_g)


# ============================================================================ helpers
def _tau(idx: pd.DatetimeIndex) -> np.ndarray:
    return (idx - idx[0]).total_seconds().to_numpy() / (365.25 * 86400)


def _rated(D) -> np.ndarray:
    return np.array([max(float(D["rated"].get(c, 0.0) or 0.0) * 1000.0, 1e3) for c in D["pv_cols"]])


def _valid(D, df, phys) -> pd.DataFrame:
    import pv_cohorts as pvc
    return pvc.coverage_mask(df, phys, list(D["pv_cols"]), D.get("observed"), D.get("act"))


def calibrate_k(D, cfg: Optional[SFConfig] = None) -> pd.Series:
    """k_i = median P / P^exp over clear daylight hours of the first ``calib_months`` valid months (< BOUNDARY)."""
    cfg = cfg or SFConfig()
    df, phys, pv = D["df"], D["phys"], list(D["pv_cols"])
    V = _valid(D, df, phys)
    Pe = pd.DataFrame(np.asarray(phys["p_expected"], float)[:, :len(pv)], index=df.index, columns=pv)
    kt = D["kt"].reindex(df.index)
    out = {}
    for c in pv:
        m = V[c] & (kt > cfg.kt_clear) & (df.index < pd.Timestamp(BOUNDARY)) & (Pe[c] > 0)
        if m.any():
            t0 = df.index[m.to_numpy()][0]
            m &= df.index < t0 + pd.DateOffset(months=cfg.calib_months)
        r = (df[c] / Pe[c])[m]
        out[c] = float(r.median()) if len(r) >= cfg.min_calib_hours else 1.0
    return pd.Series(out, name="k")


def scaled_phys(phys: dict, k: pd.Series, pv: Sequence[str]) -> dict:
    p = dict(phys)
    pe = np.asarray(phys["p_expected"], float).copy()
    pe[:, :len(pv)] *= k.reindex(list(pv)).fillna(1.0).to_numpy()[None]
    p["p_expected"] = pe
    return p


def knots(idx: pd.DatetimeIndex, months: int) -> np.ndarray:
    T = _tau(idx)[-1]
    return np.arange(months / 12.0, T - 1e-9, months / 12.0)


# ============================================================================ model
def _sf_class():
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from pv_stgnn_unsupervised import UnsupervisedSTGNN

    class SlowFastSTGNN(UnsupervisedSTGNN):
        """UnsupervisedSTGNN with the unbounded slow-fast efficiency head and loss L_sf."""

        def __init__(self, df, graph, phys, k: np.ndarray, sfc: SFConfig, **kw):
            super().__init__(df, graph, phys, **kw)
            self.sfc = sfc
            idx = df.index
            self._tau_all = torch.as_tensor(_tau(idx), dtype=torch.float32, device=self.dev)
            mon = (idx.year - idx[0].year) * 12 + (idx.month - idx[0].month)
            self._mon_all = torch.as_tensor(np.asarray(mon), dtype=torch.long, device=self.dev)
            self._kn = torch.as_tensor(knots(idx, sfc.knot_months), dtype=torch.float32, device=self.dev)
            n = self.n_pv
            self.k = torch.as_tensor(np.asarray(k, float)[:n], dtype=torch.float32, device=self.dev)
            self.slow = nn.ParameterDict(dict(
                a=nn.Parameter(torch.zeros(n, device=self.dev)), b=nn.Parameter(torch.zeros(n, device=self.dev)),
                c=nn.Parameter(torch.zeros(n, max(len(self._kn), 1), device=self.dev)),
                g=nn.Parameter(torch.zeros(int(mon.max()) + 1, device=self.dev))))
            self.opt = torch.optim.Adam(list(self.model.parameters()) + list(self.slow.parameters()),
                                        lr=kw.get("lr", 1e-3), weight_decay=kw.get("weight_decay", 1e-5))
            self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, factor=0.5, patience=3)

        def _loader(self, ds, idx=None, batch_size=32, shuffle=False):
            base = ds
            ii = np.asarray(base.idx if idx is None else idx)
            off = self.window + self.horizon - 1

            class _W(Dataset):
                def __len__(self):
                    return len(ii)

                def __getitem__(self, j):
                    sub = base.__class__.__getitem__(_Fix(base, ii), j)
                    out = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sub.items()}
                    out["pos"] = torch.tensor(int(ii[j]) + off)
                    return out
            return DataLoader(_W(), batch_size=batch_size, shuffle=shuffle)

        def u_of(self, o):
            return self.model.fc_eta(o["embed"]).clamp(-self.sfc.u_clamp, self.sfc.u_clamp)

        def _slow_log(self, pos):
            tau = self._tau_all[pos]
            s = self.slow
            ld = s["a"][None] + s["b"][None] * tau[:, None]
            if len(self._kn):
                ld = ld + (torch.relu(tau[:, None, None] - self._kn[None, None]) * s["c"][None]).sum(-1)
            gm = s["g"] - s["g"][0]
            return ld + gm[self._mon_all[pos]][:, None]                    # (B, n)

        def _forward_losses(self, b):
            import torch.nn.functional as F
            b = {k: v.to(self.dev) for k, v in b.items()}
            o = self.model(b["x"], node_mask=b["edge_mask"])
            fore_el = F.smooth_l1_loss(o["forecast"], b["y"], reduction="none")
            rec_el = F.smooth_l1_loss(o["recon"], b["recon_target"], reduction="none")
            l_fore = self._masked_mean(fore_el, b["target_mask"])
            l_rec = self._masked_mean(rec_el, b["node_mask"])
            u = self.u_of(o)[:, :self.n_pv]
            pm = b["target_mask"][:, :self.n_pv]
            eta = torch.exp(self._slow_log(b["pos"])[..., None] + u)
            resid = (eta * self.k[None, :, None] * b["p_exp"] - b["p_meas"][:, :self.n_pv]) / self._p_scale
            l_phys = self._masked_mean(resid ** 2, pm) * self.pw
            l_f = self._masked_mean(u ** 2, pm)
            l_p = self._masked_mean(torch.relu(u) ** 2, pm)
            gm = torch.cat([torch.zeros(1, device=self.dev), self.slow["g"][1:] - self.slow["g"][0]])
            l_c = self.slow["c"].abs().sum()
            l_g = (gm[1:] - gm[:-1]).abs().sum()
            sf = self.sfc
            total = l_fore + self.ar * l_rec + self.ap * l_phys + sf.alpha_f * l_f + sf.alpha_plus * l_p + \
                sf.alpha_c * l_c + sf.alpha_g * l_g
            act = u[pm.bool()]
            parts = dict(total=total.item(), forecast=l_fore.item(), recon=l_rec.item(), physics=l_phys.item(),
                         eta_reg=l_f.item(), u_plus=l_p.item(), breaks=l_c.item(), fleet_tv=l_g.item(),
                         eta_mean=float(torch.exp(act).mean()) if act.numel() else float("nan"))
            return total, parts, o

    class _Fix:
        """Dataset view with a fixed index array (no in-place mutation of ``ds.idx``)."""

        def __init__(self, ds, idx):
            self.__dict__.update(ds.__dict__); self.idx = idx

    return SlowFastSTGNN


def _kwargs(D, C, window, hidden, seed, device):
    from pv_semisynth_eval import pipe_kwargs
    kw = pipe_kwargs(D, C, "multiview", window, hidden, seed, device)
    return kw


def _blocked(*_a, **_k):
    raise RuntimeError("FrozenSF: weights are frozen")


class FrozenSF:
    """Slow-fast STGNN with frozen network weights (own checkpoint and fingerprint)."""

    def __init__(self, ckpt: dict, D: dict, C: dict, device=None, source: str = ""):
        self.ckpt, self.D, self.C, self.device, self.source = ckpt, D, C, device, source
        m = ckpt["meta"]
        self.seed, self.window, self.hidden = int(m["seed"]), int(m["window"]), int(m["hidden"])
        self.k = pd.Series(m["k"])
        self.sfc = SFConfig(**m["sfc"])
        self.variant = m.get("variant", "main")
        self._fp = self.fingerprint()

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for k in sorted(self.ckpt["model"]):
            h.update(k.encode()); h.update(self.ckpt["model"][k].numpy().tobytes())
        return h.hexdigest()[:16]

    def unchanged(self) -> bool:
        return self.fingerprint() == self._fp

    @classmethod
    def train(cls, D, C, seed=0, window=48, hidden=32, epochs=15, train_stride=1, sfc: Optional[SFConfig] = None,
              variant="main", device=None, save_to=None, verbose=False):
        from pv_physics_graph import data_signature
        sfc = sfc or SFConfig()
        SF = _sf_class()
        k = calibrate_k(D, sfc)
        kw = _kwargs(D, C, window, hidden, seed, device)
        g = kw.pop("graph")
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()) if not verbose else contextlib.nullcontext():
            pipe = SF(D["df"], g, D["phys"], k.reindex(D["pv_cols"]).to_numpy(), sfc, **kw)
            pipe.split(BOUNDARY, val_fraction=0.1)
            pipe.fit(epochs=epochs, batch_size=64, patience=3, train_stride=train_stride, verbose=verbose)
        ck = dict(model={k_: v.detach().cpu().clone() for k_, v in pipe.model.state_dict().items()},
                  slow={k_: v.detach().cpu().clone() for k_, v in pipe.slow.items()},
                  meta=dict(seed=seed, window=window, hidden=hidden, epochs=epochs, train_stride=train_stride,
                            variant=variant, sfc=sfc.__dict__ | {"sens_knots": list(sfc.sens_knots),
                                                                 "sens_lam": list(sfc.sens_lam)},
                            k=k.to_dict(), train_time_s=round(time.time() - t0, 1), history=pipe.history,
                            **data_signature(D, BOUNDARY)))
        if save_to:
            import torch
            os.makedirs(os.path.dirname(os.path.abspath(save_to)), exist_ok=True)
            torch.save(ck, save_to)
        return cls(ck, D, C, device, source=f"trained ({variant})")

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
        SF = _sf_class()
        kw = _kwargs(self.D, self.C, self.window, self.hidden, self.seed, self.device)
        g = kw.pop("graph")
        with contextlib.redirect_stdout(io.StringIO()):
            pipe = SF(df, g, phys, self.k.reindex(self.D["pv_cols"]).fillna(1.0).to_numpy(), self.sfc, **kw)
            pipe.split(BOUNDARY, val_fraction=0.1)
        pipe.model.load_state_dict({k: v.to(pipe.dev) for k, v in self.ckpt["model"].items()})
        pipe.model.eval()
        for p in pipe.model.parameters():
            p.requires_grad_(False)
        pipe.fit = _blocked; pipe.online_fine_tune = _blocked; pipe.opt = None
        return pipe


def sf_checkpoint_path(cache_dir, seed, variant="main"):
    return os.path.join(cache_dir, f"stgnn_slowfast_{variant}_{seed}.pt")


def frozen_sf_models(D, C, seeds=(0,), cache_dir="results/cache", window=48, hidden=32, epochs=15, train_stride=1,
                     sfc: Optional[SFConfig] = None, variant="main", device=None,
                     train_missing=True) -> Dict[int, FrozenSF]:
    out = {}
    for s in seeds:
        p = sf_checkpoint_path(cache_dir, s, variant)
        m = None
        if os.path.exists(p):
            try:
                m = FrozenSF.load(p, D, C, device)
            except ValueError as exc:
                _log(f"{exc}; retraining")
        if m is None:
            if not train_missing:
                raise FileNotFoundError(p)
            _log(f"seed {s}: training the slow-fast STGNN ({variant}, {epochs} epochs), then freezing")
            m = FrozenSF.train(D, C, s, window, hidden, epochs, train_stride, sfc, variant, device, p)
        out[s] = m
        _log(f"slow-fast {variant} seed {s}: {m.source}, sha256[:16] = {m.fingerprint()}")
    return out


def _sigcal_path(cache_dir, seed):
    return os.path.join(cache_dir, f"stgnn_sigmoid_calibrated_{seed}.pt")


def sigmoid_calibrated_models(D, C, seeds=(0,), cache_dir="results/cache", window=48, hidden=32, epochs=15,
                              train_stride=1, device=None, sfc: Optional[SFConfig] = None):
    """Ablation: the original sigmoid head trained with the calibrated P_exp (k_i P^exp)."""
    import pv_semisynth_eval as sse
    k = calibrate_k(D, sfc or SFConfig())
    D2 = dict(D, phys=scaled_phys(D["phys"], k, D["pv_cols"]))
    out = {}
    for s in seeds:
        p = _sigcal_path(cache_dir, s)
        m = None
        if os.path.exists(p):
            try:
                m = sse.FrozenSTGNN.load(p, D2, C, device, "multiview", s, window, hidden)
            except Exception as exc:                                     # noqa: BLE001
                _log(f"{exc}; retraining")
        if m is None:
            _log(f"seed {s}: training the sigmoid head with calibrated P_exp ({epochs} epochs)")
            m = sse.FrozenSTGNN.train(D2, C, s, "multiview", window, hidden, epochs, train_stride, device, p)
        m.k = k
        out[s] = m
    return out


def ablation_models(D, C, seeds=(0,), cache_dir="results/cache", epochs=15, train_stride=1, device=None,
                    sfc: Optional[SFConfig] = None) -> Dict[str, dict]:
    """Retrained ablations: no a_+ penalty; sigmoid head with calibrated P_exp."""
    sfc = sfc or SFConfig()
    return {SRC_NOPLUS: frozen_sf_models(D, C, seeds, cache_dir, epochs=epochs, train_stride=train_stride,
                                         sfc=replace(sfc, alpha_plus=0.0), variant="noplus", device=device),
            SRC_SIGCAL: sigmoid_calibrated_models(D, C, seeds, cache_dir, epochs=epochs, train_stride=train_stride,
                                                  device=device, sfc=sfc)}


# ============================================================================ inference and re-estimation
def u_hourly(models: Dict[int, FrozenSF], df: pd.DataFrame, phys: dict, batch_size: int = 64) -> Dict[int, pd.DataFrame]:
    """{seed: (T x pv) u_it over the whole record (NaN where the target is not active)}."""
    import torch
    out = {}
    for s, mdl in models.items():
        fp = mdl.fingerprint()
        pipe = mdl.build(df, phys)
        n = pipe.n_pv
        U = np.full((len(df), n), np.nan, np.float32)
        with torch.no_grad():
            for b in pipe._loader(pipe.ds_full, pipe.ds_full.idx, batch_size):
                pos = b.pop("pos").numpy()
                bb = {k: v.to(pipe.dev) for k, v in b.items()}
                o = pipe.model(bb["x"], node_mask=bb["edge_mask"])
                u = pipe.u_of(o)[:, :n, 0].cpu().numpy()
                act = bb["target_mask"][:, :n].all(-1).bool().cpu().numpy()
                U[pos] = np.where(act, u, np.nan)
        out[s] = pd.DataFrame(U, index=df.index, columns=list(pipe.graph.meta["pv_cols"]))
        del pipe
        assert mdl.fingerprint() == fp, "slow-fast STGNN weights changed"
    return out


def monthly_y(D, df, phys, U: Optional[pd.DataFrame], k: pd.Series, cfg: SFConfig, V: Optional[pd.DataFrame] = None,
              kt_min: Optional[float] = None, u_max: Optional[float] = None):
    """Monthly robust y_im = median[log(P / (k P^exp)) - u] and hour counts."""
    pv = list(D["pv_cols"])
    V = _valid(D, df, phys) if V is None else V
    Pe = np.asarray(phys["p_expected"], float)[:, :len(pv)] * k.reindex(pv).fillna(1.0).to_numpy()[None]
    P = df[pv].to_numpy(float)
    kt = D["kt"].reindex(df.index).to_numpy(float)
    rated = _rated(D)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(np.clip(P, 1e-6, None) / np.maximum(Pe, 1e-6))
    m = V[pv].to_numpy(bool) & (Pe > cfg.day_frac * rated) & (np.nan_to_num(kt)[:, None] > (kt_min if kt_min is not None
                                                                                              else cfg.kt_min))
    if U is not None:
        u = U.reindex(index=df.index, columns=pv).to_numpy(float)
        m &= np.isfinite(u) & (np.abs(u) < (u_max if u_max is not None else cfg.u_max))
        y = y - np.nan_to_num(u)
    Y = pd.DataFrame(np.where(m & np.isfinite(y), y, np.nan), index=df.index, columns=pv)
    g = Y.resample("MS")
    return g.median(), g.count()


@dataclass
class SlowFit:
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    gamma: np.ndarray
    months: pd.DatetimeIndex
    tau_m: np.ndarray
    kn: np.ndarray
    cols: List[str]
    valid: pd.DataFrame
    y: Optional[pd.DataFrame] = None

    def log_d(self) -> pd.DataFrame:
        ld = self.a[None] + self.b[None] * self.tau_m[:, None]
        if len(self.kn):
            ld = ld + (np.maximum(self.tau_m[:, None, None] - self.kn[None, None], 0) * self.c[None]).sum(-1)
        return pd.DataFrame(ld, index=self.months, columns=self.cols)

    def S(self) -> pd.DataFrame:
        return np.exp(self.log_d()).where(self.valid)

    def g(self) -> pd.Series:
        return pd.Series(np.exp(self.gamma), index=self.months, name="g")


def _lad(y: np.ndarray, X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """argmin_theta sum_m w_m |y_m - X_m theta| (linear programme)."""
    from scipy.optimize import linprog
    m, p = X.shape
    c = np.concatenate([np.zeros(p), w, w])
    A = np.hstack([X, np.eye(m), -np.eye(m)])
    bounds = [(None, None)] * p + [(0, None)] * (2 * m)
    r = linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs")
    return r.x[:p] if r.success else np.zeros(p)


def fit_slow(Ym: pd.DataFrame, Nm: pd.DataFrame, idx: pd.DatetimeIndex, cfg: SFConfig, knot_months: Optional[int] = None,
             use_g: bool = True, use_breaks: bool = True, lam_mult: float = 1.0) -> SlowFit:
    """Re-estimate (a, b, c, gamma) on monthly robust values (network frozen).

    log y_im = a_i + b_i tau + sum_k c_ik (tau - kappa_k)_+ + s(tau) + gamma_m + e_im
    s(tau): common annual harmonics (unpenalised nuisance, removes the seasonal leak into b_i);
    gamma: fleet term with a reweighted-L1 (log) penalty on its increments. Under plain L1 TV a ramp and a step of
    the same size cost the same, so a common drift and a fleet step are not separable; the log penalty makes a few
    large jumps cheaper than many small ones, and a linear drift goes to the unpenalised b_i."""
    import torch
    valid = (Nm >= cfg.min_month_hours) & Ym.notna()
    months = Ym.index
    t0 = idx[0]
    mid = months + pd.Timedelta(days=15)
    tau_m = ((mid - t0).total_seconds().to_numpy() / (365.25 * 86400)).astype(float)
    kn = knots(idx, knot_months or cfg.knot_months) if use_breaks else np.zeros(0)
    y = torch.as_tensor(np.nan_to_num(Ym.to_numpy(float)), dtype=torch.float64)
    w = torch.as_tensor(np.array(valid.to_numpy(float)), dtype=torch.float64)
    n, M = y.shape[1], y.shape[0]
    tc = float(tau_m.mean())
    tau = torch.as_tensor(tau_m - tc, dtype=torch.float64)            # centred: a_i and b_i decorrelated
    K = torch.as_tensor(kn - tc, dtype=torch.float64)
    H = int(cfg.season_harmonics)
    Xs = (torch.as_tensor(np.column_stack([f(2 * np.pi * h * tau_m) for h in range(1, H + 1) for f in (np.sin, np.cos)]),
                          dtype=torch.float64) if H > 0 else torch.zeros(M, 0, dtype=torch.float64))
    a = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    c = torch.zeros(n, max(len(kn), 1), dtype=torch.float64, requires_grad=bool(len(kn)))
    sv = torch.zeros(Xs.shape[1], dtype=torch.float64, requires_grad=H > 0)
    gm = torch.zeros(M - 1, dtype=torch.float64, requires_grad=use_g)
    with torch.no_grad():
        a += torch.as_tensor(np.nan_to_num(Ym.where(valid).median().to_numpy(float)), dtype=torch.float64)
    params = [a, b] + ([c] if len(kn) else []) + ([sv] if H > 0 else []) + ([gm] if use_g else [])
    lc, lg = cfg.lam_c * lam_mult, cfg.lam_g * lam_mult
    sab = lambda x: torch.sqrt(x * x + 1e-10)                         # noqa: E731
    nv = w.sum().clamp_min(1.0)
    hinge = torch.relu(tau[:, None] - K[None]) if len(kn) else None
    rounds = max(1, int(cfg.g_reweight)) if use_g else 1
    wg = torch.ones(M - 1, dtype=torch.float64)
    iters = max(1, cfg.fit_iters // rounds)
    for rd in range(rounds):
        opt = torch.optim.Adam(params, lr=cfg.fit_lr)
        for it in range(iters):
            opt.zero_grad()
            G = torch.cat([torch.zeros(1, dtype=torch.float64), gm]) if use_g else torch.zeros(M, dtype=torch.float64)
            ld = a[None] + b[None] * tau[:, None]
            if len(kn):
                ld = ld + (hinge[:, None, :] * c[None]).sum(-1)
            r = (y - ld - (Xs @ sv)[:, None] - G[:, None]) * w
            loss = (r ** 2).sum()
            if len(kn):
                loss = loss + lc * sab(c).sum()
            if use_g:
                loss = loss + lg * (wg * sab(G[1:] - G[:-1])).sum()
            loss = loss / nv                                           # same optimum, stable step size
            loss.backward()
            opt.step()
            if it == iters // 2:
                for gr in opt.param_groups:
                    gr["lr"] = cfg.fit_lr / 4
        if use_g:
            with torch.no_grad():
                # the fit is invariant to moving theta' [tau, s(tau)] between gamma and (b_i, s): choose theta that
                # minimises the penalty on gamma (weighted L1 regression of its increments), so that a common drift
                # is assigned to b_i and the seasonal part to s, while gamma keeps only the jumps
                G = torch.cat([torch.zeros(1, dtype=torch.float64), gm]).numpy()
                Z = np.column_stack([tau.numpy()] + ([Xs.numpy()] if H > 0 else []))
                th = _lad(np.diff(G), np.diff(Z, axis=0), wg.numpy())
                Gn = G - Z @ th
                Gn = Gn - Gn[0]
                gm.copy_(torch.as_tensor(Gn[1:]))
                b += float(th[0])
                if H > 0:
                    sv += torch.as_tensor(th[1:])
                a -= float(Z[0] @ th)                                    # keeps the fitted values unchanged
                if rd + 1 < rounds:
                    wg = torch.as_tensor(cfg.g_delta / (np.abs(np.diff(Gn)) + cfg.g_delta))
    G = np.concatenate([[0.0], gm.detach().numpy()]) if use_g else np.zeros(M)
    a_ = a.detach().numpy() - b.detach().numpy() * tc                 # back to the uncentred time axis
    c_ = c.detach().numpy() if len(kn) else np.zeros((n, 0))
    return SlowFit(a_, b.detach().numpy(), c_, G, months, tau_m, kn, list(Ym.columns), valid, Ym.where(valid))


def sf_series(D, df, phys, U: Dict[int, pd.DataFrame], k: pd.Series, cfg: SFConfig, V=None, **fit_kw):
    """Monthly degradation signal S_i(m) averaged over seeds, plus the per-seed fits."""
    fits, S = {}, []
    for s, u in U.items():
        Ym, Nm = monthly_y(D, df, phys, u, k, cfg, V)
        f = fit_slow(Ym, Nm, df.index, cfg, **fit_kw)
        fits[s] = f; S.append(f.S())
    Sm = sum(S) / len(S) if S else pd.DataFrame()
    return Sm, fits


def clear_sky_series(D, df, phys, k: pd.Series, cfg: SFConfig, V=None) -> pd.DataFrame:
    """Control without learning: monthly median of P / (k P^exp) over clear daylight hours (k_t > kt_clear)."""
    Ym, Nm = monthly_y(D, df, phys, None, k, cfg, V, kt_min=cfg.kt_clear)
    return np.exp(Ym).where(Nm >= cfg.min_month_hours)


def sigmoid_series(models, df, phys, k, rcfg) -> pd.DataFrame:
    e = rul.stgnn_eta_hourly(models, df, scaled_phys(phys, k, list(next(iter(models.values())).D["pv_cols"])), rcfg)
    return rul.eta_series(e.get("eta"), None, rcfg, adjust=False) if e else pd.DataFrame()


# ============================================================================ P20 semi-synthetic loop
@dataclass
class SFResult:
    rows: pd.DataFrame
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    examples: Dict[str, object] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


class _Sources:
    def __init__(self, D, C, sf_models, abl, cfg: SFConfig, rcfg, sens: bool):
        self.D, self.C, self.m, self.abl, self.cfg, self.rcfg, self.sens = D, C, sf_models, abl or {}, cfg, rcfg, sens
        self.k = next(iter(sf_models.values())).k if sf_models else calibrate_k(D, cfg)
        self.V = _valid(D, D["df"], D["phys"])
        self.timing = []

    def compute(self, df) -> Dict[str, pd.DataFrame]:
        D, cfg = self.D, self.cfg
        t0 = time.time()
        out = {}
        U = u_hourly(self.m, df, D["phys"]) if self.m else {}
        t_inf = time.time() - t0
        if U:
            out[SRC_SF], fits = sf_series(D, df, D["phys"], U, self.k, cfg, self.V)
            out[SRC_NOG], _ = sf_series(D, df, D["phys"], U, self.k, cfg, self.V, use_g=False)
            out[SRC_NOBRK], _ = sf_series(D, df, D["phys"], U, self.k, cfg, self.V, use_breaks=False)
            if self.sens:
                for km in cfg.sens_knots:
                    out[f"SF sensitivity: knots {km} months"], _ = sf_series(D, df, D["phys"], U, self.k, cfg, self.V,
                                                                             knot_months=km)
                for lm in cfg.sens_lam:
                    out[f"SF sensitivity: l_c, l_g x {lm:g}"], _ = sf_series(D, df, D["phys"], U, self.k, cfg, self.V,
                                                                             lam_mult=lm)
            out["_fits"] = fits
        out[SRC_CS] = clear_sky_series(D, df, D["phys"], self.k, cfg, self.V)
        if SRC_NOPLUS in self.abl:
            Un = u_hourly(self.abl[SRC_NOPLUS], df, D["phys"])
            out[SRC_NOPLUS], _ = sf_series(D, df, D["phys"], Un, self.k, cfg, self.V)
        if SRC_SIGCAL in self.abl:
            out[SRC_SIGCAL] = sigmoid_series(self.abl[SRC_SIGCAL], df, D["phys"], self.k, self.rcfg)
        self.timing.append(dict(inference_s=round(t_inf, 1), total_s=round(time.time() - t0, 1)))
        return out


def run_p20(D, C, sf_models: Dict[int, FrozenSF], rulss_res=None, rul_res=None, ss_res=None, frozen=None,
            ablation_models: Optional[Dict[str, dict]] = None, placement_seeds: Sequence[int] = (0, 1, 2),
            cfg: Optional[SFConfig] = None, ss_cfg=None, rcfg=None, sensitivity: bool = True,
            out_dir: Optional[str] = "results/eta_sf") -> SFResult:
    """P20: semi-synthetic RUL scenarios of section 20 + real fleet + overgeneration absorption."""
    import pv_rul_semisynth as prs
    cfg = cfg or SFConfig()
    t0 = time.time()
    if rulss_res is not None:
        ss_cfg = ss_cfg or rulss_res.cfg; rcfg = rcfg or rulss_res.rcfg
        placement_seeds = rulss_res.meta.get("placements", placement_seeds)
    ss_cfg = ss_cfg or prs.RULSSConfig()
    rcfg = rcfg or rul.RULConfig(n_boot=ss_cfg.rul_boot)
    fps = {s: m.fingerprint() for s, m in sf_models.items()}
    df0 = D["df"].copy()
    src = _Sources(D, C, sf_models, ablation_models, cfg, rcfg, sensitivity)
    clean = src.compute(D["df"])
    rng = np.random.default_rng(ss_cfg.seed_offset + 7)
    rows, examples = [], {"clean_fits": clean.get("_fits")}
    for ps in placement_seeds:
        roles = prs.plan_roles(D, ss_cfg, ps)
        for sc in ss_cfg.scenarios:
            fac = prs.factors(D, roles, sc, ss_cfg)
            df1 = prs.apply(D, fac)
            inj = src.compute(df1)
            tr = prs.truth(D, roles, fac, src.V, D["ca"].cov_m >= rcfg.min_cov, rcfg).set_index("column")
            if ps == placement_seeds[0] and "_fits" in inj:
                examples[sc] = dict(fits=inj["_fits"], roles=roles, fac={c: f for c, (f, _) in fac.items()}, truth=tr)
            for name, S1 in inj.items():
                if name.startswith("_") or S1 is None or not len(S1):
                    continue
                R = prs._ratio(S1, clean[name])
                for _, r in roles.iterrows():
                    c = r["column"]
                    base = dict(placement=ps, scenario=sc, source=name, column=c, plant=r["plant"],
                                cohort=int(r["cohort"]), role=r["role"], r_plant=r["r_plant"], **tr.loc[c].to_dict())
                    if c not in R.columns:
                        rows.append(dict(base, status=rul.ST_NA)); continue
                    o = rul.plant_rul(R[c], 12, rcfg, rcfg.min_pairs_pr, rng)
                    rows.append(dict(base, **{k: o[k] for k in ("status", "n_pairs", "rate_pct_per_yr", "rate_lo",
                                                              "rate_hi", "level", "rul", "rul_lo", "rul_hi")}))
            _log(f"placement {ps}, {sc}: {len(inj) - ('_fits' in inj)} sources ({time.time() - t0:.0f}s)")
    assert D["df"].equals(df0), "clean data modified"
    for s, m in sf_models.items():
        assert m.fingerprint() == fps[s], "slow-fast weights changed"
    R = prs._derive(pd.DataFrame(rows), rcfg)
    res = SFResult(rows=R, examples=examples,
                   meta=dict(placements=list(placement_seeds), sf_seeds=list(sf_models), cfg=cfg.__dict__,
                             ss_cfg=ss_cfg, rcfg=rcfg, weights_unchanged=True, timing=src.timing,
                             train_time_s={s: m.ckpt["meta"].get("train_time_s") for s, m in sf_models.items()},
                             k=src.k.to_dict(), seconds=None))
    res.examples["clean_series"] = {k: v for k, v in clean.items() if not k.startswith("_")}
    res.examples["index"] = D["df"].index
    res.tables = build_tables(res, rulss_res, rul_res, cfg, D)
    if ss_res is not None and getattr(ss_res, "plans", None):
        res.tables["overgen_absorption"] = overgen_absorption(D, C, sf_models, ss_res, frozen,
                                                              (ablation_models or {}).get(SRC_NOPLUS), cfg)
    res.meta["seconds"] = round(time.time() - t0)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        R.to_csv(os.path.join(out_dir, "eta_sf_rows.csv"), index=False)
        for k, t in res.tables.items():
            t.to_csv(os.path.join(out_dir, f"eta_sf_{k}.csv"), index=False)
    _log(f"done in {res.meta['seconds']}s")
    return res


# ============================================================================ additional analyses
def overgen_absorption(D, C, sf_models, ss_res, frozen=None, noplus=None, cfg: Optional[SFConfig] = None) -> pd.DataFrame:
    """Share of the injected excess power (overgeneration events of section 10) absorbed by the head:
    (f_inj / f_clean - 1) / (P_inj / P_clean - 1) for the slow-fast head, (eta_inj / eta_clean - 1) / (...)
    for the frozen sigmoid head; median over event hours, then mean over events, by strength."""
    import pv_semisynth_gen as ssg
    cfg = cfg or SFConfig()
    heads = {"Slow-fast f (alpha_+ > 0)": ("sf", sf_models)}
    if noplus:
        heads["Slow-fast f, no alpha_+"] = ("sf", noplus)
    if frozen:
        heads["Sigmoid eta (frozen detection model)"] = ("sig", frozen)
    pv = list(D["pv_cols"]); rated = _rated(D)

    def head_vals(kind, models, df):
        if kind == "sf":
            U = u_hourly(models, df, D["phys"])
            return sum(np.exp(u) for u in U.values()) / len(U)
        return rul.stgnn_eta_hourly(models, df, D["phys"], rul.RULConfig()).get("eta").reindex(df.index)

    base = {h: head_vals(k, m, D["df"]) for h, (k, m) in heads.items()}
    rows = []
    for ps, plan in ss_res.plans.items():
        L = plan.labels[(plan.labels["scenario"] == "overgen") & (plan.labels["duration"] != "short")]
        if not len(L):
            continue
        real = ssg.apply_plan(D, C, plan)
        vals = {h: head_vals(k, m, real.df) for h, (k, m) in heads.items()}
        for _, e in L.iterrows():
            c = e["column"]
            sl = slice(pd.Timestamp(e["start"]), pd.Timestamp(e["end"]))
            p0, p1 = D["df"].loc[sl, c], real.df.loc[sl, c]
            day = p0 > cfg.day_frac * rated[pv.index(c)]
            with np.errstate(divide="ignore", invalid="ignore"):
                m = (p1 / p0 - 1)[day]
            for h in heads:
                v0, v1 = base[h].loc[sl, c][day], vals[h].loc[sl, c][day]
                share = ((v1 / v0 - 1) / m).replace([np.inf, -np.inf], np.nan).dropna()
                if len(share):
                    rows.append(dict(placement=ps, event_id=e["event_id"], strength=e["strength"], head=h,
                                     share=float(np.clip(share.median(), -1, 2)), hours=len(share)))
    E = pd.DataFrame(rows)
    if not len(E):
        return E
    T = E.groupby(["head", "strength"])["share"].agg(["mean", "count"]).unstack("strength")
    T.columns = [f"{'Absorbed share' if a == 'mean' else 'Events'} at {int(round(s * 100))} %" for a, s in T.columns]
    T = T.reset_index().rename(columns={"head": "Head"})
    T.insert(1, "Absorbed share (all)", E.groupby("head")["share"].mean().reindex(T["Head"]).to_numpy())
    return T


def real_fleet(res_clean: Dict[str, pd.DataFrame], D, rul_res=None, rcfg=None) -> Dict[str, pd.DataFrame]:
    """RUL / rate of the slow-fast and clear-sky sources on the real fleet and agreement with the section-19 sources."""
    from scipy.stats import spearmanr
    rcfg = rcfg or rul.RULConfig()
    coh = D["ca"].cohorts
    P = pd.concat([rul.rul_table(S, 12, coh, n, rcfg, rcfg.min_pairs_pr) for n, S in res_clean.items()
                   if n in (SRC_SF, SRC_CS) and S is not None and len(S)], ignore_index=True)
    A = []
    if rul_res is not None and len(rul_res.plants):
        Q = rul_res.plants
        for a in (SRC_SF, SRC_CS):
            ra = P[P["source"] == a].set_index("column")["rate_pct_per_yr"]
            for b in Q["source"].unique():
                rb = Q[Q["source"] == b].set_index("column")["rate_pct_per_yr"]
                j = pd.concat([ra, rb], axis=1, join="inner").dropna()
                if len(j) >= 3:
                    rho = spearmanr(j.iloc[:, 0], j.iloc[:, 1]).statistic
                    A.append({"Source A": a, "Source B": b, "Plants": len(j), "Spearman rho": rho,
                              "Sign agreement": float((np.sign(j.iloc[:, 0]) == np.sign(j.iloc[:, 1])).mean()),
                              "Median rate A, %/yr": float(j.iloc[:, 0].median()),
                              "Median rate B, %/yr": float(j.iloc[:, 1].median())})
    return {"real_plants": P, "real_agreement": pd.DataFrame(A)}


def fleet_term_table(fits: Dict[int, SlowFit]) -> pd.DataFrame:
    if not fits:
        return pd.DataFrame()
    G = pd.concat({s: f.g() for s, f in fits.items()}, axis=1)
    out = pd.DataFrame({"month": G.index, "g mean": G.mean(1).to_numpy(), "g min": G.min(1).to_numpy(),
                        "g max": G.max(1).to_numpy()})
    return out


def build_tables(res: SFResult, rulss_res=None, rul_res=None, cfg: Optional[SFConfig] = None,
                 D: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    import pv_rul_semisynth as prs
    cfg = cfg or SFConfig()
    R = res.rows
    main = R[~R["source"].str.startswith("SF sensitivity")]
    sens = R[R["source"].str.startswith("SF sensitivity") | (R["source"] == SRC_SF)]
    pool = main
    if rulss_res is not None and len(rulss_res.rows):
        pool = pd.concat([rulss_res.rows, main], ignore_index=True)
    ss_cfg = res.meta.get("ss_cfg") or prs.RULSSConfig()
    rr = prs.RULSSResult(rows=pool, tables={}, cfg=ss_cfg, rcfg=res.meta.get("rcfg") or rul.RULConfig(),
                         meta=dict(placements=res.meta.get("placements"), sources=list(pool["source"].unique())))
    T = {k: v for k, v in prs.build_tables(rr).items()}
    T["design"] = pd.DataFrame([
        {"Item": "Model", "Value": "eta~ = d_i(t) g(t) f_it on k_i P_exp; f = exp(u), |u| <= %.0f" % cfg.u_clamp},
        {"Item": "Training weights (a_f, a_+, a_c, a_g)", "Value": f"{cfg.alpha_f:g}, {cfg.alpha_plus:g}, "
                                                                 f"{cfg.alpha_c:g}, {cfg.alpha_g:g}"},
        {"Item": "Knots", "Value": f"every {cfg.knot_months} months"},
        {"Item": "Re-estimation", "Value": f"monthly median of log(P/(k P_exp)) - u, k_t > {cfg.kt_min}, |u| < "
                                           f"{cfg.u_max}, >= {cfg.min_month_hours} h; l_c = {cfg.lam_c:g}, "
                                           f"l_g = {cfg.lam_g:g}; b_i unpenalised; gamma_0 = 0"},
        {"Item": "Calibration k_i", "Value": f"median P/P_exp, k_t > {cfg.kt_clear}, first {cfg.calib_months} valid "
                                             f"months (train)"},
        {"Item": "Clear-sky ratio control", "Value": f"monthly median of P/(k P_exp), k_t > {cfg.kt_clear}"},
        {"Item": "Seeds", "Value": ", ".join(map(str, res.meta.get("sf_seeds", [])))},
        {"Item": "Placements / scenarios", "Value": f"{res.meta.get('placements')} / {', '.join(ss_cfg.scenarios)}"},
    ])
    # sensitivity (main source vs re-estimation settings), cohort 1
    s1 = sens[sens["cohort"] == 1]
    if len(s1):
        T["sensitivity"] = (s1.groupby(["source", "scenario"])
                            .agg(n=("abs_rate_err", "size"), rate_mae=("abs_rate_err", "mean"),
                                 rate_bias=("rate_err", "mean"), balanced_acc=("correct", "mean"))
                            .reset_index().rename(columns={"source": "Setting", "scenario": "Scenario",
                                                           "rate_mae": "Rate MAE, p.p./yr", "rate_bias":
                                                               "Rate bias, p.p./yr", "balanced_acc": "Share correct status"}))
    # fleet term on the real data and the step recovered in "plant+step"
    T["fleet_term_real"] = fleet_term_table(res.examples.get("clean_fits") or {})
    st = res.examples.get("plant+step")
    if st:
        G = pd.concat({s: f.g() for s, f in st["fits"].items()}, axis=1).mean(1)
        G0 = pd.concat({s: f.g() for s, f in (res.examples.get("clean_fits") or {}).items()}, axis=1).mean(1)
        t = pd.Timestamp(ss_cfg.step_start)
        ratio = (G / G0)
        T["step_recovery"] = pd.DataFrame([{"Injected fleet step": ss_cfg.step,
                                            "Recovered by g (mean after / before)": float(
                                                ratio[ratio.index >= t].mean() / ratio[ratio.index < t].mean() - 1)}])
    cs = res.examples.get("clean_series", {})
    if cs and D is not None:
        T.update(real_fleet(cs, D, rul_res, res.meta.get("rcfg")))
    timing = pd.DataFrame(res.meta.get("timing") or [])
    T["cost"] = pd.DataFrame([
        {"Item": "Training per seed, s (mean)", "Value": float(np.nanmean([v for v in res.meta.get("train_time_s", {}).values()
                                                                           if v is not None] or [np.nan]))},
        {"Item": "Network pass of one record (all seeds), s (mean)",
         "Value": float(timing["inference_s"].mean()) if len(timing) else np.nan},
        {"Item": "All sources of one realisation, s (mean)",
         "Value": float(timing["total_s"].mean()) if len(timing) else np.nan},
        {"Item": "Realisations evaluated", "Value": float(len(timing))},
    ])
    return T


# ============================================================================ display / figures / export
TITLES = {
    "design": "Slow-fast efficiency head (P20): design",
    "overall": "P20: RUL sources on semi-synthetic data (cohort 1, all scenarios)",
    "comparison": "P20: RUL sources by scenario (cohort 1)",
    "by_rate": "P20: rate recovery by injected rate (cohort 1)",
    "cohort2": "P20: cohort 2 (conditional)",
    "paired": "P20: paired comparisons of the RUL sources (cohort 1, Holm-adjusted)",
    "step_recovery": "P20: fleet-wide step recovered by the fleet term g",
    "overgen_absorption": "P20: share of injected overgeneration absorbed by the efficiency head",
    "sensitivity": "P20: sensitivity of the slow-fast source to the knots and penalties",
    "real_agreement": "P20: agreement with the section-19 sources on the real fleet",
    "fleet_term_real": "P20: fleet term g(t) on the real fleet (mean and range over seeds)",
    "cost": "P20: computational cost",
}


def show(res: SFResult, digits: int = 3):
    try:
        from IPython.display import display
    except Exception:                                                     # pragma: no cover
        display = print
    for k in TITLES:
        t = res.tables.get(k)
        if t is not None and len(t):
            print(TITLES[k]); display(t.round(digits))


def plot_all(res: SFResult, fig_dir: Optional[str] = "results/figures") -> Dict[str, object]:
    import matplotlib.pyplot as plt
    figs = {}
    R = res.rows[res.rows["cohort"] == 1]
    # 1. decomposition example (plant+step, first degraded plant)
    ex = res.examples.get("plant+step") or res.examples.get("plant")
    if ex:
        roles = ex["roles"]; deg = roles[(roles["role"] == "degraded") & (roles["cohort"] == 1)]
        if len(deg):
            c = deg.iloc[0]["column"]
            fits = ex["fits"]; f0 = next(iter(fits.values()))
            fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
            d = pd.concat({s: np.exp(f.log_d()[c]) for s, f in fits.items()}, axis=1).mean(1)
            g = pd.concat({s: f.g() for s, f in fits.items()}, axis=1).mean(1)
            idx = res.examples.get("index")
            fac = pd.Series(np.asarray(ex["fac"][c], float), index=idx).resample("MS").mean() if idx is not None else None
            ax[0].plot(d.index, d / d.iloc[0], label="d_i(t) (slow station term)")
            ax[0].plot(g.index, g, label="g(t) (fleet term)")
            ax[0].plot(d.index, (d * g) / (d * g).iloc[0], ls="--", label="d_i g")
            if fac is not None:
                ax[0].plot(fac.index, fac / fac.iloc[0], color="k", lw=0.8, ls=":", label="injected factor")
            ax[0].set_title(f"Decomposition, {rul._short(c)} ({deg.iloc[0]['r_plant']:g} %/yr + fleet step)", fontsize=8)
            ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3); ax[0].set_ylabel("Relative level")
            ax[1].scatter(f0.y.index, np.exp(f0.y[c]), s=10, color="#7f7f7f", label="monthly exp(y_im), seed %s"
                          % next(iter(fits)))
            ax[1].plot(f0.months, np.exp(f0.log_d()[c] + f0.gamma), color="#c55a11", label="fitted d_i g")
            ax[1].set_title("Re-estimation on the modified series", fontsize=8); ax[1].legend(fontsize=7)
            ax[1].grid(alpha=0.3)
            for a_ in ax:
                a_.tick_params(axis="x", labelsize=7, rotation=30)
            fig.tight_layout(); figs["decomposition"] = fig
    # 2. estimated vs true rate
    srcs = [s for s in (SRC_SF, SRC_CS, SRC_NOG, SRC_NOBRK, SRC_NOPLUS, SRC_SIGCAL) if s in set(R["source"])]
    if srcs:
        nc = min(3, len(srcs)); nr = int(np.ceil(len(srcs) / nc))
        fig2, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 3.0 * nr), sharex=True, sharey=True, squeeze=False)
        for ax in axes.flat[len(srcs):]:
            ax.set_visible(False)
        for ax, s in zip(axes.flat, srcs):
            g = R[R["source"] == s]
            for sc, mk in zip(g["scenario"].unique(), "os^"):
                h = g[g["scenario"] == sc]
                ax.scatter(h["r_true"], h["rate_pct_per_yr"], s=10, marker=mk, alpha=0.7, label=sc)
            lim = [min(-5, R["r_true"].min() - 0.5), 1.5]
            ax.plot(lim, lim, "k--", lw=0.7); ax.set_title(s, fontsize=8); ax.grid(alpha=0.3)
        for ax in axes[-1]:
            ax.set_xlabel("True rate, %/yr")
        for ax in axes[:, 0]:
            ax.set_ylabel("Estimated rate, %/yr")
        axes[0][0].legend(fontsize=6)
        fig2.tight_layout(); figs["rates"] = fig2
    # 3. g(t) on the real fleet
    G = res.tables.get("fleet_term_real", pd.DataFrame())
    if len(G):
        fig3, ax = plt.subplots(figsize=(5.5, 2.8))
        ax.plot(G["month"], G["g mean"], marker="o", ms=3, label="g(t), mean over seeds")
        ax.fill_between(G["month"], G["g min"], G["g max"], alpha=0.25, label="range over seeds")
        ax.axvline(pd.Timestamp(BOUNDARY), color="k", lw=0.7, ls=":")
        ax.set_ylabel("Fleet term g"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        ax.set_title("Fleet term on the real record", fontsize=9); fig3.autofmt_xdate(); fig3.tight_layout()
        figs["fleet_term"] = fig3
    # 4. overgeneration absorption
    O = res.tables.get("overgen_absorption", pd.DataFrame())
    if len(O):
        cols = [c for c in O.columns if c.startswith("Absorbed share at")]
        fig4, ax = plt.subplots(figsize=(5.2, 3.0))
        w = 0.8 / len(O)
        for i, (_, r) in enumerate(O.iterrows()):
            ax.bar(np.arange(len(cols)) + i * w - 0.4 + w / 2, r[cols].astype(float), w, label=r["Head"])
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.split()[-2] + " %" for c in cols])
        ax.set_xlabel("Injected overgeneration"); ax.set_ylabel("Absorbed share")
        ax.axhline(0, color="k", lw=0.6); ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)
        ax.set_title("Excess power absorbed by the efficiency head", fontsize=9); fig4.tight_layout()
        figs["overgen"] = fig4
    # 5. sensitivity
    S = res.tables.get("sensitivity", pd.DataFrame())
    if len(S):
        fig5, ax = plt.subplots(figsize=(6.2, 3.0))
        P = S.pivot_table(index="Setting", columns="Scenario", values="Rate MAE, p.p./yr")
        P.plot.barh(ax=ax, width=0.8)
        ax.set_xlabel("Rate MAE, p.p./yr"); ax.set_ylabel(""); ax.grid(axis="x", alpha=0.3); ax.legend(fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title("Sensitivity of the slow-fast source", fontsize=9); fig5.tight_layout()
        figs["sensitivity"] = fig5
    if fig_dir:
        os.makedirs(fig_dir, exist_ok=True)
        for k, f in figs.items():
            f.savefig(os.path.join(fig_dir, f"fig_eta_sf_{k}.png"), dpi=200, bbox_inches="tight")
    return figs


def export_latex(res: SFResult, out_dir: str = "results/eta_sf") -> Dict[str, str]:
    import pv_semisynth_eval as sse
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for k, t in res.tables.items():
        if t is None or not len(t) or k in ("real_plants",):
            continue
        p = os.path.join(out_dir, f"eta_sf_{k}.tex")
        with open(p, "w", encoding="utf-8") as f:
            f.write(sse.df_to_latex(t, TITLES.get(k, k) + ".", f"tab:eta_sf_{k}", digits=3))
        paths[k] = p
    return paths


def zip_outputs(out_dir: str = "results/eta_sf", fig_dir: str = "results/figures",
                name: str = "eta_sf_results.zip") -> str:
    z = os.path.join(out_dir, name)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(os.listdir(out_dir)):
            if f.endswith((".tex", ".csv")):
                zf.write(os.path.join(out_dir, f), f)
        if fig_dir and os.path.isdir(fig_dir):
            for f in sorted(os.listdir(fig_dir)):
                if f.startswith("fig_eta_sf_") and f.endswith(".png"):
                    zf.write(os.path.join(fig_dir, f), f)
    return z
