#!/usr/bin/env python
"""Runtime benchmark and cost forecast for the full notebook (hidden = 32 / 64).

Stand-alone tool: it imports the project modules read-only and changes nothing in them.
Run it on the rented machine itself (e.g. Immers.cloud 4 x RTX 4090) before the full run:

    python tools/bench_runtime.py --cache results/cache --hiddens 32 64 \
        --procs_per_gpu 4 --price 370.97 --currency RUB

What is measured (per hidden, real data from results/cache/data.pkl + clusters.pkl):
  * training: seconds per epoch (``fit``), calibration, model construction;
  * GPU passes: calibration pass, clean test pass, one injected placement pass
    (the units of ``pv_semisynth_sensitivity.collect_model``);
  * CPU post-processing of one (model, placement): detection metrics + b1 with SPS and
    Kalman (``pv_semisynth_eval.run_semisynthetic`` minus its scoring time);
  each twice: one process alone ("single") and all slots busy at once ("loaded",
  procs_per_gpu x n_gpus concurrent workers, the configuration of the real run).

Forecast: the measured units are inserted into the notebook workload (WORKLOAD below:
5 seeds, 3 placements, two runs SPS and Kalman, notebook split into per-seed jobs) and
scheduled on procs_per_gpu x n_gpus slots (longest-job-first list scheduling with stage
dependencies).  Output (English): results/bench/bench_runtime.{md,json,csv}.

Fixture smoke test without real data / GPU:  python tools/bench_runtime.py --fixture
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pickle
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ============================================================================ workload of ONE run
# Per training seed (the notebook is split into one job per seed and section group).
#   train:   list of hidden kinds: "h" = the hidden under test, 64 = fixed at 64 in the notebook
#   collect: GPU forward units per model = build + cal pass + clean pass + P injected passes
#   post:    CPU post-processing of (model, placement) pairs, measured with SPS + Kalman b1
# Sections 5, 15, 16 use hidden=64 in the notebook regardless of the setting under test.
WORKLOAD = {
    "stage1": {                     # main notebook, one job per seed
        "S5 real data (baseline + multiview)": dict(train=[64, 64], clean=2),
        "S10 semi-synthetic (frozen STGNN)":   dict(train=["h"], collect=1, post=1.0),
        "S11 sensitivity":                     dict(collect=1, post=1.0),
        "S12 fixes":                           dict(collect=1, post=1.0),
        "S13 FCM ablation (cached raw)":       dict(post=1.0),
        "S14 value checks (cached raw)":       dict(post=1.0),
        "S15 STGNN-mm (2 variants)":           dict(train=[64, 64], collect=3, post=3.0),
        "S16 STGNN-fmm":                       dict(train=[64], collect=1, post=2.0),
        "S17 configuration":                   dict(collect=1, post=1.0),
        "S18 RUL semi-synthetic":              dict(collect=1, post=1.0),
        "S22 Brier score":                     dict(post=0.1),
    },
    "stage2": {                     # additional notebooks 23-25, one job per seed and section
        "S23 masked STGNN":                    dict(train=["h"], collect=1, post=2.0),
        "S24 slow-fast (SF, no alpha+, sigmoid-cal)": dict(train=["h"] * 3, collect=3, post=3.0),
        "S25 component ablation (B..G100 + A)": dict(train=["h"] * 7, collect=8, post=8.0),
    },
}
SEEDS, PLACEMENTS, RUNS = 5, 3, ("sps", "kalman")


# ============================================================================ worker
def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2   # Linux: KiB


def worker(a) -> dict:
    import numpy as np
    import torch
    torch.set_num_threads(max(1, a.threads))
    import pv_semisynth_eval as sse
    import pv_semisynth_gen as ssg
    import pv_semisynth_sensitivity as sss
    from pv_stgnn_unsupervised import UnsupervisedSTGNN

    dev = "cuda" if (a.device != "cpu" and torch.cuda.is_available()) else "cpu"
    t0 = time.perf_counter()
    D = pickle.load(open(a.data, "rb")); C = pickle.load(open(a.clusters, "rb"))
    r = dict(hidden=a.hidden, device=dev, gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
             threads=a.threads, t_load=time.perf_counter() - t0)
    T = lambda: (torch.cuda.synchronize() if dev == "cuda" else None) or time.perf_counter()

    # ---- training (identical to FrozenSTGNN.train, with timers)
    t = T()
    kw = sse.pipe_kwargs(D, C, "multiview", 48, a.hidden, a.seed, dev); g = kw.pop("graph")
    with contextlib.redirect_stdout(io.StringIO()):
        pipe = UnsupervisedSTGNN(D["df"], g, D["phys"], **kw)
        pipe.split(sse.BOUNDARY, val_fraction=0.1)
    r["t_build_train"] = T() - t
    t = T()
    with contextlib.redirect_stdout(io.StringIO()):
        pipe.fit(epochs=a.epochs, batch_size=64, patience=99, train_stride=1, verbose=False)
    r["t_epoch"] = (T() - t) / a.epochs
    r["n_train_windows"] = int(len(pipe._fit_idx))
    t = T()
    with contextlib.redirect_stdout(io.StringIO()):
        pipe.calibrate(q=0.995, cal_stride=2)
    r["t_calibrate"] = T() - t
    ck = sse.make_checkpoint(pipe, dict(variant="multiview", seed=a.seed, window=48, hidden=a.hidden))
    r["n_params"] = int(sum(p.numel() for p in pipe.model.parameters()))
    del pipe
    mdl = sse.FrozenSTGNN(ck, D, C, "multiview", 48, a.hidden, a.seed, dev, source="benchmark")

    # ---- GPU passes (units of collect_model)
    t = T(); p = mdl.build(D["df"], D["phys"]); r["t_build_eval"] = T() - t
    t = T(); sss._collect(p, p.ds_tr, np.asarray(p._fit_idx)[::2], 64); r["t_pass_cal"] = T() - t
    t = T(); sss._collect(p, p.ds_te, p.ds_te.idx, 64); r["t_pass_clean"] = T() - t
    del p
    t = time.perf_counter()
    plan = ssg.plan_semisynthetic(D, C, seed=0); real = ssg.apply_plan(D, C, plan)
    r["t_generate"] = time.perf_counter() - t
    p = mdl.build(real.df, real.phys)
    t = T(); sss._collect(p, p.ds_te, p.ds_te.idx, 64); r["t_pass_inj"] = T() - t
    del p

    # ---- CPU post-processing of one (model, placement): run_semisynthetic minus scoring
    score_t = []
    orig = mdl.score

    def timed(*args, **kws):
        s = T(); out = orig(*args, **kws); score_t.append(T() - s); return out
    mdl.score = timed                                   # instance attribute only
    t = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        sse.run_semisynthetic(D, C, {a.seed: mdl}, placement_seeds=[0], estimators=tuple(a.estimators),
                              cache_dir=None, keep_examples=False)
    tot = time.perf_counter() - t
    r["t_score_clean"], r["t_score_inj"] = score_t[0], score_t[-1]
    r["t_post"] = tot - sum(score_t)
    r["weights_unchanged"] = bool(mdl.unchanged())
    if dev == "cuda":
        r["gpu_mem_gb"] = torch.cuda.max_memory_reserved() / 1024 ** 3
    r["rss_gb"] = _peak_rss_gb()
    r["t_total"] = time.perf_counter() - t0
    return r


# ============================================================================ launcher
def launch(a, hidden: int, n_proc: int, n_gpus: int, threads: int, tag: str) -> List[dict]:
    os.makedirs(a.out, exist_ok=True)
    procs, outs = [], []
    for i in range(n_proc):
        out = os.path.join(a.out, f"_w_{tag}_h{hidden}_{i}.json")
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
        if getattr(a, "fixture", False):
            env["PYTHONPATH"] = os.pathsep.join([ROOT, os.path.join(ROOT, "tests"), env.get("PYTHONPATH", "")])
        if n_gpus > 0:
            env["CUDA_VISIBLE_DEVICES"] = str(i % n_gpus)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--hidden", str(hidden),
               "--data", a.data, "--clusters", a.clusters, "--epochs", str(a.epochs),
               "--threads", str(threads), "--seed", str(i), "--wout", out, "--device", a.device,
               "--estimators", *a.estimators]
        procs.append(subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=subprocess.DEVNULL,
                                      stderr=open(out + ".log", "w")))
        outs.append(out)
    for p in procs:
        p.wait()
    res = []
    for o, p in zip(outs, procs):
        if p.returncode != 0 or not os.path.exists(o):
            raise RuntimeError(f"benchmark worker failed, see {o}.log")
        res.append(json.load(open(o)))
    return res


UNITS = ("t_epoch", "t_calibrate", "t_build_train", "t_build_eval", "t_pass_cal", "t_pass_clean",
         "t_pass_inj", "t_generate", "t_score_clean", "t_score_inj", "t_post")


def summarise(ws: List[dict], how: str) -> Dict[str, float]:
    import numpy as np
    f = {"mean": np.mean, "min": np.min, "max": np.max}[how]
    return {k: float(f([w[k] for w in ws])) for k in UNITS}


# ============================================================================ forecast
@dataclass
class Job:
    name: str
    run: str
    stage: int
    minutes: float
    deps: List[str] = field(default_factory=list)


def unit_minutes(u: Dict[int, Dict[str, float]], item: dict, h: int, epochs_eff: float, P: int) -> float:
    """Minutes of one section item for one seed, from measured unit seconds."""
    s = 0.0
    for kind in item.get("train", []):
        hh = h if kind == "h" else int(kind)
        x = u[hh]
        s += x["t_build_train"] + epochs_eff * x["t_epoch"] + x["t_calibrate"]
    x = u[h]
    n_col = item.get("collect", 0)
    s += n_col * ((1 + P) * x["t_build_eval"] + x["t_pass_cal"] + x["t_pass_clean"] + P * x["t_pass_inj"]
                  + P * x["t_generate"])
    s += item.get("clean", 0) * (x["t_build_eval"] + x["t_pass_clean"])
    s += item.get("post", 0.0) * P * x["t_post"]
    return s / 60.0


def build_jobs(u, h, epochs_eff, agg_min, prep_min, seeds=SEEDS, P=PLACEMENTS) -> List[Job]:
    jobs = []
    for run in RUNS:
        jobs.append(Job(f"{run}:prep", run, 0, prep_min))
        s1 = []
        for s in range(seeds):
            m = sum(unit_minutes(u, it, h, epochs_eff, P) for it in WORKLOAD["stage1"].values())
            jobs.append(Job(f"{run}:main:seed{s}", run, 1, m, [f"{run}:prep"])); s1.append(jobs[-1].name)
        jobs.append(Job(f"{run}:agg1", run, 1, agg_min, s1))
        s2 = []
        for sec, it in WORKLOAD["stage2"].items():
            for s in range(seeds):
                jobs.append(Job(f"{run}:{sec.split()[0]}:seed{s}", run, 2,
                                unit_minutes(u, it, h, epochs_eff, P), [f"{run}:agg1"]))
                s2.append(jobs[-1].name)
        jobs.append(Job(f"{run}:agg2", run, 2, agg_min, s2))
    return jobs


def schedule(jobs: List[Job], slots: int) -> float:
    """List scheduling, longest ready job first; returns the makespan in minutes."""
    import heapq
    done_at: Dict[str, float] = {}
    pending = {j.name: j for j in jobs}
    free = [0.0] * slots
    heapq.heapify(free)
    while pending:
        t_free = heapq.heappop(free)
        ready = [j for j in pending.values() if all(d in done_at for d in j.deps)]
        if not ready:
            raise RuntimeError("dependency cycle")
        # earliest start for each ready job on this slot
        cand = [(max(t_free, max([done_at[d] for d in j.deps], default=0.0)), -j.minutes, j.name) for j in ready]
        start, _, name = min(cand)
        j = pending.pop(name)
        done_at[name] = start + j.minutes
        heapq.heappush(free, done_at[name])
    return max(done_at.values())


def forecast(units_single, units_loaded, hiddens, slots, epochs_rng, agg_min, prep_min, setup_h, price):
    rows = []
    for h in hiddens:
        for label, how, ep in (("low", "min", epochs_rng[0]), ("central", "mean", sum(epochs_rng) / 2),
                               ("high", "max", epochs_rng[1])):
            uL = {hh: units_loaded[hh][how] for hh in units_loaded}
            uS = {hh: units_single[hh][how] for hh in units_single}
            jobs = build_jobs(uL, h, ep, agg_min, prep_min)
            wall = schedule(jobs, slots) / 60.0
            seq = sum(j.minutes for j in build_jobs(uS, h, ep, agg_min, prep_min)) / 60.0
            proc_h = sum(j.minutes for j in jobs) / 60.0
            billed = wall + setup_h
            rows.append(dict(hidden=h, case=label, epochs_eff=ep, sequential_single_h=round(seq, 2),
                             process_hours_loaded=round(proc_h, 1), wall_h=round(wall, 2),
                             billed_h=round(billed, 2), cost=round(billed * price, 0)))
    return rows


def per_section(units, h, epochs_eff, P=PLACEMENTS):
    rows = []
    for st, items in WORKLOAD.items():
        for sec, it in items.items():
            rows.append(dict(stage=st, section=sec, minutes_per_seed=round(unit_minutes(units, it, h, epochs_eff, P), 1)))
    return rows


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="results/cache", help="folder with data.pkl and clusters.pkl")
    ap.add_argument("--hiddens", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--gpus", type=int, default=None, help="default: torch.cuda.device_count()")
    ap.add_argument("--procs_per_gpu", type=int, default=4)
    ap.add_argument("--threads", type=int, default=None, help="threads per process (default: cpus // slots)")
    ap.add_argument("--epochs", type=int, default=2, help="epochs actually run in the benchmark")
    ap.add_argument("--epochs_eff", type=float, nargs=2, default=[10, 15],
                    help="range of effective epochs in the real run (early stopping, max 15)")
    ap.add_argument("--estimators", nargs="+", default=["sps", "kalman"])
    ap.add_argument("--price", type=float, default=370.97, help="rent per hour")
    ap.add_argument("--currency", default="RUB")
    ap.add_argument("--setup_h", type=float, default=0.75, help="install + upload + checks, hours")
    ap.add_argument("--agg_min", type=float, default=10.0, help="per-run aggregation after each stage, min")
    ap.add_argument("--prep_min", type=float, default=15.0, help="per-run data/estimator preparation, min")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/bench")
    ap.add_argument("--fixture", action="store_true", help="smoke test on the synthetic fixture (CPU)")
    ap.add_argument("--skip_loaded", action="store_true", help="only the single-process level")
    # worker mode
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--hidden", type=int, default=32, help=argparse.SUPPRESS)
    ap.add_argument("--data", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--clusters", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--wout", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.worker:
        r = worker(a)
        json.dump(r, open(a.wout, "w"), indent=1)
        return

    os.chdir(ROOT)
    if a.fixture:
        sys.path[:0] = [os.path.join(ROOT, "tests")]
        import _semisynth_fixture as fxt
        D, C = fxt.make(n_pv=10, cohorts=True)
        tmp = tempfile.mkdtemp(prefix="bench_fx_")
        a.data, a.clusters = os.path.join(tmp, "data.pkl"), os.path.join(tmp, "clusters.pkl")
        pickle.dump(D, open(a.data, "wb")); pickle.dump(C, open(a.clusters, "wb"))
        a.device, a.epochs = "cpu", 1
    else:
        a.data, a.clusters = os.path.join(a.cache, "data.pkl"), os.path.join(a.cache, "clusters.pkl")
        for f in (a.data, a.clusters):
            if not os.path.exists(f):
                sys.exit(f"{f} not found: run `python run_pipeline.py --stage prep --xlsx <data>` "
                         f"(or the first notebook sections) once to create it")
    try:
        import torch
        n_gpu = torch.cuda.device_count() if a.device != "cpu" else 0
    except ImportError:
        n_gpu = 0
    n_gpu = a.gpus if a.gpus is not None else n_gpu
    slots = max(1, a.procs_per_gpu * max(n_gpu, 1)) if not a.fixture else 2
    threads = a.threads or max(1, (os.cpu_count() or 2) // slots)
    print(f"benchmark: GPUs={n_gpu}, slots={slots}, threads/process={threads}, epochs={a.epochs}, "
          f"hiddens={a.hiddens}")

    t_bench = time.perf_counter()
    raw, single, loaded = {}, {}, {}
    for h in a.hiddens:
        print(f"hidden={h}: single process ...", flush=True)
        ws = launch(a, h, 1, n_gpu, max(threads, 1) if a.fixture else max(threads, 4), "single")
        single[h] = {k: summarise(ws, k) for k in ("mean", "min", "max")}
        if a.skip_loaded:
            loaded[h] = single[h]; wl = []
        else:
            print(f"hidden={h}: {slots} concurrent processes ...", flush=True)
            wl = launch(a, h, slots, n_gpu, threads, "loaded")
            loaded[h] = {k: summarise(wl, k) for k in ("mean", "min", "max")}
        raw[h] = dict(single=ws, loaded=wl)
    # hidden=64 units are needed for sections fixed at 64 even if only 32 is tested
    if 64 not in single:
        print("hidden=64 not benchmarked: sections 5/15/16 use the hidden=32 units (underestimate)")
        single[64], loaded[64] = single[a.hiddens[0]], loaded[a.hiddens[0]]
    bench_h = (time.perf_counter() - t_bench) / 3600

    rows = forecast(single, loaded, a.hiddens, slots, a.epochs_eff, a.agg_min, a.prep_min, a.setup_h, a.price)
    sec_rows = {h: per_section({hh: loaded[hh]["mean"] for hh in loaded}, h, sum(a.epochs_eff) / 2)
                for h in a.hiddens}

    # ---- report (English)
    import pandas as pd
    os.makedirs(a.out, exist_ok=True)
    U = pd.DataFrame([dict(hidden=h, level=lvl, **{k: round(v, 2) for k, v in d["mean"].items()})
                      for h in a.hiddens for lvl, d in (("single", single[h]), ("loaded", loaded[h]))])
    extra = pd.DataFrame([dict(hidden=h, level=lvl, n_params=w[0]["n_params"],
                               n_train_windows=w[0]["n_train_windows"],
                               gpu_mem_gb=round(max(x.get("gpu_mem_gb", 0) for x in w), 2),
                               rss_gb=round(max(x["rss_gb"] for x in w), 2),
                               weights_unchanged=all(x["weights_unchanged"] for x in w))
                          for h in a.hiddens for lvl, w in raw[h].items() if w])
    F = pd.DataFrame(rows)
    F["cost"] = F["cost"].map(lambda v: f"{v:,.0f} {a.currency}")
    md = [f"# Runtime benchmark and cost forecast\n",
          f"GPUs: {n_gpu}; slots: {slots} ({a.procs_per_gpu} per GPU); threads per process: {threads}; "
          f"benchmark epochs: {a.epochs}; effective epochs: {a.epochs_eff[0]:g}-{a.epochs_eff[1]:g}; "
          f"price: {a.price:g} {a.currency}/h; setup: {a.setup_h:g} h.\n",
          f"Benchmark itself: {bench_h * 60:.1f} min ({bench_h * a.price:,.0f} {a.currency}).\n",
          "## Measured units (seconds, mean over workers)\n", U.to_markdown(index=False), "",
          "## Model size and memory\n", extra.to_markdown(index=False), "",
          "## Forecast: both runs (SPS and Kalman), 5 seeds, 3 placements\n", F.to_markdown(index=False), "",
          "low = fastest worker and fewer effective epochs; high = slowest worker and 15 epochs; "
          "wall_h = makespan on all slots; billed_h = wall_h + setup.\n"]
    for h in a.hiddens:
        md += [f"## Minutes per seed and section (loaded, hidden={h})\n",
               pd.DataFrame(sec_rows[h]).to_markdown(index=False), ""]
    md += ["The workload table (WORKLOAD in tools/bench_runtime.py) counts training runs, GPU passes and "
           "CPU post-processing per section from the notebook configuration; edit it if the notebook changes."]
    open(os.path.join(a.out, "bench_runtime.md"), "w").write("\n".join(md))
    F.to_csv(os.path.join(a.out, "bench_runtime_forecast.csv"), index=False)
    U.to_csv(os.path.join(a.out, "bench_runtime_units.csv"), index=False)
    json.dump(dict(single=single, loaded=loaded, raw=raw, forecast=rows, slots=slots, threads=threads,
                   gpus=n_gpu, bench_hours=bench_h), open(os.path.join(a.out, "bench_runtime.json"), "w"), indent=1)
    print(F.to_string(index=False))
    print(f"\nreport: {os.path.join(a.out, 'bench_runtime.md')}")


if __name__ == "__main__":
    main()
