"""Orchestrator of the server run: GPU jobs and split notebooks as a dependency graph (DAG).

    python server/pv_server_run.py --root runs/h64 --gpus 4 --procs-per-gpu 4          # full run
    python server/pv_server_run.py --root runs/h64 --dry-run                           # plan and estimate
    python server/pv_server_run.py --root runs/h64 --status                            # progress

* Every task runs in its own process on one GPU slot (CUDA_VISIBLE_DEVICES = slot GPU).
* Ready tasks are started in the order of the longest remaining path (critical path first).
* A finished task writes <root>/_done/<task>.ok; a restart skips finished tasks (resume after an
  interruption or a failure).  A failed task writes <root>/_failed/<task>.err and its dependants are
  not started; the other branches continue.
* Logs: <root>/logs/<task>.log; executed notebooks: <root>/executed/; durations: <root>/server_report.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import pv_server as pvs  # noqa: E402

NB_DIR = os.path.join(HERE, "notebooks")
ESTIMATORS = ("sps", "kalman")

# expected minutes on one RTX 3090 shared by 4 processes (hidden = 64, 15 epochs, stride 1); only used
# for the priorities and the --dry-run estimate
COST = dict(nb00=20, train=19, train_fmm=12, train_sf=19, eval_s10=25, warm=6, warm_modal=8, eval_s25=6,
            nb01=60, nb02=20, nb03=25, nb04=20, nb05=20, nb06=30, nb07=30, nb08=30, nb09=25, nb10=30, nb11=45,
            nb12=5, nb13=15, nb14=3)


@dataclass
class Task:
    name: str
    kind: str                       # "job" | "nb"
    target: str                     # job name or notebook file
    kw: dict = field(default_factory=dict)
    deps: List[str] = field(default_factory=list)
    cost: float = 10.0
    threads: int = 2
    env: Dict[str, str] = field(default_factory=dict)


def build_dag(seeds, placements, estimators=ESTIMATORS) -> Dict[str, Task]:
    T: Dict[str, Task] = {}

    def add(t: Task):
        assert t.name not in T, t.name
        T[t.name] = t
        return t.name

    def job(name, job_, deps, cost, **kw):
        return add(Task(name, "job", job_, kw, list(deps), cost))

    def nb(name, deps, cost, threads=4, est=None):
        f = f"{name}.ipynb"
        return add(Task(name, "nb", f, {}, list(deps), cost, threads, {"PV_ESTIMATOR": est} if est else {}))

    prep = nb("00_prep", [], COST["nb00"])
    # ---- training (90 models for 5 seeds); every job depends only on the prepared data
    t5 = {(v, s): job(f"train_s5_{v}_{s}", "train_s5", [prep], COST["train"], variant=v, seed=s)
          for v in ("multiview", "baseline") for s in seeds}
    tf = {(v, s): job(f"train_fcm_{v}_{s}", "train_fcm", [prep], COST["train"], var=v, seed=s)
          for v in pvs.FCM_TRAINED for s in seeds}
    tm = {(v, s): job(f"train_mm_{v}_{s}", "train_mm", [prep], COST["train"], var=v, seed=s)
          for v in pvs.MM_VARIANTS for s in seeds}
    tfm = {s: job(f"train_fmm_{s}", "train_fmm", [prep], COST["train_fmm"], seed=s) for s in seeds}
    tma = {s: job(f"train_masked_{s}", "train_masked", [prep], COST["train"], seed=s) for s in seeds}
    tsf = {(k, s): job(f"train_sf_{k}_{s}", "train_sf", [prep], COST["train_sf"], kind=k, seed=s)
           for k in pvs.SF_KINDS for s in seeds}
    ta = {(k, s): job(f"train_abl_{k}_{s}", "train_abl", [prep], COST["train"], key=k, seed=s)
          for k in pvs.ABL_VARIANTS if k != "A" for s in seeds}
    mv = [t5[("multiview", s)] for s in seeds]
    # ---- partial evaluations and cache warm-up (forward passes)
    e10 = [job(f"eval_s10_p{ps}", "eval_s10", mv, COST["eval_s10"], ps=ps) for ps in placements]
    w11 = [job(f"warm_s11_{s}", "warm_s11", [t5[("multiview", s)]], COST["warm"], seed=s) for s in seeds]
    w13 = [job(f"warm_s13_{v}_{s}", "warm_s13", [tf[(v, s)]], COST["warm"], var=v, seed=s)
           for v in pvs.FCM_TRAINED for s in seeds]
    w14 = [job(f"warm_s14_{s}", "warm_s14", [t5[("multiview", s)]], COST["warm"], seed=s) for s in seeds]
    w15, w16 = [], []
    for s in seeds:
        w15.append(job(f"warm_s15_base_{s}", "warm_modal", [t5[("multiview", s)]], COST["warm_modal"],
                       section=15, kind="base", seed=s))
        w16.append(job(f"warm_s16_base_{s}", "warm_modal", [t5[("multiview", s)]], COST["warm_modal"],
                       section=16, kind="base", seed=s))
        for v in pvs.MM_VARIANTS:
            w15.append(job(f"warm_s15_{v}_{s}", "warm_modal", [tm[(v, s)]], COST["warm_modal"],
                           section=15, kind=v, seed=s))
        w16.append(job(f"warm_s16_mm_graph_{s}", "warm_modal", [tm[("mm_graph", s)]], COST["warm_modal"],
                       section=16, kind="mm_graph", seed=s))
        w16.append(job(f"warm_s16_mm_fact_{s}", "warm_modal", [tfm[s]], COST["warm_modal"],
                       section=16, kind="mm_fact", seed=s))
    e25 = [job(f"eval_s25_{k}_{s}", "eval_s25", [t5[("multiview", s)] if k == "A" else ta[(k, s)]], COST["eval_s25"],
               key=k, seed=s) for k in pvs.ABL_VARIANTS for s in seeds]
    # ---- notebooks (shared: estimator-independent sections; est: sections 0-9, 19 and 24 tables)
    n02 = nb("02_semisynth", e10 + w11, COST["nb02"])
    n03 = nb("03_fixes", [n02], COST["nb03"])
    n04 = nb("04_fcm", [n03] + w13, COST["nb04"])
    n05 = nb("05_value", [n03] + w14, COST["nb05"])
    n06 = nb("06_modal", mv + list(tm.values()) + w15, COST["nb06"])
    n07 = nb("07_fmm", mv + [tm[("mm_graph", s)] for s in seeds] + list(tfm.values()) + w16, COST["nb07"])
    n08 = nb("08_config", mv, COST["nb08"])
    n09 = nb("09_rul_semisynth", mv, COST["nb09"])
    n10 = nb("10_absorption", [n03] + list(tma.values()), COST["nb10"])
    n11 = nb("11_eta_sf_core", [n02, n09] + list(tsf.values()), COST["nb11"])
    n12 = nb("12_ablation", e25, COST["nb12"])
    nb("13_summary", [n02, n03, n04, n05, n06, n07, n08, n09, n10, n11, n12], COST["nb13"])
    for est in estimators:
        n01 = nb(f"01_main_{est}", [prep], COST["nb01"], est=est)     # waits for section-5 training inside
        nb(f"14_final_{est}", [n01, n11], COST["nb14"], est=est)
    for t in T.values():
        miss = [d for d in t.deps if d not in T]
        assert not miss, (t.name, miss)
    return T


def upward_rank(T: Dict[str, Task]) -> Dict[str, float]:
    kids: Dict[str, List[str]] = {k: [] for k in T}
    for t in T.values():
        for d in t.deps:
            kids[d].append(t.name)
    memo: Dict[str, float] = {}

    def r(n):
        if n not in memo:
            memo[n] = T[n].cost + max((r(c) for c in kids[n]), default=0.0)
        return memo[n]
    for n in T:
        r(n)
    return memo


def simulate(T: Dict[str, Task], slots: int, done=()) -> float:
    """List-scheduling estimate of the wall time (minutes) with the same priorities as the real run."""
    rank = upward_rank(T)
    fin = {n: 0.0 for n in done}
    running: List[tuple] = []
    free = slots
    now = 0.0
    todo = {n for n in T if n not in fin}
    while todo or running:
        ready = sorted([n for n in todo if all(d in fin for d in T[n].deps)], key=lambda n: -rank[n])
        while free and ready:
            n = ready.pop(0); todo.discard(n)
            running.append((now + T[n].cost, n)); free -= 1
        if not running:
            raise RuntimeError("dependency cycle")
        running.sort()
        t_end, n = running.pop(0)
        now = t_end; fin[n] = now; free += 1
    return now


# ============================================================================ run
class Runner:
    def __init__(self, a):
        self.a = a
        self.root = os.path.abspath(a.root)
        for d in ("_done", "_failed", "logs", "executed", "shared"):
            os.makedirs(os.path.join(self.root, d), exist_ok=True)
        for est in a.estimators:
            os.makedirs(os.path.join(self.root, f"est_{est}"), exist_ok=True)
        self.T = build_dag(a.seeds, a.placements, a.estimators)
        if a.only:
            keep = set()
            for pat in a.only:
                keep |= {n for n in self.T if n.startswith(pat)}
            self.T = {n: t for n, t in self.T.items() if n in keep}
            for t in self.T.values():
                t.deps = [d for d in t.deps if d in self.T]
        self.rank = upward_rank(self.T)
        self.gpus = self._gpus()
        self.nslots = max(1, (len(self.gpus) * a.procs_per_gpu) if self.gpus else a.slots)

    def _gpus(self) -> List[str]:
        if self.a.gpus == 0:
            return []
        if self.a.gpu_ids:
            return self.a.gpu_ids.split(",")
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True,
                                 text=True, timeout=30).stdout.split()
        except (OSError, subprocess.SubprocessError):
            out = []
        n = self.a.gpus if self.a.gpus > 0 else len(out)
        return [str(i) for i in (out[:n] if out else range(n))]

    def done(self, n):
        return os.path.exists(os.path.join(self.root, "_done", f"{n}.ok"))

    def failed(self, n):
        return os.path.exists(os.path.join(self.root, "_failed", f"{n}.err"))

    def env(self, t: Task, slot: int) -> dict:
        e = dict(os.environ)
        e.update(PV_SERVER_ROOT=self.root, PV_HIDDEN=str(self.a.hidden), PV_EPOCHS=str(self.a.epochs),
                 PV_TRAIN_STRIDE=str(self.a.train_stride), PV_TRAIN_SEEDS=",".join(map(str, self.a.seeds)),
                 PV_PLACEMENTS=",".join(map(str, self.a.placements)), PV_CODE_ROOT=CODE,
                 PYTHONUNBUFFERED="1", PV_SERVER_JOBS="1")
        if t.kind == "job":
            e["MPLBACKEND"] = "Agg"
        if self.a.data_root:
            e["PV_DATA_ROOT"] = os.path.abspath(self.a.data_root)
        th = str(t.threads if t.kind == "nb" else self.a.threads)
        e.update(OMP_NUM_THREADS=th, MKL_NUM_THREADS=th, OPENBLAS_NUM_THREADS=th)
        if self.gpus:
            e["CUDA_VISIBLE_DEVICES"] = self.gpus[slot % len(self.gpus)]
            e.setdefault("PV_DEVICE", "cuda")
        else:
            e["CUDA_VISIBLE_DEVICES"] = ""
            e["PV_DEVICE"] = "cpu"
        e.update(t.env)
        return e

    def cmd(self, t: Task) -> List[str]:
        if t.kind == "job":
            return [sys.executable, os.path.join(HERE, "pv_server.py"), "job", "--name", t.target, "--kw",
                    json.dumps(t.kw)]
        return [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                "--ExecutePreprocessor.timeout=-1", f"--ExecutePreprocessor.kernel_name={self.a.kernel}",
                "--output-dir", os.path.join(self.root, "executed"), "--output", t.target,
                os.path.join(self.a.nb_dir, t.target)]

    def status(self):
        rows = []
        for n in sorted(self.T, key=lambda n: -self.rank[n]):
            st = "done" if self.done(n) else "FAILED" if self.failed(n) else "pending"
            rows.append((st, n))
        for st in ("done", "FAILED", "pending"):
            ns = [n for s, n in rows if s == st]
            print(f"{st:8s} {len(ns):4d}" + ("" if st == "done" else ": " + ", ".join(ns[:40]) + (" ..." if len(ns) > 40 else "")))
        rest = simulate(self.T, self.nslots, done=[n for s, n in rows if s == "done"])
        print(f"slots: {self.nslots}; estimated remaining wall time ~{rest / 60:.1f} h (planning costs)")

    def run(self):
        if self.a.retry_failed:
            shutil.rmtree(os.path.join(self.root, "_failed"), ignore_errors=True)
            os.makedirs(os.path.join(self.root, "_failed"))
        todo = {n for n in self.T if not self.done(n)}
        blocked = set()
        free_slots = list(range(self.nslots))
        running: Dict[str, tuple] = {}
        report = []
        t_start = time.time()
        print(f"[run] {len(self.T)} tasks, {len(todo)} to do, {self.nslots} slots on GPUs {self.gpus or 'none (CPU)'}",
              flush=True)

        def block(n):
            for m, t in self.T.items():
                if n in t.deps and m in todo and m not in blocked:
                    blocked.add(m); block(m)
        for n in list(todo):
            if self.failed(n):
                block(n)
        while True:
            ready = sorted([n for n in todo if n not in blocked and n not in running and not self.failed(n)
                            and all(self.done(d) for d in self.T[n].deps)], key=lambda n: -self.rank[n])
            while free_slots and ready:
                n = ready.pop(0); t = self.T[n]; slot = free_slots.pop(0)
                log = open(os.path.join(self.root, "logs", f"{n}.log"), "w")
                p = subprocess.Popen(self.cmd(t), env=self.env(t, slot), stdout=log, stderr=subprocess.STDOUT,
                                     cwd=self.root)
                running[n] = (p, slot, time.time(), log)
                print(f"[start] {time.strftime('%H:%M:%S')} {n} (slot {slot}, "
                      f"GPU {self.env(t, slot)['CUDA_VISIBLE_DEVICES'] or 'cpu'})", flush=True)
            if not running:
                break
            time.sleep(self.a.poll)
            for n, (p, slot, t0, log) in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                log.close(); dt = time.time() - t0
                del running[n]; free_slots.append(slot); free_slots.sort(); todo.discard(n)
                if rc == 0:
                    open(os.path.join(self.root, "_done", f"{n}.ok"), "w").write(f"{dt:.0f}\n")
                    print(f"[done]  {time.strftime('%H:%M:%S')} {n} in {dt / 60:.1f} min", flush=True)
                else:
                    open(os.path.join(self.root, "_failed", f"{n}.err"), "w").write(f"exit code {rc}\n")
                    print(f"[FAIL]  {time.strftime('%H:%M:%S')} {n} (exit {rc}), see logs/{n}.log", flush=True)
                    block(n)
                report.append(dict(task=n, kind=self.T[n].kind, minutes=round(dt / 60, 2), ok=rc == 0,
                                   planned=self.T[n].cost))
        import csv
        rp = os.path.join(self.root, "server_report.csv")
        new = not os.path.exists(rp)
        with open(rp, "a", newline="") as f:
            w = csv.DictWriter(f, ["task", "kind", "minutes", "ok", "planned"])
            if new:
                w.writeheader()
            w.writerows(report)
        bad = sorted(n for n in self.T if not self.done(n))
        print(f"[run] finished in {(time.time() - t_start) / 3600:.2f} h; not done: {len(bad)}"
              + (f" ({', '.join(bad[:20])})" if bad else ""), flush=True)
        return 0 if not bad else 1


def main(argv=None):
    p0 = pvs.params()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.environ.get("PV_SERVER_ROOT", "runs/h64"))
    ap.add_argument("--data-root", default=os.environ.get("PV_DATA_ROOT"))
    ap.add_argument("--nb-dir", default=NB_DIR)
    ap.add_argument("--gpus", type=int, default=-1, help="-1: all visible GPUs; 0: CPU only")
    ap.add_argument("--gpu-ids", default="")
    ap.add_argument("--procs-per-gpu", type=int, default=4)
    ap.add_argument("--slots", type=int, default=2, help="number of processes without GPUs")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per job (notebooks: 4)")
    ap.add_argument("--hidden", type=int, default=p0["hidden"])
    ap.add_argument("--epochs", type=int, default=p0["epochs"])
    ap.add_argument("--train-stride", type=int, default=p0["train_stride"])
    ap.add_argument("--seeds", default=",".join(map(str, p0["seeds"])))
    ap.add_argument("--placements", default=",".join(map(str, p0["placements"])))
    ap.add_argument("--estimators", default=",".join(ESTIMATORS))
    ap.add_argument("--kernel", default="python3")
    ap.add_argument("--only", nargs="*", help="task name prefixes (with their already finished dependencies)")
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    a.seeds = [int(x) for x in a.seeds.split(",") if x]
    a.placements = [int(x) for x in a.placements.split(",") if x]
    a.estimators = [x for x in a.estimators.split(",") if x]
    r = Runner(a)
    if a.status:
        r.status(); return 0
    if a.dry_run:
        n_job = sum(t.kind == "job" for t in r.T.values())
        print(f"{len(r.T)} tasks: {n_job} jobs ({sum(t.target.startswith('train') for t in r.T.values())} trainings), "
              f"{len(r.T) - n_job} notebooks; slots: {r.nslots}")
        for n in sorted(r.T, key=lambda n: -r.rank[n])[:12]:
            print(f"  priority {r.rank[n]:6.0f} min  {n}")
        print(f"estimated wall time: ~{simulate(r.T, r.nslots) / 60:.1f} h (planning costs, see COST)")
        return 0
    return r.run()


if __name__ == "__main__":
    sys.exit(main())
