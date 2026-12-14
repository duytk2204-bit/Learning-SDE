"""Cached, resumable execution of training jobs, optionally on several worker processes.

A job trains one model on one data variant for several seeds::

    {"exp": "imputation", "horizon": 1.0, "labels": "strat",
     "variant": {...},                 # see variants.py
     "model": "lstm0", "overrides": {"steps": 50},
     "seeds": [0, 1, 2, 3, 4],
     "extra": [{...}, ...]}            # test-only variants evaluated with the trained model

Each seed is stored in ``<root>/runs/<exp>/<variant name>/<model key>/seed<k>.json`` as soon
as it is done; a job whose files exist is skipped, so an interrupted run resumes where it
stopped.  Several workers share one GPU (the networks are small); every worker loads the
data from the small ``.npz`` cache of ``data.main_dataset``.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional

import multiprocessing as mp
import numpy as np
import torch

from .data import GridData, main_dataset
from .models import fit_evaluate, is_deterministic, model_inputs, model_spec
from .variants import build, description

ROOT = os.path.join("outputs", "seminar")


def model_key(job: Dict[str, Any]) -> str:
    over = job.get("overrides") or {}
    if not over:
        return job["model"]
    return job["model"] + "_" + "_".join(f"{k}{v}" for k, v in sorted(over.items()))


def run_dir(job: Dict[str, Any], root: str = ROOT) -> str:
    return os.path.join(root, "runs", job["exp"], job["variant"]["name"], model_key(job))


def seeds_of(job: Dict[str, Any]) -> List[int]:
    spec = model_spec(job["model"], **(job.get("overrides") or {}))
    return [0] if is_deterministic(spec) else list(job["seeds"])


def pending_seeds(job: Dict[str, Any], root: str = ROOT) -> List[int]:
    folder = run_dir(job, root)
    return [s for s in seeds_of(job) if not os.path.exists(os.path.join(folder, f"seed{s}.json"))]


@lru_cache(maxsize=4)
def _data(horizon: float, data_dir: str) -> GridData:
    return main_dataset(horizon=horizon, cache_dir=data_dir)


def _ext_dir(data_dir: str) -> str:
    return os.path.join(os.path.dirname(os.path.normpath(data_dir)) or ".", "seminar_ext")


def _dataset(job: Dict[str, Any], data_dir: str) -> GridData:
    """``D_main`` (or its ``T = 10`` version), or the data set of another equation (extension)."""
    if job.get("equation"):
        from .equations import ext_dataset
        return ext_dataset(job["equation"], cache_dir=_ext_dir(data_dir))
    return _data(float(job.get("horizon", 1.0)), data_dir)


def execute(job: Dict[str, Any], root: str = ROOT, data_dir: str = os.path.join("data", "seminar"),
            device: Optional[torch.device] = None, log: Optional[Callable[..., None]] = None) -> List[Dict[str, Any]]:
    """Run the pending seeds of a job; returns the stored records."""
    todo = pending_seeds(job, root)
    if not todo:
        return []
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = _dataset(job, data_dir)
    labels = job.get("labels", "strat")
    y = torch.as_tensor(data.y[labels], dtype=torch.float64)
    spec = model_spec(job["model"], **(job.get("overrides") or {}))
    start = time.perf_counter()
    t_hat, w_hat, info = build(data, job["variant"])
    x = model_inputs(spec, t_hat, w_hat, device)
    extra = {}
    for ev in job.get("extra") or []:
        te, we, _ = build(data, ev)
        xe = model_inputs(spec, te, we, device)
        extra[ev["name"]] = (xe[data.n_train:], y[data.n_train:])
    feature_time = time.perf_counter() - start
    folder = run_dir(job, root)
    os.makedirs(folder, exist_ok=True)
    records = []
    for seed in todo:
        result = fit_evaluate(spec, x, y, data.n_train, seed, device, extra, job.get("train"))
        result.update({
            "exp": job["exp"], "variant": job["variant"]["name"], "variant_desc": description(job["variant"]),
            "model": job["model"], "model_key": model_key(job), "spec": spec, "seed": seed,
            "horizon": data.horizon, "labels": labels, "feature_time_s": feature_time, "info": info,
            "input_shape": list(x.shape),
        })
        tmp = os.path.join(folder, f"seed{seed}.json.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(result, handle)
        os.replace(tmp, os.path.join(folder, f"seed{seed}.json"))
        records.append(result)
        if log is not None:
            log(f"{job['exp']}/{job['variant']['name']}/{model_key(job)} seed {seed}: test MSE "
                f"{result['test_mse'] * 1e6:.2f}e-6 ({result['steps']} steps, {result['train_time_s']:.1f}s)")
    return records


def _worker_init(threads: int) -> None:
    torch.set_num_threads(threads)


def _worker(job: Dict[str, Any], root: str, data_dir: str, device_name: Optional[str] = None) -> Dict[str, Any]:
    try:
        device = torch.device(device_name) if device_name else None
        records = execute(job, root, data_dir, device)
        return {"ok": True, "job": job, "n": len(records), "device": device_name or "auto",
                "summary": [(r["seed"], r["test_mse"], r["steps"], r["train_time_s"]) for r in records]}
    except Exception:   # report and let the other jobs go on
        return {"ok": False, "job": job, "error": traceback.format_exc()}


def estimated_cost(job: Dict[str, Any], device: str = "cuda") -> float:
    """Rough training time in seconds (T4 timings of the pilot), used for scheduling.

    On the GPU the time per step hardly depends on the sequence length up to a few hundred
    steps (kernel launches dominate); on one CPU core it grows with the length.
    """
    spec = model_spec(job["model"], **(job.get("overrides") or {}))
    n = len(pending_seeds(job)) or len(seeds_of(job))
    long_horizon = float(job.get("horizon", 1.0)) > 1
    if spec["kind"] == "sig_olr":
        return 1.0
    if spec["kind"] == "raw":
        per = 45.0 + 0.027 * spec["steps"]
        return n * (per if device == "cuda" else per * (2.0 + spec["steps"] / 60.0))
    per = 60.0 if long_horizon else 10.0
    per *= 1.0 + spec.get("n_segments", 4) / 64.0
    return n * (per if device == "cuda" else per * 1.3)


def schedule(pending: List[Dict[str, Any]], gpu_workers: int, cpu_workers: int) -> Dict[str, List[Dict[str, Any]]]:
    """Greedy assignment (longest job first, to the machine that finishes it earliest)."""
    machines = [("cuda", 0.0) for _ in range(gpu_workers)] + [("cpu", 0.0) for _ in range(cpu_workers)]
    plan: Dict[str, List[Dict[str, Any]]] = {"cuda": [], "cpu": []}
    for job in sorted(pending, key=lambda j: estimated_cost(j, "cuda"), reverse=True):
        best = min(range(len(machines)), key=lambda i: machines[i][1] + estimated_cost(job, machines[i][0]))
        dev, load = machines[best]
        machines[best] = (dev, load + estimated_cost(job, dev))
        plan[dev].append(job)
    return plan


def run_jobs(jobs: List[Dict[str, Any]], workers: int = 1, root: str = ROOT,
             data_dir: str = os.path.join("data", "seminar"), log: Callable[..., None] = print,
             cpu_workers: int = 0) -> Dict[str, Any]:
    """Run all pending jobs; returns counts and the list of failures.

    ``workers`` processes use the default device (the GPU if there is one); ``cpu_workers``
    extra processes train on the CPU.  Several processes on one GPU do not run their kernels
    concurrently, so with small networks a CPU worker next to one GPU worker is what adds
    throughput.
    """
    pending = [j for j in jobs if pending_seeds(j, root)]
    for horizon in sorted({float(j.get("horizon", 1.0)) for j in pending if not j.get("equation")}):
        main_dataset(horizon=horizon, cache_dir=data_dir)       # build the cache before the workers start
    for eq in sorted({j["equation"] for j in pending if j.get("equation")}):
        from .equations import ext_dataset
        ext_dataset(eq, cache_dir=_ext_dir(data_dir))
    n_seeds = sum(len(pending_seeds(j, root)) for j in pending)
    has_gpu = torch.cuda.is_available()
    if not has_gpu:
        workers, cpu_workers = workers + cpu_workers, 0
    log(f"{len(pending)} jobs pending ({n_seeds} trainings) of {len(jobs)}; {workers} worker(s) on "
        f"{'the GPU' if has_gpu else 'the CPU'}, {cpu_workers} extra worker(s) on the CPU")
    failures = []
    start = time.perf_counter()
    done = 0
    if workers <= 1 and cpu_workers == 0:
        for job in sorted(pending, key=estimated_cost, reverse=True):
            out = _worker(job, root, data_dir)
            done += 1
            _report(out, done, len(pending), start, log, failures)
    elif cpu_workers == 0:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init, initargs=(1,)) as pool:
            futures = [pool.submit(_worker, job, root, data_dir) for job in sorted(pending, key=estimated_cost, reverse=True)]
            for fut in as_completed(futures):
                done += 1
                _report(fut.result(), done, len(pending), start, log, failures)
    else:
        # two shared queues: raw-stream networks prefer the GPU, the rest prefers the CPU; an idle
        # worker takes from the other queue (the GPU the most expensive job, the CPU the cheapest)
        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        raw = [j for j in pending if model_spec(j["model"], **(j.get("overrides") or {}))["kind"] == "raw"]
        other = [j for j in pending if j not in raw]
        queue_gpu = manager.list(sorted(raw, key=estimated_cost, reverse=True))
        queue_cpu = manager.list(sorted(other, key=estimated_cost, reverse=True))
        lock, results = manager.Lock(), manager.Queue()
        procs = [ctx.Process(target=_dynamic_worker, args=(queue_gpu, queue_cpu, lock, results, root, data_dir, None, "gpu"))
                 for _ in range(workers)]
        procs += [ctx.Process(target=_dynamic_worker, args=(queue_gpu, queue_cpu, lock, results, root, data_dir, "cpu", "cpu"))
                  for _ in range(cpu_workers)]
        for p in procs:
            p.start()
        finished = 0
        while finished < len(procs):
            out = results.get()
            if out is None:
                finished += 1
                continue
            done += 1
            _report(out, done, len(pending), start, log, failures)
        for p in procs:
            p.join()
        manager.shutdown()
    return {"jobs": len(pending), "trainings": n_seeds, "failures": failures,
            "elapsed_s": time.perf_counter() - start}


def _dynamic_worker(queue_gpu, queue_cpu, lock, results, root, data_dir, device_name, prefer) -> None:
    torch.set_num_threads(1)
    while True:
        with lock:
            job = None
            if prefer == "gpu":
                if len(queue_gpu):
                    job = queue_gpu.pop(0)
                elif len(queue_cpu):
                    job = queue_cpu.pop(0)
            else:
                if len(queue_cpu):
                    job = queue_cpu.pop(0)
                else:   # steal the cheapest raw-stream job, but only short sequences (slow on a CPU core)
                    for i in range(len(queue_gpu) - 1, -1, -1):
                        if model_spec(queue_gpu[i]["model"], **(queue_gpu[i].get("overrides") or {}))["steps"] <= 100:
                            job = queue_gpu.pop(i)
                            break
        if job is None:
            break
        results.put(_worker(job, root, data_dir, device_name))
    results.put(None)


def _report(out, done, total, start, log, failures) -> None:
    job = out["job"]
    tag = f"{job['exp']}/{job['variant']['name']}/{model_key(job)}"
    if out["ok"]:
        parts = ", ".join(f"s{s}:{m * 1e6:.2f}({st},{t:.0f}s)" for s, m, st, t in out["summary"])
        log(f"[{done}/{total}, {time.perf_counter() - start:.0f}s, {out.get('device', '')}] {tag}: {parts}")
    else:
        failures.append(out)
        log(f"[{done}/{total}] FAILED {tag}\n{out['error']}")


def load_runs(exp: str, root: str = ROOT) -> List[Dict[str, Any]]:
    """Every stored seed record of an experiment."""
    base = os.path.join(root, "runs", exp)
    records = []
    if not os.path.isdir(base):
        return records
    for variant_name in sorted(os.listdir(base)):
        for mkey in sorted(os.listdir(os.path.join(base, variant_name))):
            folder = os.path.join(base, variant_name, mkey)
            for file in sorted(os.listdir(folder)):
                if file.endswith(".json"):
                    with open(os.path.join(folder, file), encoding="utf-8") as handle:
                        records.append(json.load(handle))
    return records


def index_runs(records: List[Dict[str, Any]]) -> Dict[tuple, Dict[int, Dict[str, Any]]]:
    """``{(variant, model_key): {seed: record}}``."""
    out: Dict[tuple, Dict[int, Dict[str, Any]]] = {}
    for r in records:
        out.setdefault((r["variant"], r["model_key"]), {})[r["seed"]] = r
    return out


def mse_array(index, variant: str, mkey: str, field: str = "test_mse", extra: Optional[str] = None) -> np.ndarray:
    runs = index.get((variant, mkey), {})
    if extra is None:
        return np.array([runs[s][field] for s in sorted(runs)])
    return np.array([runs[s]["extra"][extra] for s in sorted(runs)])
