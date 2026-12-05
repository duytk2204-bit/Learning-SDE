"""Seminar experiments (missing data, imputation, noise, degree / segments, counterexamples).

    python scripts/seminar.py train clean imputation6 dose rate ... [--workers 3] [--seeds 0 1 2] [--models sig_rnn ...]
    python scripts/seminar.py analytic baselines properties olr_floor truncation counterexample interpolation
    python scripts/seminar.py summarize                     # tables of every training experiment
    python scripts/seminar.py count clean imputation9       # number of pending trainings
    python scripts/seminar.py pilot [--workers 3]           # timing of one training per model kind
    python scripts/seminar.py import-grid results/sde_grid/sde_grid.json   # reuse the T = 10 grid
    python scripts/seminar.py archive / restore <zip>       # move finished runs between machines
    python scripts/seminar.py collect                       # light result files -> results/seminar

Training experiments: ``clean``, ``imputation6``, ``imputation9``, ``dose``, ``rate``,
``mechanism``, ``grid``, ``steps``, ``denoise`` (see ``logsig_rnn/seminar/experiments_train.py``).
Every finished seed is stored at once under ``outputs/seminar/runs``; rerunning a command
only trains what is missing.  ``train`` first restores the archives ``outputs/seminar/inbox_*.zip``
(made with ``archive`` on another machine), so two machines can share one set of experiments.
"""
import argparse
import glob
import json
import os

# one BLAS thread per process unless told otherwise: the training workers run in parallel, and with
# the default thread count OpenBLAS is up to 1000x slower on small matrices on some hybrid CPUs
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import shutil
import sys
import time
import zipfile

import _bootstrap  # noqa: F401

import torch

from logsig_rnn.seminar import experiments_analytic as ea
from logsig_rnn.seminar import experiments_ext as ext
from logsig_rnn.seminar import experiments_general as eg
from logsig_rnn.seminar import experiments_horizon as eh
from logsig_rnn.seminar import experiments_train as et
from logsig_rnn.seminar.runner import ROOT, pending_seeds, run_jobs, seeds_of

ALL_JOBS = {**et.JOBS, **ext.JOBS, **eh.JOBS, **eg.JOBS}


def _key(j):
    return json.dumps([j["exp"], j["variant"], j["model"], j["overrides"], j["horizon"], j["labels"]], sort_keys=True)


def _jobs(names, seeds=None, max_iters=None):
    """Jobs of several experiments; identical runs are merged (with the union of their extra test sets)."""
    jobs = {}
    for name in names:
        fn = ALL_JOBS[name]
        batch = fn() if seeds is None else (fn(seeds=seeds) if name != "grid" else fn(seeds=seeds, sig_seeds=seeds[:1]))
        for j in batch:
            key = _key(j)
            if key in jobs:
                known = {e["name"] for e in jobs[key]["extra"]}
                jobs[key]["extra"] += [e for e in j["extra"] if e["name"] not in known]
                jobs[key]["seeds"] = sorted(set(jobs[key]["seeds"]) | set(j["seeds"]))
                continue
            if max_iters is not None:
                j["train"] = {"max_iters": max_iters}
            jobs[key] = j
    return list(jobs.values())


def restore_zip(path, root):
    """Copy the run records of an archive into the store; a record that already exists is kept."""
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".json") and n.startswith("runs/") and ".." not in n]
        added = 0
        for name in names:
            target = os.path.join(root, name)
            if os.path.exists(target):
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            added += 1
    return added, len(names) - added


def restore_inbox(root):
    """Restore the archives that another machine dropped next to the store (``<root>/inbox_*.zip``).

    Lets a second machine share the work of a running chain: whatever it delivers before a
    ``train`` command starts is not trained again.  A damaged archive is skipped.
    """
    for path in sorted(glob.glob(os.path.join(root, "inbox_*.zip"))):
        try:
            added, kept = restore_zip(path, root)
        except (zipfile.BadZipFile, OSError) as err:
            print(f"inbox {os.path.basename(path)}: skipped ({err})", flush=True)
            continue
        print(f"inbox {os.path.basename(path)}: {added} run records added, {kept} already present", flush=True)


def cmd_train(args):
    restore_inbox(args.root)
    jobs = _jobs(args.experiments, args.seeds, args.max_iters)
    if args.models:
        jobs = [j for j in jobs if j["model"] in args.models]
    if args.exclude:   # runs shared with experiments that another machine has already done
        done_elsewhere = {_key(j) for j in _jobs(args.exclude)}
        jobs = [j for j in jobs if _key(j) not in done_elsewhere]
    if args.split_seeds:   # one job per seed: the seeds of a long job run in parallel processes
        jobs = [dict(j, seeds=[s]) for j in jobs for s in seeds_of(j)]
    if args.dry_run:
        n = sum(len(pending_seeds(j, args.root)) for j in jobs)
        print(f"{len(jobs)} jobs, {n} pending trainings")
        return
    result = run_jobs(jobs, workers=args.workers, root=args.root, cpu_workers=args.cpu_workers)
    print(f"done: {result['jobs']} jobs, {result['trainings']} trainings in {result['elapsed_s'] / 60:.1f} min, "
          f"{len(result['failures'])} failures")
    if result["failures"]:
        raise SystemExit(1)


def cmd_count(args):
    for name in args.experiments:
        jobs = _jobs([name], args.seeds)
        print(f"{name}: {len(jobs)} jobs, {sum(len(pending_seeds(j, args.root)) for j in jobs)} pending trainings")


def cmd_analytic(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(args.root, "analytic")
    for name in args.names:
        start = time.perf_counter()
        kwargs = {}
        if name == "olr_floor" and args.quick:
            kwargs = {"n_datasets": 4, "fine_grid": False}
        if name == "truncation" and args.quick:
            kwargs = {"max_depth": 6}
        if name == "bayes" and args.quick:
            kwargs = {"n_outer": 40, "n_inner": 8}
        ea.ANALYTIC[name](out_dir, device, **kwargs)
        print(f"analytic {name}: done in {time.perf_counter() - start:.0f}s", flush=True)


def cmd_summarize(args):
    result = et.write_summaries(args.root)
    extension = ext.write_ext_summary(args.root)
    eh.write_followup_summary(args.root)
    eg.write_general_summary(args.root)
    if extension:
        print(f"extension summaries: {', '.join(sorted(extension))}")
    clean = result["main"]["clean"]
    for m, c in clean.items():
        if c.get("n"):
            print(f"  clean {m}: {c['mean']:.2f} +- {c['std']:.2f} (n={c['n']}, {c['steps_mean']:.0f} steps)")
    print(f"summaries written to {os.path.join(args.root, 'summary')}")


def cmd_pilot(args):
    """One seed of each model kind (in a separate store), to measure the time per training here."""
    from logsig_rnn.seminar.variants import CLEAN

    root = args.root.rstrip("/\\") + "_pilot"
    jobs = [et.job("pilot", dict(CLEAN), m, [0]) for m in ("rnn0", "lstm0", "sig_olr", "sig_rnn", "logsig_rnn")]
    jobs += [et.job("pilot", dict(CLEAN), m, [0], overrides={"steps": 1000}) for m in ("rnn0", "lstm0")]
    jobs += [et.job("pilot", et.missing_variant("mcar", 0.20, True, "spline"), "logsig_rnn", [0])]
    jobs += [et.job("pilot", et.grid_variant(10.0), "logsig_rnn", [0], 10.0, {"depth": 4, "n_segments": 4})]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    print(f"machine: {os.cpu_count()} CPU cores, GPU {gpu}, torch {torch.__version__}")
    result = run_jobs(jobs, workers=args.workers, root=root)
    print(f"pilot: {result['trainings']} trainings, wall time {result['elapsed_s']:.0f}s with {args.workers} worker(s)")
    from logsig_rnn.seminar.runner import load_runs
    for r in load_runs("pilot", root):
        print(f"  {r['variant']:22s} {r['model_key']:22s} steps {r['steps']:6d}  train {r['train_time_s']:7.1f}s  "
              f"features {r['feature_time_s']:5.1f}s  test MSE {r['test_mse'] * 1e6:9.2f}e-6")


def cmd_import_grid(args):
    """Store the T = 10 Logsig-RNN grid of the reproduction (seed 0) as seminar run records."""
    with open(args.file, encoding="utf-8") as handle:
        grid = json.load(handle)
    var = et.grid_variant(10.0)
    count = 0
    for cell in grid["cells"]:
        job = et.job("grid", var, "logsig_rnn", [0], 10.0, {"depth": cell["depth"], "n_segments": cell["n_segments"]})
        from logsig_rnn.seminar.runner import model_key, run_dir
        folder = run_dir(job, args.root)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "seed0.json")
        if os.path.exists(path):
            continue
        record = dict(cell, exp="grid", variant=var["name"], model="logsig_rnn", model_key=model_key(job), seed=0,
                      horizon=10.0, labels="strat", extra={}, info={}, imported_from=args.file,
                      spec={"kind": "logsig", "depth": cell["depth"], "n_segments": cell["n_segments"], "rnn_type": "lstm", "hidden": 64})
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle)
        count += 1
    print(f"imported {count} grid cells from {args.file}")


def cmd_archive(args):
    src = os.path.join(args.root, "runs")
    with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder, _, files in os.walk(src):
            for name in files:
                if name.endswith(".json"):
                    full = os.path.join(folder, name)
                    zf.write(full, os.path.relpath(full, args.root))
    print(f"archived runs to {args.zip}")


def cmd_restore(args):
    added, kept = restore_zip(args.zip, args.root)
    print(f"restored {added} run records ({kept} already present)")


def cmd_collect(args):
    os.makedirs(args.to, exist_ok=True)
    copied = 0
    for sub in ("summary", "analytic"):
        folder = os.path.join(args.root, sub)
        if not os.path.isdir(folder):
            continue
        os.makedirs(os.path.join(args.to, sub), exist_ok=True)
        for name in os.listdir(folder):
            if name.endswith((".json", ".md", ".txt")):
                shutil.copy2(os.path.join(folder, name), os.path.join(args.to, sub, name))
                copied += 1
    print(f"{copied} files copied to {args.to}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=ROOT)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("experiments", nargs="+", choices=sorted(ALL_JOBS))
    p.add_argument("--workers", type=int, default=1, help="processes on the default device (GPU if any)")
    p.add_argument("--cpu-workers", type=int, default=0, help="extra processes training on the CPU")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None, choices=et.FIVE,
                   help="only these models (e.g. the signature models on a machine without GPU)")
    p.add_argument("--exclude", nargs="+", default=None, choices=sorted(ALL_JOBS),
                   help="leave out the runs that also belong to these experiments")
    p.add_argument("--split-seeds", action="store_true",
                   help="schedule every seed as its own job (spreads the seeds of a slow configuration over the workers)")
    p.add_argument("--max-iters", type=int, default=None, help="cap the training steps (smoke tests only)")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("count")
    p.add_argument("experiments", nargs="+", choices=sorted(ALL_JOBS))
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.set_defaults(func=cmd_count)
    p = sub.add_parser("analytic")
    p.add_argument("names", nargs="+", choices=sorted(ea.ANALYTIC))
    p.add_argument("--quick", action="store_true", help="small sizes (smoke tests only)")
    p.set_defaults(func=cmd_analytic)
    sub.add_parser("summarize").set_defaults(func=cmd_summarize)
    p = sub.add_parser("pilot")
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(func=cmd_pilot)
    p = sub.add_parser("import-grid")
    p.add_argument("file")
    p.set_defaults(func=cmd_import_grid)
    p = sub.add_parser("archive")
    p.add_argument("zip")
    p.set_defaults(func=cmd_archive)
    p = sub.add_parser("restore")
    p.add_argument("zip")
    p.set_defaults(func=cmd_restore)
    p = sub.add_parser("collect")
    p.add_argument("--to", default=os.path.join("results", "seminar"))
    p.set_defaults(func=cmd_collect)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
