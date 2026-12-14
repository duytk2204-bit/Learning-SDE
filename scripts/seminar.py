"""Experiment registry and deduplication for the final SDE benchmark."""
import json
import _bootstrap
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
