"""Scratch store for drafting the report before the final pull (never used for the final tables).

Real run records already downloaded are copied as they are; every other finished seed is rebuilt
from the chain logs (test MSE, steps, time; train MSE unknown) with the variant info recomputed
locally.  Then the summaries are written.

usage: python draft_store.py <downloaded store> <log runs json> <draft store>
"""
import json
import math
import os
import shutil
import sys

ROOT = r"D:\Study material\SDEs\Logsiq-RNN"
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

from logsig_rnn.seminar import experiments_train as et  # noqa: E402
from logsig_rnn.seminar.data import main_dataset  # noqa: E402
from logsig_rnn.seminar.runner import model_key  # noqa: E402
from logsig_rnn.seminar.variants import build  # noqa: E402

src, log_json, dst = sys.argv[1], sys.argv[2], sys.argv[3]
shutil.rmtree(dst, ignore_errors=True)
if os.path.isdir(os.path.join(src, "runs")):
    shutil.copytree(os.path.join(src, "runs"), os.path.join(dst, "runs"))

variants, models = {}, {}
for name in ("clean", "imputation6", "dose", "rate", "mechanism", "steps", "denoise", "imputation9"):
    for j in et.JOBS[name]():
        variants[j["variant"]["name"]] = j["variant"]
        models[(j["variant"]["name"], model_key(j))] = j["model"]

data = main_dataset(horizon=1.0, cache_dir=os.path.join("data", "seminar"))
info_cache = {}
made = 0
for key, seeds in json.load(open(log_json, encoding="utf-8")).items():
    exp, var, mkey = key.split("|")
    if exp != "main" or var not in variants:
        continue
    if var not in info_cache:
        info_cache[var] = build(data, variants[var])[2]
    folder = os.path.join(dst, "runs", exp, var, mkey)
    for s, v in seeds.items():
        path = os.path.join(folder, f"seed{s}.json")
        if os.path.exists(path):
            continue
        os.makedirs(folder, exist_ok=True)
        rec = {"exp": exp, "variant": var, "model": models.get((var, mkey), mkey.split("_steps")[0]), "model_key": mkey,
               "seed": int(s), "test_mse": v["mse"] * 1e-6, "train_mse": math.nan, "steps": v["steps"],
               "train_time_s": float(v["time"]), "reached_tolerance": v["steps"] < 25000, "info": info_cache[var],
               "extra": {}, "horizon": 1.0, "labels": "strat", "from_log": True}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(rec, handle)
        made += 1
print("records rebuilt from the logs:", made)
res = et.write_summaries(dst)
print("summary written:", os.path.join(dst, "summary"))
