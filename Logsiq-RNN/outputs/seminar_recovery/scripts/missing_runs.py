"""Which seeds of the training experiments are covered by the chain logs / downloaded records / CPU archives.

usage: python missing_runs.py <log runs json> <downloaded store> <zip> [<zip> ...]
"""
import json
import os
import sys
import zipfile

ROOT = r"D:\Study material\SDEs\Logsiq-RNN"
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
from logsig_rnn.seminar import experiments_train as et  # noqa: E402
from logsig_rnn.seminar.runner import model_key, model_spec, seeds_of  # noqa: E402

logs = json.load(open(sys.argv[1], encoding="utf-8"))
have = set()
for key, seeds in logs.items():
    exp, var, mk = key.split("|")
    for s in seeds:
        have.add((exp, var, mk, int(s)))
store = sys.argv[2]
for folder, _, files in os.walk(os.path.join(store, "runs")):
    for f in files:
        if f.startswith("seed") and f.endswith(".json"):
            parts = os.path.relpath(os.path.join(folder, f), os.path.join(store, "runs")).replace("\\", "/").split("/")
            have.add((parts[0], parts[1], parts[2], int(f[4:-5])))
for z in sys.argv[3:]:
    for n in zipfile.ZipFile(z).namelist():
        p = n.split("/")
        if len(p) == 5 and p[0] == "runs":
            have.add((p[1], p[2], p[3], int(p[4][4:-5])))

for name in ("clean", "imputation6", "dose", "rate", "mechanism", "steps", "denoise", "imputation9", "grid"):
    miss, total = [], 0
    seen = set()
    for j in et.JOBS[name]():
        mk = model_key(j)
        key = (j["exp"], j["variant"]["name"], mk)
        if key in seen:
            continue
        seen.add(key)
        for s in seeds_of(j):
            total += 1
            if (j["exp"], j["variant"]["name"], mk, s) not in have:
                miss.append((j["variant"]["name"], mk, s, model_spec(j["model"], **(j.get("overrides") or {}))))
    print(f"{name}: {total - len(miss)}/{total} seeds covered, {len(miss)} missing")
    groups = {}
    for v, mk, s, spec in miss:
        groups.setdefault((v, mk), []).append(s)
    for (v, mk), ss in sorted(groups.items()):
        print(f"   {v}/{mk}: seeds {ss}")
