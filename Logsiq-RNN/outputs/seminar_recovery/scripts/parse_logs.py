"""Collect per-seed test MSEs from the chain logs (orchestrator output and VM logs) into one JSON.

usage: python parse_logs.py out.json log1 [log2 ...]
"""
import json
import re
import sys

LINE = re.compile(r"\[\d+/\d+, \d+s, (\w+)\] (\w+)/([^/]+)/(\S+): (.*)$")
SEED = re.compile(r"s(\d+):([0-9.]+|nan|inf)\((\d+),(\d+)s\)")

runs = {}
for path in sys.argv[2:]:
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            m = LINE.search(line)
            if not m:
                continue
            device, exp, variant, mkey, rest = m.groups()
            cell = runs.setdefault(f"{exp}|{variant}|{mkey}", {})
            for s, mse, steps, t in SEED.findall(rest):
                cell[s] = {"mse": float(mse), "steps": int(steps), "time": int(t), "device": device}
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump(runs, handle, indent=0, sort_keys=True)
print(len(runs), "cells,", sum(len(v) for v in runs.values()), "seeds")
