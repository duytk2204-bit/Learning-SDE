"""Download finished seminar run records from a busy Colab runtime, one file at a time.

`colab download` works while the kernel runs the chain, so the records of the finished
experiments can be brought back before the chain ends (the final pull replaces them).

usage: python fetch_runs.py <session> <local store root> <experiment> [<experiment> ...]
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = r"D:\Study material\SDEs\Logsiq-RNN"
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "colab"))

from launch import cli_env, find_cli  # noqa: E402
from logsig_rnn.seminar import experiments_train as et  # noqa: E402
from logsig_rnn.seminar.runner import model_key, seeds_of  # noqa: E402

REMOTE = "/content/Logsiq-RNN/outputs/seminar"


def wanted(names):
    files = set()
    for name in names:
        for j in et.JOBS[name]():
            rel = "/".join(["runs", j["exp"], j["variant"]["name"], model_key(j)])
            for s in seeds_of(j):
                files.add(f"{rel}/seed{s}.json")
    return sorted(files)


def fetch(session, local_root, rel, env, cli):
    target = os.path.join(local_root, *rel.split("/"))
    if os.path.exists(target):
        return "have"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    proc = subprocess.run([cli, "download", "-s", session, f"{REMOTE}/{rel}", target], env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return "got" if proc.returncode == 0 and os.path.exists(target) else "missing"


def main():
    session, local_root, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    files = wanted(names)
    env, cli = cli_env(), find_cli()
    print(f"{len(files)} run records wanted", flush=True)
    counts = {"have": 0, "got": 0, "missing": 0}
    with ThreadPoolExecutor(max_workers=1) as pool:   # parallel CLI calls block each other
        for i, status in enumerate(pool.map(lambda rel: fetch(session, local_root, rel, env, cli), files), 1):
            counts[status] += 1
            if i % 100 == 0:
                print(f"  {i}/{len(files)}: {counts}", flush=True)
    print("done:", counts, flush=True)


if __name__ == "__main__":
    main()
