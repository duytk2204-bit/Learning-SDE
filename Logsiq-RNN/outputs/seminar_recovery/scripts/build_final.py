"""Assemble the final seminar store after the loss of the T4 runtime (one-off, provenance of the report).

Order of precedence for a seed: (1) a real run record downloaded from the T4 before it was lost;
(2) the record rebuilt from the job logs of the T4 (test MSE, steps, time; flagged ``from_log``);
(3) the run records of the CPU runtimes (archives in ``outputs/colab_cpu``), which only add seeds that
are still missing.  Then the analytic results are copied, the summaries written and the light files
collected into ``results/seminar``.

usage (from the repository root): python outputs/seminar_recovery/scripts/build_final.py
"""
import glob
import os
import shutil
import subprocess
import sys

ROOT = r"D:\Study material\SDEs\Logsiq-RNN"
HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(ROOT, "outputs", "seminar_final")


def run(*args):
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    run(os.path.join(HERE, "draft_store.py"), os.path.join(ROOT, "outputs", "colab_partial", "seminar"),
        os.path.join(ROOT, "outputs", "seminar_recovery", "runs_from_logs.json"), DST)
    for name in ("cpu_runs", "cpu2_runs", "rerun_a", "rerun_b"):
        path = os.path.join(ROOT, "outputs", "colab_cpu", f"{name}.zip")
        if os.path.exists(path):
            run("scripts/seminar.py", "--root", DST, "restore", path)
        else:
            print("missing archive:", path)
    analytic = os.path.join(DST, "analytic")
    os.makedirs(analytic, exist_ok=True)
    sources = glob.glob(os.path.join(ROOT, "outputs", "colab", "seminar", "analytic", "*.json"))
    sources += [os.path.join(ROOT, "outputs", "seminar_extra", "analytic", f"{n}.json") for n in ("geometry", "bayes")]
    for path in sources:
        shutil.copy2(path, analytic)
    run("scripts/seminar.py", "--root", DST, "summarize")
    run("scripts/seminar.py", "--root", DST, "collect", "--to", os.path.join("results", "seminar"))


if __name__ == "__main__":
    main()
