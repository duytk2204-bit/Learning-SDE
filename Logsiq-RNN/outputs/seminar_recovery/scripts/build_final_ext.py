"""Add the extension runs (other equations) to the final seminar store and refresh the summaries.

The archives downloaded from the CPU / T4 runtimes (``outputs/colab_ext/semext*.zip``) are restored
into ``outputs/seminar_final`` (their records live under ``runs/ext_<equation>``), the information
floors computed locally are copied, the summaries rewritten and the light files collected into
``results/seminar``.

usage (from the repository root): python outputs/seminar_recovery/scripts/build_final_ext.py
"""
import glob
import os
import shutil
import subprocess
import sys

ROOT = r"D:\Study material\SDEs\Logsiq-RNN"
DST = os.path.join(ROOT, "outputs", "seminar_final")


def run(*args):
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    for path in sorted(glob.glob(os.path.join(ROOT, "outputs", "colab_ext", "semext*.zip"))):
        run("scripts/seminar.py", "--root", DST, "restore", path)
    # runs trained on this machine: paper(10) of the extension, and the two follow-up questions
    followup = os.path.join(ROOT, "outputs", "seminar_followup")
    for local in (os.path.join(ROOT, "outputs", "seminar_ext_paper10"), followup):
        if os.path.isdir(os.path.join(local, "runs")):
            archive = os.path.join(local, "local_runs.zip")
            run("scripts/seminar.py", "--root", local, "archive", archive)
            run("scripts/seminar.py", "--root", DST, "restore", archive)
    os.makedirs(os.path.join(DST, "analytic"), exist_ok=True)
    for path in (os.path.join(ROOT, "outputs", "seminar_ext_local", "analytic", "ext_bayes.json"),
                 os.path.join(followup, "analytic", "tail_floor.json")):
        if os.path.exists(path):
            shutil.copy2(path, os.path.join(DST, "analytic"))
    run("scripts/seminar.py", "--root", DST, "summarize")
    run("scripts/seminar.py", "--root", DST, "collect", "--to", os.path.join("results", "seminar"))


if __name__ == "__main__":
    main()
