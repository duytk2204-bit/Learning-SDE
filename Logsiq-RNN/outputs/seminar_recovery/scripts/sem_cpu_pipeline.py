"""One-off orchestration (not part of the project): a high-RAM CPU runtime takes over the
signature-model part of the seminar experiments that the T4 chain has not reached yet.

1. upload the imported T = 10 grid runs and restore them;
2. train imputation9 (signature models, without the runs shared with imputation6) and the grid,
   then archive every run record of this machine;
3. download the archive, deliver it to the T4 as ``outputs/seminar/inbox_cpu.zip`` (its next
   ``train`` steps restore it and skip those runs) and check the copy;
4. always release the CPU runtime.
"""
import hashlib
import os
import re
import subprocess
import sys
import time

ROOT = r"D:\Study material\SDEs\Logsiq-RNN"
LAUNCH = os.path.join(ROOT, "scripts", "colab", "launch.py")
SCRATCH = os.path.dirname(os.path.abspath(__file__))
SESSION = "logsig-semcpu"
T4 = "logsig-sem2"
JOB = "sem_cpu"
POLL = 120
MAX_WAIT_H = 8.0
LOCAL_DIR = os.path.join(ROOT, "outputs", "colab_cpu")
ARCHIVE_REMOTE = "outputs/seminar/cpu_runs.zip"
INBOX_REMOTE = "outputs/seminar/inbox_cpu.zip"
SIG = ["sig_olr", "sig_rnn", "logsig_rnn"]
CHAIN = [
    "scripts/seminar.py", "restore", "/content/sem_runs_import.zip", "&&",
    "scripts/seminar.py", "train", "imputation9", "--models", *SIG, "--exclude", "imputation6", "--workers", "8", "&&",
    "scripts/seminar.py", "train", "grid", "--workers", "8", "&&",
    "scripts/seminar.py", "archive", ARCHIVE_REMOTE,
]


def log(message):
    print(f"[cpu {time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def launch(session, *args, quiet=False):
    out = subprocess.DEVNULL if quiet else None
    return subprocess.run([sys.executable, "-u", LAUNCH, "-s", session, *args], cwd=ROOT, stdout=out, stderr=out).returncode


def retry(what, session, *args, attempts=6, pause=30):
    for _ in range(attempts):
        if launch(session, *args) == 0:
            return True
        time.sleep(pause)
    log(f"WARNING: '{what}' did not succeed after {attempts} attempts")
    return False


def remote_log():
    local = os.path.join(SCRATCH, f"remote_{JOB}.log")
    if os.path.exists(local):
        os.remove(local)
    if launch(SESSION, "download", f"outputs/_colab/{JOB}.log", local, quiet=True) != 0 or not os.path.exists(local):
        return None
    with open(local, encoding="utf-8", errors="replace") as handle:
        return handle.read()


def wait_for_exit():
    start, last_line = time.time(), None
    while time.time() - start < MAX_WAIT_H * 3600:
        text = remote_log()
        if text is not None:
            lines = [l for l in text.splitlines() if l.strip()]
            if lines and lines[-1] != last_line:
                last_line = lines[-1]
                log(f"VM: {last_line[:160]}")
            m = re.search(r"\[remote_job\] exit code (-?\d+)", text)
            if m:
                return int(m.group(1))
        time.sleep(POLL)
    return None


def sha(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def main():
    problems = []
    os.makedirs(LOCAL_DIR, exist_ok=True)
    try:
        if not retry("upload imported grid runs", SESSION, "upload", os.path.join(SCRATCH, "sem_runs_import.zip"),
                     "/content/sem_runs_import.zip"):
            problems.append("imported grid runs not uploaded")
            return 2
        launch(SESSION, "run", "--job", JOB, "--", *CHAIN)       # streams; returns when the job ends or the link drops
        code = wait_for_exit()
        log(f"job on the CPU runtime: exit code {code}")
        if code != 0:
            problems.append(f"the CPU job did not finish (exit code {code})")
        local_zip = os.path.join(LOCAL_DIR, "cpu_runs.zip")
        if os.path.exists(local_zip):
            os.remove(local_zip)
        if code == 0 and retry("download archive", SESSION, "download", ARCHIVE_REMOTE, local_zip) and os.path.exists(local_zip):
            launch(SESSION, "download", f"outputs/_colab/{JOB}.log", os.path.join(LOCAL_DIR, f"{JOB}.log"), quiet=True)
            log(f"archive downloaded: {os.path.getsize(local_zip) / 1e3:.0f} kB")
            if retry("deliver to the T4", T4, "upload", local_zip, INBOX_REMOTE):
                back = os.path.join(SCRATCH, "inbox_check.zip")
                if os.path.exists(back):
                    os.remove(back)
                launch(T4, "download", INBOX_REMOTE, back, quiet=True)
                if os.path.exists(back) and sha(back) == sha(local_zip):
                    log(f"delivered to {T4}:{INBOX_REMOTE} (checked)")
                else:
                    problems.append("the copy on the T4 does not match")
            else:
                problems.append("archive not delivered to the T4")
        elif code == 0:
            problems.append("archive not downloaded")
    finally:
        retry("stop", SESSION, "stop")
    if problems:
        log("CPU PIPELINE FINISHED WITH PROBLEMS: " + "; ".join(problems))
        return 2
    log("CPU PIPELINE DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
