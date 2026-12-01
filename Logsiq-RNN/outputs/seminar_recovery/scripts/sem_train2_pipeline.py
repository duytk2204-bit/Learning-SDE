"""One-off orchestration (not part of the project), continuation after the job was interrupted: the training part of the seminar experiments on
a fresh Colab T4 runtime of the (new) account.  The analytic results already exist locally.

1. allocate a T4 runtime, upload the project and the imported grid runs;
2. run the chain of training steps as one remote job (the VM goes on if this machine loses the
   connection); poll the VM log (contents API) until ``[remote_job] exit code N``;
3. if N != 0, rerun the chain from the step that failed (finished seeds are cached on the VM);
4. download ``outputs/`` and always release the runtime.

Exit code 0: every step finished and the outputs were downloaded.
"""
import os
import re
import subprocess
import sys
import time

ROOT = r"D:\Study material\SDEs\Logsiq-RNN"
LAUNCH = os.path.join(ROOT, "scripts", "colab", "launch.py")
SCRATCH = os.path.dirname(os.path.abspath(__file__))
SESSION = "logsig-sem2"
POLL = 300
MAX_WAIT_H = 16.0
W = ["--workers", "1", "--cpu-workers", "1"]
STEPS = [
    ["scripts/seminar.py", "train", "imputation6", "dose", "rate", "mechanism", *W],
    ["scripts/seminar.py", "train", "steps", "denoise", *W],
    ["scripts/seminar.py", "train", "imputation9", *W],
    ["scripts/seminar.py", "train", "grid", *W],
    ["scripts/seminar.py", "summarize"],
    ["scripts/seminar.py", "collect"],
]


def log(message):
    print(f"[train {time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def launch(*args, quiet=False):
    out = subprocess.DEVNULL if quiet else None
    return subprocess.run([sys.executable, "-u", LAUNCH, "-s", SESSION, *args], cwd=ROOT, stdout=out, stderr=out).returncode


def retry(what, *args, attempts=8, pause=60):
    for _ in range(attempts):
        if launch(*args) == 0:
            return True
        time.sleep(pause)
    log(f"WARNING: '{what}' did not succeed after {attempts} attempts")
    return False


def remote_log(name):
    local = os.path.join(SCRATCH, f"remote_{name}.log")
    if os.path.exists(local):
        os.remove(local)
    if launch("download", f"outputs/_colab/{name}.log", local, quiet=True) != 0 or not os.path.exists(local):
        return None
    with open(local, encoding="utf-8", errors="replace") as handle:
        return handle.read()


def wait_for_exit(name):
    start, last_line, failures = time.time(), None, 0
    while time.time() - start < MAX_WAIT_H * 3600:
        text = remote_log(name)
        if text is None:
            failures += 1
            if failures % 3 == 0:
                log(f"could not read the VM log ({failures} times in a row)")
        else:
            failures = 0
            lines = [l for l in text.splitlines() if l.strip()]
            if lines and lines[-1] != last_line:
                last_line = lines[-1]
                log(f"VM: {last_line[:160]}")
            m = re.search(r"\[remote_job\] exit code (-?\d+)", text)
            if m:
                return int(m.group(1)), text
        time.sleep(POLL)
    return None, None


def failed_step(text):
    started = [int(k) for k in re.findall(r"\[remote_job\] \((\d+)/\d+\)", text)]
    return (max(started) - 1) if started else 0


def chain_from(index):
    chain = []
    for i, step in enumerate(STEPS[index:]):
        if i:
            chain.append("&&")
        chain += step
    return chain


def main():
    """The runtime already exists (job interrupted to change the seeds of the raw models)."""
    problems = []
    try:
        launch("run", "--job", "sem_train2", "--", *chain_from(0))
        code, text = wait_for_exit("sem_train2")
        log(f"chained job on the VM: exit code {code}")
        if code is None:
            problems.append("gave up waiting for the chained job")
        elif code != 0:
            k = failed_step(text)
            log(f"rerunning the chain from step {k + 1}/{len(STEPS)}")
            launch("run", "--job", "sem_train2_retry", "--", *chain_from(k))
            code2, _ = wait_for_exit("sem_train2_retry")
            log(f"rerun on the VM: exit code {code2}")
            if code2 != 0:
                problems.append("the chain of experiments did not finish")
        if not retry("pull", "pull"):
            problems.append("outputs not downloaded")
    finally:
        retry("stop", "stop")
    if problems:
        log("PIPELINE FINISHED WITH PROBLEMS: " + "; ".join(problems))
        return 2
    log("PIPELINE DONE: outputs/colab/seminar")
    return 0


if __name__ == "__main__":
    sys.exit(main())
