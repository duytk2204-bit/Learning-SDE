"""Executed *inside the Colab kernel* by ``scripts/colab/launch.py run``.

Runs ``python <LOGSIG_JOB>`` in the project directory, streams its output back to the CLI
and mirrors it to ``outputs/_colab/<LOGSIG_JOB_NAME>.log`` on the VM.  The kernel stays busy
for the duration of the job, which keeps the Colab runtime alive.

``LOGSIG_JOB`` may chain several commands with ``&&`` (``a.py --x 1 && b.py``): they run one
after the other inside the same execution and stop at the first failure, so a long sequence
does not depend on the connection to the local machine.  The last line of the output and of
the log file is ``[remote_job] exit code N after M min``.
"""
import os
import shlex
import subprocess
import sys
import time


def split_chain(tokens):
    """``["a.py", "1", "&&", "b.py"] -> [["a.py", "1"], ["b.py"]]``."""
    commands, current = [], []
    for token in tokens:
        if token == "&&":
            commands.append(current)
            current = []
        else:
            current.append(token)
    commands.append(current)
    return [command for command in commands if command]


def run_job() -> int:
    project = os.environ.get("LOGSIG_DIR", "/content/Logsiq-RNN")
    commands = split_chain(shlex.split(os.environ["LOGSIG_JOB"]))
    job_name = os.environ.get("LOGSIG_JOB_NAME", "job")
    log_dir = os.path.join(project, "outputs", "_colab")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, job_name + ".log")
    started = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    code = 0
    with open(log_path, "a", encoding="utf-8") as log_file:

        def emit(line: str) -> None:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()

        for index, command in enumerate(commands, start=1):
            step = f" ({index}/{len(commands)})" if len(commands) > 1 else ""
            emit(f"[remote_job]{step} {' '.join(command)}  (log: {log_path})\n")
            with subprocess.Popen(
                [sys.executable, "-u", *command], cwd=project, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
            ) as process:
                for line in process.stdout:
                    emit(line)
            code = process.returncode
            if code != 0:
                break
        emit(f"[remote_job] exit code {code} after {(time.time() - started) / 60:.1f} min\n")
    return code


if __name__ == "__main__":
    exit_code = run_job()
    if exit_code != 0:
        raise SystemExit(exit_code)
