"""Run the experiments on Google Colab through the Colab CLI (``pip install google-colab-cli``).

Typical session (from the repository root)::

    python scripts/colab/launch.py start --gpu T4                 # allocate a runtime
    python scripts/colab/launch.py push                           # upload + unpack the project
    python scripts/colab/launch.py run -- scripts/reproduce.py table2
    python scripts/colab/launch.py run -- scripts/reproduce.py pendigits
    python scripts/colab/launch.py pull                           # download outputs/ -> outputs/colab/
    python scripts/colab/launch.py stop                           # release the runtime (!)

``run`` executes ``python <args>`` inside ``/content/Logsiq-RNN`` on the VM; its output is
streamed back and also written to ``outputs/_colab/<job>.log`` on the VM, so a dropped
connection does not lose anything (use ``tail`` to look at a log later).  Several commands
can be chained in one remote execution with a quoted ``&&``; the chain stops at the first
failure and keeps running on the VM even if the local machine goes away::

    python scripts/colab/launch.py run -- scripts/prepare_data.py sde "&&" scripts/reproduce.py table2

``push-runs`` uploads the per-run results that an earlier ``pull`` brought back
(``outputs/colab/runs``), so that a new VM does not train finished seeds again.

The CLI must already be authenticated (``colab sessions`` works).  A running runtime
consumes compute units until ``stop`` is called.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import time
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REMOTE_DIR = "/content/Logsiq-RNN"
REMOTE_ZIP = "/content/logsig_project.zip"
REMOTE_OUT_ZIP = "/content/logsig_outputs.zip"
REMOTE_RUNS_ZIP = "/content/logsig_runs.zip"
REMOTE_PART = "/content/logsig_upload_part_{:03d}"
UPLOAD_PART_BYTES = 40 * 1024 * 1024  # larger files are uploaded in parts, see cmd_upload
UPLOAD_ATTEMPTS = 4
RUN_FILES = (".json", ".yaml")  # metrics / history / config of a finished run
BUILD_DIR = os.path.join(ROOT, ".colab_build")
EXCLUDED_TOP_LEVEL = {"outputs", "data", "results", ".colab_build"}  # artefacts at the repository root only
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}  # at any depth
REDIRECTED_USER_BASE = ("LocalCache", "Roaming", "Python")  # inside %LOCALAPPDATA%\Packages\<app>, see find_cli


def find_cli() -> str:
    """Locate the ``colab`` executable (PATH, ``COLAB_CLI`` or the python scripts folders)."""
    candidates = [os.environ.get("COLAB_CLI"), shutil.which("colab")]
    exe = "colab.exe" if os.name == "nt" else "colab"
    for scheme in (None, f"{os.name}_user"):
        try:
            candidates.append(os.path.join(sysconfig.get_path("scripts", scheme) if scheme else sysconfig.get_path("scripts"), exe))
        except KeyError:
            pass
    if os.name == "nt":
        # an app installed from a store package (MSIX) redirects "pip install --user" into its
        # own copy of AppData, which other terminals do not see under %APPDATA%
        candidates += sorted(glob.glob(os.path.join(
            os.environ.get("LOCALAPPDATA", ""), "Packages", "*", *REDIRECTED_USER_BASE, "Python*", "Scripts", exe)))
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    raise FileNotFoundError("the 'colab' CLI was not found; install google-colab-cli or set COLAB_CLI")


def cli_env() -> dict:
    """Environment for the CLI: UTF-8 output and, for a redirected install, its package folder."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    marker = os.path.join(*REDIRECTED_USER_BASE)
    cli = find_cli()
    if marker in cli and not env.get("PYTHONUSERBASE"):
        env["PYTHONUSERBASE"] = cli[: cli.index(marker) + len(marker)]  # where the launcher's package lives
    return env


def colab(args, input_text=None, check=True) -> int:
    env = cli_env()
    cmd = [find_cli(), *args]
    print("$ colab " + " ".join(args), flush=True)
    proc = subprocess.run(cmd, input=input_text, text=True if input_text is not None else None, env=env)
    if check and proc.returncode != 0:
        raise SystemExit(f"colab {args[0]} failed with exit code {proc.returncode}")
    return proc.returncode


def colab_capture(args, input_text: str) -> str:
    """Run a short ``colab`` command, echo its output and return it.

    ``colab exec`` exits with 0 even when the remote code fails: callers look for a line
    that the remote code only prints on success.
    """
    env = cli_env()
    print("$ colab " + " ".join(args), flush=True)
    proc = subprocess.run(
        [find_cli(), *args], input=input_text, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n", flush=True)
    if proc.returncode != 0:
        raise SystemExit(f"colab {args[0]} failed with exit code {proc.returncode}")
    return proc.stdout


def colab_stream(args) -> int:
    """Run a ``colab`` command, echo its output and return the exit code of the remote job.

    ``colab exec`` itself exits with 0 even when the remote code fails, so the code is read
    from the ``[remote_job] exit code N`` line printed by ``remote_job.py``.  A missing line
    (connection lost, kernel died) counts as a failure.
    """
    env = cli_env()
    print("$ colab " + " ".join(args), flush=True)
    proc = subprocess.Popen(
        [find_cli(), *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    remote_code = None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        match = re.search(r"\[remote_job\] exit code (\d+)", line)
        if match:
            remote_code = int(match.group(1))
    cli_code = proc.wait()
    return (cli_code or 1) if remote_code is None else remote_code


def make_zip() -> str:
    os.makedirs(BUILD_DIR, exist_ok=True)
    target = os.path.join(BUILD_DIR, "logsig_project.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder, dirs, files in os.walk(ROOT):
            top_level = os.path.abspath(folder) == ROOT
            dirs[:] = [
                d for d in dirs
                if d not in EXCLUDED_DIRS and not d.endswith(".egg-info") and not (top_level and d in EXCLUDED_TOP_LEVEL)
            ]
            for name in files:
                if name.endswith((".pyc", ".pyo")):
                    continue
                full = os.path.join(folder, name)
                zf.write(full, os.path.relpath(full, ROOT).replace(os.sep, "/"))
    return target


UNPACK = f"""
import os, shutil, zipfile
dst = {REMOTE_DIR!r}
for sub in ("src", "scripts", "configs", "tests"):
    shutil.rmtree(os.path.join(dst, sub), ignore_errors=True)
os.makedirs(dst, exist_ok=True)
with zipfile.ZipFile({REMOTE_ZIP!r}) as zf:
    zf.extractall(dst)
import torch
print("unpacked to", dst, "| torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
"""

def make_runs_zip(source: str, target: str, match=None) -> int:
    """Zip the light files of the finished runs under ``source``; return the number of files.

    ``source`` has the layout of ``outputs/runs`` (``<data set>/<model>_<hash>/seed<k>/...``);
    ``match`` keeps only the run folders whose relative path contains that text.
    """
    count = 0
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder, dirs, files in os.walk(source):
            dirs.sort()
            relative = os.path.relpath(folder, source).replace(os.sep, "/")
            if relative == "." or (match and match not in relative):
                continue
            for name in sorted(files):
                if name.endswith(RUN_FILES):
                    zf.write(os.path.join(folder, name), f"{relative}/{name}")
                    count += 1
    return count


UNPACK_RUNS = f"""
import os, zipfile
dst = os.path.join({REMOTE_DIR!r}, "outputs", "runs")
added = kept = 0
with zipfile.ZipFile({REMOTE_RUNS_ZIP!r}) as zf:
    for name in zf.namelist():
        target = os.path.join(dst, name)
        if os.path.exists(target):  # never replace a result computed on this VM
            kept += 1
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as handle:
            handle.write(zf.read(name))
        added += 1
print("run cache:", added, "files added,", kept, "already present")
"""

PACK_OUTPUTS = f"""
import os, zipfile
src = os.path.join({REMOTE_DIR!r}, "outputs")
count = 0
with zipfile.ZipFile({REMOTE_OUT_ZIP!r}, "w", zipfile.ZIP_DEFLATED) as zf:
    for folder, dirs, files in os.walk(src):
        for name in files:
            if name.endswith((".pt", ".npz", ".npy")) and not INCLUDE_BINARIES:
                continue
            full = os.path.join(folder, name)
            zf.write(full, os.path.relpath(full, src))
            count += 1
print("packed", count, "files,", os.path.getsize({REMOTE_OUT_ZIP!r}), "bytes")
"""


JOIN_PARTS = r"""
import hashlib, os
digest = hashlib.sha256()
os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
with open(target + ".part", "wb") as out:
    for part in parts:
        with open(part, "rb") as handle:
            data = handle.read()
        digest.update(data)
        out.write(data)
if digest.hexdigest() != expected:
    os.remove(target + ".part")
    raise SystemExit("upload: checksum mismatch for " + target)
os.replace(target + ".part", target)
for part in parts:
    os.remove(part)
print("joined %d parts: %s (%d bytes)" % (len(parts), target, os.path.getsize(target)))
"""


def cmd_start(args) -> None:
    extra = ["--gpu", args.gpu] if args.gpu and args.gpu.lower() not in ("none", "cpu") else []
    if args.high_mem:
        extra.append("--high-mem")
    colab(["new", "-s", args.session, *extra])


def cmd_push(args) -> None:
    archive = make_zip()
    print(f"project archive: {archive} ({os.path.getsize(archive) / 1e3:.0f} kB)")
    colab(["upload", "-s", args.session, archive, REMOTE_ZIP])
    if "unpacked to" not in colab_capture(["exec", "-s", args.session, "--timeout", "600"], UNPACK):
        raise SystemExit("the project was not unpacked on the VM")


def cmd_push_runs(args) -> None:
    source = os.path.join(ROOT, "outputs", "colab", "runs")  # where `pull` puts outputs/runs of the VM
    os.makedirs(BUILD_DIR, exist_ok=True)
    archive = os.path.join(BUILD_DIR, "logsig_runs.zip")
    count = make_runs_zip(source, archive, args.match)
    if count == 0:
        raise SystemExit(f"no finished runs found under {source}" + (f" matching {args.match!r}" if args.match else ""))
    print(f"run cache archive: {count} files ({os.path.getsize(archive) / 1e3:.0f} kB)")
    colab(["upload", "-s", args.session, archive, REMOTE_RUNS_ZIP])
    if "run cache:" not in colab_capture(["exec", "-s", args.session, "--timeout", "600"], UNPACK_RUNS):
        raise SystemExit("the finished runs were not unpacked on the VM")


def cmd_run(args) -> None:
    if not args.command:
        raise SystemExit("nothing to run: python scripts/colab/launch.py run -- scripts/reproduce.py table2")
    job = args.job or re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(args.command))[:60] + time.strftime("_%H%M%S")
    command = " ".join(_quote(a) for a in args.command)
    code = colab_stream([
        "exec", "-s", args.session, "--timeout", "0",
        "--env", f"LOGSIG_JOB={command}", "--env", f"LOGSIG_JOB_NAME={job}", "--env", f"LOGSIG_DIR={REMOTE_DIR}",
        "-f", os.path.join(ROOT, "scripts", "colab", "remote_job.py"),
    ])
    if code != 0:  # lets shell chains stop: `launch.py run ... && launch.py run ...`
        raise SystemExit(code)


def _quote(arg: str) -> str:
    return arg if re.fullmatch(r"[A-Za-z0-9_./=:,\[\]-]+", arg) else "'" + arg.replace("'", "'\\''") + "'"


def cmd_tail(args) -> None:
    code = (
        "import glob, os\n"
        f"logs = sorted(glob.glob(os.path.join({REMOTE_DIR!r}, 'outputs', '_colab', '*.log')), key=os.path.getmtime)\n"
        "for path in logs[-%d:]:\n"
        "    print('=====', path)\n"
        "    print(''.join(open(path, encoding='utf-8', errors='replace').readlines()[-%d:]))\n" % (args.files, args.lines)
    )
    colab(["exec", "-s", args.session, "--timeout", "120"], input_text=code)


def cmd_pull(args) -> None:
    code = PACK_OUTPUTS.replace("INCLUDE_BINARIES", "True" if args.checkpoints else "False")
    colab(["exec", "-s", args.session, "--timeout", "600"], input_text=code)
    os.makedirs(BUILD_DIR, exist_ok=True)
    local_zip = os.path.join(BUILD_DIR, f"outputs_{args.session}.zip")
    if os.path.exists(local_zip):
        os.remove(local_zip)
    colab(["download", "-s", args.session, REMOTE_OUT_ZIP, local_zip])
    target = os.path.join(ROOT, "outputs", "colab")
    os.makedirs(target, exist_ok=True)
    with zipfile.ZipFile(local_zip) as zf:
        zf.extractall(target)
    print(f"outputs extracted to {target}")


def remote_path(path: str) -> str:
    """A path on the VM: absolute as given, otherwise relative to the project directory."""
    return path if path.startswith("/") else f"{REMOTE_DIR}/{path}"


def split_file(path: str, folder: str, part_bytes: int = UPLOAD_PART_BYTES):
    """Cut a file into parts of at most ``part_bytes``: their paths and the SHA-256 of the file."""
    os.makedirs(folder, exist_ok=True)
    digest, parts = hashlib.sha256(), []
    with open(path, "rb") as handle:
        while True:
            data = handle.read(part_bytes)
            if not data:
                break
            digest.update(data)
            parts.append(os.path.join(folder, f"upload_part_{len(parts):03d}"))
            with open(parts[-1], "wb") as out:
                out.write(data)
    return parts, digest.hexdigest()


def join_code(parts, target: str, sha256: str) -> str:
    """Python code that joins uploaded ``parts`` into ``target`` and checks the SHA-256."""
    return f"parts, target, expected = {list(parts)!r}, {target!r}, {sha256!r}\n" + JOIN_PARTS


def cmd_upload(args) -> None:
    local, remote = os.path.abspath(args.local), remote_path(args.remote)
    if os.path.getsize(local) <= UPLOAD_PART_BYTES:
        colab(["upload", "-s", args.session, local, remote])
        return
    # `colab upload` sends a file in one request and large requests are cut off (a 96 MB file
    # never arrived, a 67 MB one did): send parts and join them on the VM
    folder = os.path.join(BUILD_DIR, "upload_parts")
    parts, sha256 = split_file(local, folder)
    remote_parts = [REMOTE_PART.format(i) for i in range(len(parts))]
    print(f"{os.path.basename(local)}: {os.path.getsize(local) / 1e6:.0f} MB, sent in {len(parts)} parts", flush=True)
    try:
        for part, remote_part in zip(parts, remote_parts):
            for _ in range(UPLOAD_ATTEMPTS):
                if colab(["upload", "-s", args.session, part, remote_part], check=False) == 0:
                    break
                time.sleep(10)
            else:
                raise SystemExit(f"{os.path.basename(part)} of {local} could not be uploaded")
        code = join_code(remote_parts, remote, sha256)
        if "joined" not in colab_capture(["exec", "-s", args.session, "--timeout", "600"], code):
            raise SystemExit(f"{remote} was not assembled on the VM")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def cmd_download(args) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(args.local)), exist_ok=True)
    colab(["download", "-s", args.session, remote_path(args.remote), os.path.abspath(args.local)])


def cmd_stop(args) -> None:
    colab(["stop", "-s", args.session])


def cmd_status(args) -> None:
    colab(["sessions"], check=False)
    colab(["usage"], check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", "-s", default="logsig-rnn", help="Colab session name")
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("start", help="allocate a runtime")
    p.add_argument("--gpu", default="T4", help="T4, L4, A100, ... ('none' for a CPU runtime)")
    p.add_argument("--high-mem", action="store_true")
    p.set_defaults(func=cmd_start)
    sub.add_parser("push", help="upload and unpack the project").set_defaults(func=cmd_push)
    p = sub.add_parser("push-runs", help="upload finished runs (outputs/colab/runs) so that the VM does not repeat them")
    p.add_argument("--match", default=None, help="only run folders whose path contains this text, e.g. ntu120")
    p.set_defaults(func=cmd_push_runs)
    p = sub.add_parser("run", help="run 'python <args>' in the project directory of the VM ('&&' chains commands)")
    p.add_argument("--job", default=None, help="name of the remote log file")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("tail", help="show the end of the most recent remote job logs")
    p.add_argument("--lines", type=int, default=30)
    p.add_argument("--files", type=int, default=1)
    p.set_defaults(func=cmd_tail)
    p = sub.add_parser("pull", help="download the outputs/ folder of the VM")
    p.add_argument("--checkpoints", action="store_true", help="also download model checkpoints / arrays")
    p.set_defaults(func=cmd_pull)
    p = sub.add_parser("upload", help="copy one local file to the VM (up to 40 MB also while a job is running; "
                                      "larger files go in parts that the idle VM joins)")
    p.add_argument("local")
    p.add_argument("remote", help="absolute path on the VM, or a path relative to the project directory")
    p.set_defaults(func=cmd_upload)
    p = sub.add_parser("download", help="copy one file of the VM to this machine (works while a job is running)")
    p.add_argument("remote", help="absolute path on the VM, or a path relative to the project directory")
    p.add_argument("local")
    p.set_defaults(func=cmd_download)
    sub.add_parser("stop", help="release the runtime").set_defaults(func=cmd_stop)
    sub.add_parser("status", help="list sessions and compute-unit usage").set_defaults(func=cmd_status)
    args = parser.parse_args()
    if getattr(args, "command", None) and args.command[0] == "--":
        args.command = args.command[1:]
    if hasattr(sys.stdout, "reconfigure"):  # remote logs are UTF-8 whatever the local console is
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args.func(args)


if __name__ == "__main__":
    main()
