"""Fetch the NTU RGB+D skeleton archives from Google Drive (meant to be run on the Colab VM).

    python scripts/colab/fetch_ntu120.py --ids <id of s001-s017.zip> <id of s018-s032.zip> --out data/ntu120_raw

``--ids`` are the Google Drive file ids of the two "skeleton data only" links published in
the README of https://github.com/shahroudy/NTURGB-D (the data set is subject to the terms
of its release agreement: https://rose1.ntu.edu.sg/dataset/actionRecognition).  The script
downloads the archives with ``gdown``, extracts the ``*.skeleton`` files, deletes the
archives and also fetches the official list of samples with missing skeletons.

Google Drive sometimes refuses a popular file for hours ("Too many users have viewed or
downloaded this file recently"), and it can do so between two downloads.  The archives are
therefore requested at the same time.  If one arrives and another is refused, the refused
one is requested again every five minutes for at most ``--retry-minutes`` (default 0: fail
at once); if nothing arrives the script fails immediately, since nothing would be lost by
trying again later.  A finished part is never downloaded twice (``*.done`` markers).
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

MISSING_LIST_URL = (
    "https://raw.githubusercontent.com/shahroudy/NTURGB-D/master/Matlab/"
    "NTU_RGBD120_samples_with_missing_skeletons.txt"
)
RETRY_SECONDS = 300
SAMPLE_NAME = re.compile(r"S\d{3}C\d{3}P\d{3}R\d{3}A\d{3}")


def try_download(gdown, file_id: str, archive: str):
    """Download one archive.  Return ``None`` on success, otherwise the reason of the failure."""
    try:
        result = gdown.download(id=file_id, output=archive, quiet=True)
    except Exception as exc:  # recent gdown versions raise when Google Drive refuses the file
        return " ".join(str(exc).split())[:300] or type(exc).__name__
    if result is None or not os.path.exists(archive):
        return "nothing was written (Google Drive quota or permission problem)"
    return None


def extract(archive: str, target: str) -> None:
    if shutil.which("unzip"):
        subprocess.run(["unzip", "-q", "-o", archive, "-d", target], check=True)
    else:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)


def fetch_archives(gdown, ids, out_dir: str, retry_minutes: float = 0.0, keep_archives: bool = False) -> None:
    """Download and extract every archive; raise ``SystemExit`` if one cannot be obtained."""
    os.makedirs(out_dir, exist_ok=True)
    todo = {}  # part number -> (file id, archive path)
    for number, file_id in enumerate(ids, start=1):
        archive = os.path.join(out_dir, f"skeletons_part{number}.zip")
        if os.path.exists(archive + ".done"):
            print(f"part {number}: already extracted", flush=True)
        else:
            todo[number] = (file_id, archive)
    obtained = len(ids) - len(todo)
    deadline = None  # set when the first refusal is met
    while todo:
        # gdown only moves a download to its final name once it is complete
        wanted = {number: part for number, part in todo.items() if not os.path.exists(part[1])}
        for number, (file_id, _) in wanted.items():
            print(f"part {number}: downloading Google Drive file {file_id}", flush=True)
        reasons = {}
        if wanted:
            with ThreadPoolExecutor(max_workers=len(wanted)) as pool:
                outcomes = pool.map(lambda part: try_download(gdown, *part), wanted.values())
                reasons = dict(zip(wanted, outcomes))
        for number in sorted(todo):
            file_id, archive = todo[number]
            if not os.path.exists(archive):
                print(f"part {number}: refused: {reasons.get(number)}", flush=True)
                continue
            print(f"part {number}: {os.path.getsize(archive) / 1e9:.2f} GB, extracting", flush=True)
            extract(archive, os.path.join(out_dir, f"part{number}"))
            if not keep_archives:
                os.remove(archive)
            open(archive + ".done", "w").close()
            del todo[number]
            obtained += 1
        if not todo:
            break
        missing = ", ".join(str(number) for number in sorted(todo))
        if obtained == 0:
            raise SystemExit(f"no archive could be downloaded (part {missing}): Google Drive quota or permission problem")
        if deadline is None:
            deadline = time.time() + retry_minutes * 60
        if time.time() + RETRY_SECONDS > deadline:
            raise SystemExit(f"part {missing} could not be downloaded within {retry_minutes:g} min of retries")
        print(f"part {missing}: asking again in {RETRY_SECONDS / 60:g} min", flush=True)
        time.sleep(RETRY_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", nargs="+", required=True, help="Google Drive file ids of the skeleton archives")
    parser.add_argument("--out", default="data/ntu120_raw")
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--retry-minutes", type=float, default=0.0,
                        help="how long to keep asking for an archive that Google Drive refuses, "
                             "once another archive has arrived (the runtime is billed meanwhile)")
    args = parser.parse_args()

    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown

    fetch_archives(gdown, args.ids, args.out, retry_minutes=args.retry_minutes, keep_archives=args.keep_archives)
    missing = os.path.join(args.out, "NTU_RGBD120_samples_with_missing_skeletons.txt")
    if not os.path.exists(missing):
        urllib.request.urlretrieve(MISSING_LIST_URL, missing)
    with open(missing) as handle:  # the list starts with two lines of explanation
        n_missing = sum(1 for line in handle if SAMPLE_NAME.fullmatch(line.strip()))
    n_files = len(glob.glob(os.path.join(args.out, "**", "*.skeleton"), recursive=True))
    print(f"{n_files} skeleton files under {args.out}; {n_missing} samples listed as missing skeletons", flush=True)


if __name__ == "__main__":
    main()
