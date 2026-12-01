"""Fetch the Chalearn 2013 gesture data from Kaggle (meant to be run on the Colab VM).

    python scripts/colab/fetch_chalearn2013.py --out data/chalearn2013_raw

The data are the files of the Kaggle competition "multi-modal-gesture-recognition"
(https://www.kaggle.com/competitions/multi-modal-gesture-recognition/data).  A Kaggle account
that accepted the rules of that competition is required; its API credentials are read by the
``kaggle`` command line tool, never by this script: put ``kaggle.json`` (Kaggle settings ->
API -> "Create Legacy API Key") in ``~/.kaggle/`` or pass the folder that holds it with
``--credentials-dir`` (default ``/content``).

The archives hold 21 GB of videos, of which only the ``Sample*_data.mat`` files (skeletons and
gesture labels, see ``logsig_rnn/data/chalearn2013.py``) are needed.  Every archive is
downloaded, scanned and deleted in turn; the ``.mat`` files end up in ``<out>/<split>/``:

* ``train``         from ``training1..4.tar.gz``,
* ``val``           from ``validation1..3.tar.gz``,
* ``val_combined``  from ``valid_all_files_combined.7z``.

The validation sessions carry no gesture labels.  The organisers published them after the
challenge as ``labels.tar.gz`` ("Files with validation labels" on the data page
http://sunai.uoc.edu/chalearn/, one ``SampleXXXXX.txt`` per session with lines
``Name;Begin;End``).  That server is gone; the split ``val_labels`` takes the 25 kB archive from
the copy of the Internet Archive and needs no Kaggle account:

    python scripts/colab/fetch_chalearn2013.py --splits val_labels --out data/chalearn2013_raw

A summary with the number of sessions and of labelled gestures per split is printed at the end.
"""
import argparse
import io
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

COMPETITION = "multi-modal-gesture-recognition"
SPLITS = {
    "train": ["training1.tar.gz", "training2.tar.gz", "training3.tar.gz", "training4.tar.gz"],
    "val": ["validation1.tar.gz", "validation2.tar.gz", "validation3.tar.gz"],
    "val_combined": ["valid_all_files_combined.7z"],
}
VAL_LABELS = "val_labels"
VAL_LABELS_URL = ("https://web.archive.org/web/20160416015439id_/"
                  "http://sunai.uoc.edu/chalearn/data/validation/labels.tar.gz")
LABEL_FILE = re.compile(r"^Sample\d{5}\.txt$")
TAR_SUFFIXES = (".tar.gz", ".tgz", ".tar")
MAT_SUFFIX = "_data.mat"


def scan(source, name: str, target_dir: str, seen: list) -> int:
    """Copy every ``*_data.mat`` found in ``source`` to ``target_dir``; return how many.

    ``source`` is a path or a binary file object, ``name`` tells what it is: a ``.mat`` file,
    a tar archive or a zip archive.  Archives are searched recursively (the challenge packs
    one ``SampleXXXXX.zip`` per recording session into the ``.tar.gz`` files).  The names of
    the first entries are appended to ``seen`` for the log.
    """
    lower = name.lower()
    base = os.path.basename(name.replace("\\", "/"))
    if lower.endswith(MAT_SUFFIX):
        os.makedirs(target_dir, exist_ok=True)
        with open(os.path.join(target_dir, base), "wb") as handle:
            if isinstance(source, (str, os.PathLike)):
                with open(source, "rb") as stream:
                    shutil.copyfileobj(stream, handle)
            else:
                shutil.copyfileobj(source, handle)
        return 1
    count = 0
    if lower.endswith(TAR_SUFFIXES):
        kwargs = {"name": source} if isinstance(source, (str, os.PathLike)) else {"fileobj": source}
        with tarfile.open(mode="r|*", **kwargs) as tar:  # stream: members are read in order
            for member in tar:
                if len(seen) < 12:
                    seen.append(f"{name} :: {member.name} ({member.size / 1e6:.1f} MB)")
                if member.isfile() and member.name.lower().endswith(TAR_SUFFIXES + (".zip", MAT_SUFFIX)):
                    count += scan(tar.extractfile(member), member.name, target_dir, seen)
    elif lower.endswith(".zip"):
        if not isinstance(source, (str, os.PathLike)):
            source = io.BytesIO(source.read())  # a zip needs random access (one session: tens of MB)
        with zipfile.ZipFile(source) as archive:
            for info in archive.infolist():
                if len(seen) < 12:
                    seen.append(f"{name} :: {info.filename} ({info.file_size / 1e6:.1f} MB)")
                if not info.is_dir() and info.filename.lower().endswith(TAR_SUFFIXES + (".zip", MAT_SUFFIX)):
                    with archive.open(info) as member:
                        count += scan(member, info.filename, target_dir, seen)
    return count


def scan_7z(path: str, target_dir: str, seen: list) -> int:
    """Unpack a ``.7z`` archive with the ``7z`` tool and scan what comes out."""
    work = path + ".unpacked"
    shutil.rmtree(work, ignore_errors=True)
    subprocess.run(["7z", "x", "-y", "-bd", f"-o{work}", path], check=True, stdout=subprocess.DEVNULL)
    count = 0
    for folder, _, files in os.walk(work):
        for file in sorted(files):
            full = os.path.join(folder, file)
            if len(seen) < 12:
                seen.append(f"{os.path.basename(path)} :: {os.path.relpath(full, work)} ({os.path.getsize(full) / 1e6:.1f} MB)")
            if file.lower().endswith(TAR_SUFFIXES + (".zip", MAT_SUFFIX)):
                count += scan(full, full, target_dir, seen)
    shutil.rmtree(work, ignore_errors=True)
    return count


def install_credentials(credentials_dir: str) -> None:
    """Make ``kaggle.json`` of ``credentials_dir`` available to the kaggle tool (not read here)."""
    home = os.path.join(os.path.expanduser("~"), ".kaggle")
    target = os.path.join(home, "kaggle.json")
    source = os.path.join(credentials_dir, "kaggle.json")
    if os.path.exists(source):
        os.makedirs(home, exist_ok=True)
        shutil.copyfile(source, target)
    if os.path.exists(target):
        os.chmod(target, stat.S_IRUSR | stat.S_IWUSR)
    elif not (os.environ.get("KAGGLE_API_TOKEN") or os.path.exists(os.path.join(home, "access_token"))):
        raise SystemExit(f"no Kaggle credentials: kaggle.json was found neither in {credentials_dir} nor in {home}")


def download(file: str, folder: str) -> str:
    """Download one competition file with the kaggle tool; return the path of what arrived."""
    os.makedirs(folder, exist_ok=True)
    result = subprocess.run(
        ["kaggle", "competitions", "download", "-c", COMPETITION, "-f", file, "-p", folder, "-q"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    for candidate in (os.path.join(folder, file), os.path.join(folder, file + ".zip")):
        if os.path.exists(candidate):
            return candidate
    message = " ".join(result.stdout.split())[-500:]
    hint = ""
    if "403" in message or "rules" in message.lower() or "forbidden" in message.lower():
        hint = f"  (has the account accepted the rules at https://www.kaggle.com/competitions/{COMPETITION}/rules ?)"
    raise SystemExit(f"download of {file} failed: {message}{hint}")


def fetch_validation_labels(target_dir: str, url: str = VAL_LABELS_URL) -> int:
    """Download the label archive of the validation set; unpack its ``SampleXXXXX.txt`` files.

    Only regular members with such a name are written, under their base name, whatever folder
    the archive claims for them.  Returns the number of label files.
    """
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read(10_000_001)
    if len(payload) > 10_000_000:
        raise SystemExit(f"{url}: unexpectedly large, not a label archive")
    os.makedirs(target_dir, exist_ok=True)
    count = 0
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:*") as tar:
        for member in tar:
            name = os.path.basename(member.name.replace("\\", "/"))
            if member.isfile() and LABEL_FILE.match(name) and member.size <= 1_000_000:
                with open(os.path.join(target_dir, name), "wb") as handle:
                    handle.write(tar.extractfile(member).read())
                count += 1
    if not count:
        raise SystemExit(f"{url}: no SampleXXXXX.txt label files inside")
    return count


def summarise(out_dir: str) -> None:
    """Sessions and labelled gestures per split (needs the project's reader and scipy).

    Sessions that have a label file in ``<out_dir>/val_labels`` are read with those labels.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
    from logsig_rnn.data.chalearn2013 import read_label_file, read_sample_mat

    labels_dir = os.path.join(out_dir, VAL_LABELS)
    if os.path.isdir(labels_dir):
        n_lines = sum(len(read_label_file(os.path.join(labels_dir, f))) for f in sorted(os.listdir(labels_dir)))
        print(f"{VAL_LABELS}: {len(os.listdir(labels_dir))} label files, {n_lines} labels", flush=True)
    for split in SPLITS:
        folder = os.path.join(out_dir, split)
        files = sorted(f for f in os.listdir(folder) if f.endswith(MAT_SUFFIX)) if os.path.isdir(folder) else []
        labelled = gestures = unreadable = 0
        for file in files:
            label_file = os.path.join(labels_dir, file[: -len(MAT_SUFFIX)] + ".txt")
            try:
                labels = read_label_file(label_file) if os.path.isfile(label_file) else None
                n = len(read_sample_mat(os.path.join(folder, file), labels))
            except Exception as exc:  # report and go on
                unreadable += 1
                if unreadable <= 3:
                    print(f"  could not read {file}: {type(exc).__name__}: {exc}", flush=True)
                continue
            labelled += n > 0
            gestures += n
        span = f" ({files[0][:11]} .. {files[-1][:11]})" if files else ""
        print(f"{split}: {len(files)} sessions{span}, {labelled} with labels, {gestures} labelled gestures, "
              f"{unreadable} unreadable", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/chalearn2013_raw")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS) + [VAL_LABELS], choices=list(SPLITS) + [VAL_LABELS])
    parser.add_argument("--credentials-dir", default="/content", help="folder that holds kaggle.json")
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()

    if VAL_LABELS in args.splits:   # not a Kaggle file: the label archive of the organisers
        count = fetch_validation_labels(os.path.join(args.out, VAL_LABELS))
        print(f"{VAL_LABELS}: {count} label files -> {os.path.join(args.out, VAL_LABELS)}", flush=True)
    kaggle_splits = [split for split in args.splits if split in SPLITS]
    if kaggle_splits:
        install_credentials(args.credentials_dir)
    downloads = os.path.join(args.out, "_downloads")
    for split in kaggle_splits:
        target = os.path.join(args.out, split)
        for file in SPLITS[split]:
            marker = os.path.join(args.out, f".{file}.done")
            if os.path.exists(marker):
                print(f"{file}: already done", flush=True)
                continue
            print(f"{file}: downloading", flush=True)
            path = download(file, downloads)
            seen: list = []
            size = os.path.getsize(path) / 1e9
            count = scan_7z(path, target, seen) if path.lower().endswith(".7z") else scan(path, path, target, seen)
            print(f"{file}: {size:.2f} GB, {count} *{MAT_SUFFIX} files -> {target}", flush=True)
            for line in seen:
                print("    " + line, flush=True)
            if not args.keep_archives:
                os.remove(path)
            open(marker, "w").close()
    summarise(args.out)


if __name__ == "__main__":
    main()
