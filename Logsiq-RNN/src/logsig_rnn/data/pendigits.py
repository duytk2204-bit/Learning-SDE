"""UCI Pen-Based Recognition of Handwritten Digits (Appendix D.1).

Two versions of the data set are used by the paper:

* ``pendigits-orig.{tra,tes}``: the original pen trajectories (UNIPEN format, variable
  length, 7494 training and 3498 test digits) -- the "sequential pen-digit data";
* ``pendigits.{tra,tes}``: the same digits spatially re-sampled to 8 points by UCI, used as
  the "down-sampled" test data of Figure 9.

Source (footnote 15 of the paper):
https://archive.ics.uci.edu/ml/datasets/Pen-Based+Recognition+of+Handwritten+Digits
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import urllib.request
import zipfile
from typing import List, Tuple

import numpy as np

UCI_BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/pendigits/"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip"
ORIG_FILES = {"train": "pendigits-orig.tra", "test": "pendigits-orig.tes"}
RESAMPLED_FILES = {"train": "pendigits.tra", "test": "pendigits.tes"}
N_SAMPLES = {"train": 7494, "test": 3498}


# --------------------------------------------------------------------------------------
# download / decompression
# --------------------------------------------------------------------------------------
def unlzw(data: bytes) -> bytes:
    """Decompress a Unix ``compress`` (``.Z``, LZW) stream in pure python.

    Port of Mark Adler's public-domain ``unlzw``: variable-width LSB-first codes starting
    at 9 bits, optional block mode (code 256 clears the table) and the historical padding
    of the code stream to a multiple of 8 codes whenever the code width changes.
    """
    if len(data) < 3 or data[0] != 0x1F or data[1] != 0x9D:
        raise ValueError("not a compress (.Z) stream")
    flags = data[2]
    if flags & 0x60:
        raise ValueError("unknown lzw flags set")
    max_bits = flags & 0x1F
    if not 9 <= max_bits <= 16:
        raise ValueError("lzw bits out of range")
    if max_bits == 9:
        max_bits = 10
    block_mode = bool(flags & 0x80)
    n = len(data)
    if n == 3:
        return b""
    if n == 4:
        raise ValueError("lzw stream ended prematurely")

    bits, mask = 9, 0x1FF
    end = 256 if block_mode else 255
    buf = data[3] | (data[4] << 8)
    pos = 5
    final = prev = buf & mask
    buf >>= bits
    left = 16 - bits
    if prev > 255:
        raise ValueError("invalid lzw code")
    out = bytearray([final])
    prefix = [0] * 65536
    suffix = [0] * 65536
    mark = 3

    while pos < n:
        flush = False
        if end >= mask and bits < max_bits:  # table full for this width: widen the codes
            flush = True
            new_bits, new_mask = bits + 1, (mask << 1) | 1
        code = None
        if not flush:
            buf += data[pos] << left
            pos += 1
            left += 8
            if left < bits:
                if pos == n:
                    raise ValueError("lzw stream ended prematurely")
                buf += data[pos] << left
                pos += 1
                left += 8
            code = buf & mask
            buf >>= bits
            left -= bits
            if code == 256 and block_mode:  # clear code
                flush = True
                new_bits, new_mask = 9, 0x1FF
                end = 255
        if flush:
            left = 0
            rem = (pos - mark) % bits
            if rem:
                rem = bits - rem
                if rem >= n - pos:
                    break
                pos += rem
            buf = 0
            mark = pos
            bits, mask = new_bits, new_mask
            continue

        temp = code
        stack = bytearray()
        if code > end:  # KwKwK case: the code is the entry about to be created
            if code != end + 1 or prev > end:
                raise ValueError("invalid lzw code")
            stack.append(final)
            code = prev
        while code >= 256:
            stack.append(suffix[code])
            code = prefix[code]
        stack.append(code)
        final = code
        if end < mask:
            end += 1
            prefix[end] = prev
            suffix[end] = final
        prev = temp
        stack.reverse()
        out += stack
    return bytes(out)


def _decompress_z(path_z: str) -> bytes:
    with open(path_z, "rb") as handle:
        raw = handle.read()
    try:
        return unlzw(raw)
    except ValueError:
        gzip = shutil.which("gzip")
        if gzip is None:
            raise
        return subprocess.run([gzip, "-dc", path_z], check=True, capture_output=True).stdout


def _fetch(url: str, target: str) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=120) as response, open(target + ".part", "wb") as handle:
        shutil.copyfileobj(response, handle)
    os.replace(target + ".part", target)


def download_pendigits(root: str, base_url: str = UCI_BASE_URL, force: bool = False) -> None:
    """Fetch the four UCI files into ``root`` and decompress the two ``.Z`` archives.

    The individual files are tried first; if that fails the zip archive of the UCI data
    set page (which contains the same four files) is used instead.
    """
    os.makedirs(root, exist_ok=True)
    archives = [name + ".Z" for name in ORIG_FILES.values()]
    plain = list(RESAMPLED_FILES.values())
    missing = [n for n in archives + plain if force or not os.path.exists(os.path.join(root, n))]
    if missing:
        try:
            for name in missing:
                _fetch(base_url + name, os.path.join(root, name))
        except Exception as exc:  # e.g. the legacy per-file URLs are gone
            print(f"download from {base_url} failed ({exc}); falling back to {UCI_ZIP_URL}", flush=True)
            bundle = os.path.join(root, "pendigits_uci.zip")
            _fetch(UCI_ZIP_URL, bundle)
            with zipfile.ZipFile(bundle) as zf:
                for member in zf.namelist():
                    if os.path.basename(member) in archives + plain:
                        with zf.open(member) as src, open(os.path.join(root, os.path.basename(member)), "wb") as dst:
                            shutil.copyfileobj(src, dst)
    for name in ORIG_FILES.values():
        target = os.path.join(root, name)
        if force or not os.path.exists(target):
            with open(target, "wb") as handle:
                handle.write(_decompress_z(target + ".Z"))


# --------------------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------------------
def parse_original(text: str) -> Tuple[List[np.ndarray], np.ndarray]:
    """Parse the UNIPEN-style ``pendigits-orig`` file.

    Every digit starts with ``.SEGMENT DIGIT ... "<label>"`` and ``.COMMENT <label> ...``
    lines, followed by the pen strokes (``.PEN_DOWN`` / ``x y`` lines / ``.PEN_UP``).  As in
    the authors' loader, all strokes of a digit are concatenated into one path.
    Returns the raw integer trajectories ``[(L_i, 2)]`` and the labels ``(n,)``.
    """
    paths: List[np.ndarray] = []
    labels: List[int] = []
    points: List[Tuple[float, float]] = []
    label = None
    started = False

    def flush() -> None:
        nonlocal points, label
        if started and points:
            if label is None:
                raise ValueError("digit without a label")
            paths.append(np.asarray(points, dtype=np.float64))
            labels.append(label)
        points, label = [], None

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(".SEGMENT"):
            flush()
            started = True
            match = re.search(r'"\s*(\d)\s*"', s)
            label = int(match.group(1)) if match else None
        elif s.startswith(".COMMENT"):
            tokens = s.split()
            if len(tokens) > 1 and tokens[1].isdigit():
                if started and points:  # file without .SEGMENT separators
                    flush()
                started = True
                label = int(tokens[1])
        elif s.startswith("."):
            continue
        elif started:
            tokens = s.split()
            if len(tokens) == 2:
                try:
                    points.append((float(tokens[0]), float(tokens[1])))
                except ValueError:
                    pass
    flush()
    return paths, np.asarray(labels, dtype=np.int64)


def normalize_path(path: np.ndarray) -> np.ndarray:
    """Centre a trajectory and scale it into ``[-1, 1]^2`` keeping the aspect ratio.

    Same normalisation as the authors' ``GetSeqPenDigit``: subtract the mid-range of each
    coordinate and multiply by ``2 / max(range_x, range_y)``.
    """
    lo, hi = path.min(axis=0), path.max(axis=0)
    extent = float((hi - lo).max())
    scale = 2.0 / extent if extent > 0 else 1.0
    return (path - (hi + lo) / 2.0) * scale


def load_original(root: str, split: str) -> Tuple[List[np.ndarray], np.ndarray]:
    """Normalised variable-length pen trajectories ``[(L_i, 2)]`` and labels of a split."""
    with open(os.path.join(root, ORIG_FILES[split]), "r", encoding="latin-1") as handle:
        raw_paths, labels = parse_original(handle.read())
    return [normalize_path(p) for p in raw_paths], labels


def load_resampled(root: str, split: str) -> Tuple[np.ndarray, np.ndarray]:
    """UCI 8-point version: ``(n, 8, 2)`` trajectories (normalised as above) and labels."""
    table = np.loadtxt(os.path.join(root, RESAMPLED_FILES[split]), delimiter=",")
    points = table[:, :16].reshape(-1, 8, 2).astype(np.float64)
    labels = table[:, 16].astype(np.int64)
    return np.stack([normalize_path(p) for p in points]), labels


# --------------------------------------------------------------------------------------
# perturbations used in the robustness study
# --------------------------------------------------------------------------------------
def drop_random_points(paths: List[np.ndarray], rate: float, rng: np.random.Generator) -> List[np.ndarray]:
    """Missing data: randomly throw away ``int(rate * L)`` points of every trajectory."""
    out = []
    for path in paths:
        n_drop = int(len(path) * rate)
        keep = np.ones(len(path), dtype=bool)
        if n_drop:
            keep[rng.choice(len(path), size=n_drop, replace=False)] = False
        out.append(path[keep])
    return out


def pad_paths(paths: List[np.ndarray], max_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-pad raw trajectories to ``(n, max_len, 2)`` (input of the ``RNN_0`` baseline)."""
    out = np.zeros((len(paths), max_len, paths[0].shape[1]), dtype=np.float32)
    lengths = np.zeros(len(paths), dtype=np.int64)
    for i, path in enumerate(paths):
        n = min(len(path), max_len)
        out[i, :n] = path[:n]
        lengths[i] = n
    return out, lengths
