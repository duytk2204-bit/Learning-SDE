"""Chalearn 2013 multi-modal gesture data set (Section 5.3, Appendix D.3).

20 Italian gestures performed by 27 subjects, recorded with a Kinect; only the skeleton
stream (20 joints, 3D world coordinates) is used.

Raw data layout
---------------
The challenge distributes one archive ``SampleXXXXX.zip`` per recording session.  Each
archive contains ``SampleXXXXX_data.mat`` with a MATLAB structure ``Video``:

* ``Video.NumFrames``, ``Video.FrameRate``, ``Video.MaxDepth``;
* ``Video.Frames(i).Skeleton.WorldPosition``: ``20 x 3`` joint coordinates of frame ``i``
  (also ``WorldRotation``, ``PixelPosition``, ``JointType``);
* ``Video.Labels(j).Name / .Begin / .End``: gesture name and its first / last frame (1-based).

Every labelled gesture ``[Begin, End]`` becomes one sample, pre-processed as described in
Appendix D.3 (central joint removed, normalised, re-sampled to 39 frames).  Following the
skeleton-based literature compared against in Table 4, models are trained on the training
set and evaluated on the validation set (the paper's Table 5 also refers to "the
validation set").

Labels of the validation set
----------------------------
The validation sessions are distributed with an empty ``Video.Labels``.  After the challenge
the organisers published their labels as an archive ``labels.tar.gz`` with one text file
``SampleXXXXX.txt`` per session, one line ``Name;Begin;End`` per gesture (the three fields
of ``Video.Labels``), see :func:`read_label_file`.
"""
from __future__ import annotations

import glob
import io
import os
import zipfile
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .skeleton import preprocess_clip

N_JOINTS = 20
N_FRAMES = 39
GESTURES = [
    "vattene", "vieniqui", "perfetto", "furbo", "cheduepalle", "chevuoi", "daccordo",
    "seipazzo", "combinato", "freganiente", "ok", "cosatifarei", "basta", "prendere",
    "noncenepiu", "fame", "tantotempo", "buonissimo", "messidaccordo", "sonostufo",
]
_LABEL_INDEX: Dict[str, int] = {name: i for i, name in enumerate(GESTURES)}


def _get(obj, name: str):
    """Case-insensitive attribute access on a ``scipy.io`` mat-struct."""
    for field in getattr(obj, "_fieldnames", []):
        if field.lower() == name.lower():
            return getattr(obj, field)
    raise KeyError(f"field {name!r} not found (available: {getattr(obj, '_fieldnames', None)})")


def read_label_file(path: str) -> List[Tuple[str, int, int]]:
    """Gesture labels of one session from a ``SampleXXXXX.txt`` file of the organisers.

    One line ``Name;Begin;End`` per gesture: its name and its first / last frame (1-based),
    i.e. the fields of ``Video.Labels``.  Returns ``[(name, begin, end)]``.
    """
    labels = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = [part.strip() for part in line.split(";")]
            if len(parts) < 3 or not parts[0]:
                continue  # empty line
            labels.append((parts[0], int(parts[1]), int(parts[2])))
    return labels


def read_sample_mat(source, labels: Optional[List[Tuple[str, int, int]]] = None) -> List[Tuple[int, np.ndarray]]:
    """Extract the labelled gestures of one ``*_data.mat`` file.

    ``source`` is a path or a binary file object.  ``labels`` (``[(name, begin, end)]``, see
    :func:`read_label_file`) replaces ``Video.Labels`` for sessions distributed without
    labels.  Returns ``[(label, skeleton)]`` where ``skeleton`` is the raw ``(T, 20, 3)``
    world-position clip of the gesture.
    """
    from scipy.io import loadmat  # imported lazily: only needed for data preparation

    mat = loadmat(source, squeeze_me=True, struct_as_record=False)
    video = mat["Video"]
    frames = np.atleast_1d(_get(video, "Frames"))
    if labels is None:
        try:
            structs = np.atleast_1d(_get(video, "Labels"))
        except KeyError:
            return []
        labels = [(str(_get(s, "Name")), int(_get(s, "Begin")), int(_get(s, "End")))
                  for s in structs if hasattr(s, "_fieldnames")]
    positions = np.zeros((len(frames), N_JOINTS, 3), dtype=np.float64)
    for i, frame in enumerate(frames):
        world = np.asarray(_get(_get(frame, "Skeleton"), "WorldPosition"), dtype=np.float64)
        if world.shape == (N_JOINTS, 3):
            positions[i] = world
    tracked = np.abs(positions).sum(axis=(1, 2)) > 0  # untracked skeletons are all zeros
    gestures = []
    for name, begin, end in labels:
        name = name.strip().lower()
        if name not in _LABEL_INDEX:
            continue
        idx = np.arange(max(begin - 1, 0), min(end, len(frames)))
        idx = idx[tracked[idx]]
        if len(idx) >= 2:
            gestures.append((_LABEL_INDEX[name], positions[idx]))
    return gestures


def sample_id(path: str) -> str:
    """``SampleXXXXX`` of a ``SampleXXXXX_data.mat`` file or a ``SampleXXXXX.zip`` archive."""
    name = os.path.basename(path)
    return name[: -len("_data.mat")] if name.endswith("_data.mat") else os.path.splitext(name)[0]


def iter_sample_files(root: str) -> Iterable[Tuple[str, Optional[str]]]:
    """Yield ``(path, member)`` for every sample under ``root`` (searched recursively).

    Either extracted ``*_data.mat`` files (``member is None``) or ``Sample*.zip`` archives
    (``member`` is the name of the ``*_data.mat`` entry inside the archive).
    """
    mats = sorted(glob.glob(os.path.join(root, "**", "*_data.mat"), recursive=True))
    seen = {sample_id(m) for m in mats}
    for mat in mats:
        yield mat, None
    for archive in sorted(glob.glob(os.path.join(root, "**", "Sample*.zip"), recursive=True)):
        if sample_id(archive) in seen:
            continue
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.namelist() if m.endswith("_data.mat")]
        if members:
            yield archive, members[0]


def build_split(
    root: str, n_frames: int = N_FRAMES, normalize: str = "max_abs", verbose: bool = True,
    files: Optional[List[Tuple[str, Optional[str]]]] = None, labels_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gesture clips of all samples under ``root``: ``x (n, n_frames, 20, 3)``, ``y (n,)``.

    ``files`` restricts the split to some of the entries of :func:`iter_sample_files`.
    ``labels_dir`` holds one label file ``SampleXXXXX.txt`` per session (:func:`read_label_file`)
    for sessions distributed without labels; every session of the split needs one.
    """
    clips, labels = [], []
    n_files = 0
    for path, member in iter_sample_files(root) if files is None else files:
        n_files += 1
        session_labels = None
        if labels_dir is not None:
            label_file = os.path.join(labels_dir, sample_id(path) + ".txt")
            if not os.path.isfile(label_file):
                raise FileNotFoundError(f"no label file {label_file!r} for {path!r}")
            session_labels = read_label_file(label_file)
        if member is None:
            gestures = read_sample_mat(path, session_labels)
        else:
            with zipfile.ZipFile(path) as zf:
                gestures = read_sample_mat(io.BytesIO(zf.read(member)), session_labels)
        for label, skeleton in gestures:
            clips.append(preprocess_clip(skeleton, n_frames, normalize))
            labels.append(label)
        if verbose and n_files % 50 == 0:
            print(f"  [{root}] {n_files} sessions, {len(clips)} gestures", flush=True)
    if not clips:
        raise FileNotFoundError(f"no labelled Chalearn 2013 samples found under {root!r}")
    if verbose:
        print(f"  [{root}] done: {n_files} sessions, {len(clips)} gestures", flush=True)
    return np.stack(clips).astype(np.float32), np.asarray(labels, dtype=np.int64)


HOLDOUT_MODES = ("last", "interleaved")


def holdout_sessions(files: List, fraction: float, mode: str = "last") -> Tuple[List, List]:
    """Split a sorted list of recording sessions into a training and a held-out part.

    The sessions of the challenge are numbered person by person (about twenty consecutive
    sessions each), so the two modes test different things:

    * ``"last"``: the last ``fraction`` of the sessions is held out -- people the model has
      not seen during training;
    * ``"interleaved"``: every ``round(1 / fraction)``-th session is held out -- other
      recordings of the people seen in training.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("the held-out fraction must be in (0, 1)")
    if mode == "last":
        n_test = max(1, int(round(len(files) * fraction)))
        if n_test >= len(files):
            raise ValueError(f"cannot hold out {n_test} of {len(files)} sessions")
        return files[: len(files) - n_test], files[len(files) - n_test:]
    if mode == "interleaved":
        period = max(2, int(round(1.0 / fraction)))
        test = [f for i, f in enumerate(files) if i % period == period - 1]
        if not test:
            raise ValueError(f"cannot hold out every {period}-th of {len(files)} sessions")
        return [f for i, f in enumerate(files) if i % period != period - 1], test
    raise ValueError(f"unknown hold-out mode {mode!r}")


def prepare_chalearn2013(
    train_root: str, val_root: Optional[str], out_file: str, n_frames: int = N_FRAMES, normalize: str = "max_abs",
    holdout_fraction: Optional[float] = None, holdout_mode: str = "last", val_labels: Optional[str] = None,
) -> None:
    """Build the pre-processed training / test arrays and store them in one ``.npz``.

    The paper tests on the validation set of the challenge: the sessions under ``val_root``.
    The validation recordings that are still distributed (Kaggle) carry no gesture labels;
    ``val_labels`` is the folder of the label files that the organisers published for them
    (``SampleXXXXX.txt``, see :func:`read_label_file`).  Without labelled validation data,
    ``holdout_fraction`` (e.g. 1/3) holds out recording sessions of the labelled training set
    as the test set, see :func:`holdout_sessions` for the two ways of choosing them; no session
    contributes to both parts.  The ``protocol`` entry of the file records what was used.
    """
    if holdout_fraction is None:
        if not val_root:
            raise ValueError("give a folder of labelled validation sessions or a held-out fraction")
        x_train, y_train = build_split(train_root, n_frames, normalize)
        x_test, y_test = build_split(val_root, n_frames, normalize, labels_dir=val_labels)
        protocol = "official: training set / validation set"
        if val_labels:
            protocol += " (validation labels from the label files of the organisers)"
    else:
        if val_labels:
            raise ValueError("label files of the validation set cannot be combined with a held-out fraction")
        train_files, test_files = holdout_sessions(list(iter_sample_files(train_root)), holdout_fraction, holdout_mode)
        x_train, y_train = build_split(train_root, n_frames, normalize, files=train_files)
        x_test, y_test = build_split(train_root, n_frames, normalize, files=test_files)
        if holdout_mode == "last":
            protocol = (f"held-out: first {len(train_files)} labelled training sessions for training, "
                        f"last {len(test_files)} for testing")
        else:
            protocol = (f"held-out ({holdout_mode}): {len(train_files)} labelled training sessions for training, "
                        f"{len(test_files)} sessions spread over the whole range for testing")
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    np.savez_compressed(out_file, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test, protocol=protocol)
    print(f"saved {out_file}: train {x_train.shape}, test {x_test.shape}  [{protocol}]")
    for name, y in (("train", y_train), ("test", y_test)):
        counts = np.bincount(y, minlength=len(GESTURES))
        print(f"  {name}: gestures per class min {counts.min()}, max {counts.max()}")


def load_chalearn2013(path: str):
    """Load the arrays written by :func:`prepare_chalearn2013`."""
    with np.load(path) as data:
        return data["x_train"], data["y_train"], data["x_test"], data["y_test"]
