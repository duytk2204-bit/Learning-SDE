"""NTU RGB+D 120 skeleton data (Section 5.2, Appendix D.2).

114,480 samples of 120 action classes performed by 106 subjects.  Each sample is a
``SsssCcccPpppRrrrAaaa.skeleton`` text file (setup, camera, performer, replication, action)
with up to several tracked bodies of 25 joints.  The model input is ``(72, 25, 6)``
(Table 7): 72 frames, 25 joints and the 3D coordinates of two bodies ("150 dimensional
data streams").

Evaluation protocols of the NTU RGB+D 120 benchmark [23]:

* cross-subject (X-Subject): 53 training subjects, the other 53 for testing;
* cross-setup (X-Setup): even setup ids for training, odd setup ids for testing.

The paper does not describe the skeleton pre-processing for this data set.  Two
normalisations are provided (see :func:`preprocess_sample`): the one the paper describes for
Chalearn 2013 (subtract the average joint position of the clip, normalise) and the skeleton
normalisation of the NTU RGB+D benchmark itself; in both cases clips are re-sampled to a
fixed number of frames by linear interpolation.
"""
from __future__ import annotations

import glob
import os
import re
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np

from .skeleton import resample_frames

N_JOINTS = 25
N_FRAMES = 72
N_CLASSES = 120
MAX_BODIES = 2

# Training subjects of the cross-subject protocol (Liu et al., NTU RGB+D 120, TPAMI 2019).
XSUB_TRAIN_SUBJECTS = frozenset(
    [1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38, 45, 46, 47, 49, 50,
     52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78, 80, 81, 82, 83, 84, 85, 86, 89, 91, 92, 93, 94, 95,
     97, 98, 100, 103]
)

_NAME_RE = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})")


def parse_name(name: str) -> Dict[str, int]:
    """``S001C002P003R002A013`` -> ``{'setup': 1, 'camera': 2, 'subject': 3, 'replication': 2, 'action': 13}``."""
    match = _NAME_RE.search(name)
    if match is None:
        raise ValueError(f"not an NTU RGB+D sample name: {name!r}")
    setup, camera, subject, replication, action = (int(g) for g in match.groups())
    return dict(setup=setup, camera=camera, subject=subject, replication=replication, action=action)


def read_skeleton_file(path: str) -> Dict[str, np.ndarray]:
    """Parse one ``.skeleton`` file.

    Returns ``{body_id: joints}`` with ``joints`` of shape ``(T, 25, 3)`` (camera-space
    x, y, z in metres); frames in which the body is not tracked are zero.
    """
    with open(path, "r") as handle:
        lines = handle.read().split("\n")
    pos = 0
    n_frames = int(lines[pos])
    pos += 1
    bodies: Dict[str, np.ndarray] = {}
    for frame in range(n_frames):
        n_bodies = int(lines[pos])
        pos += 1
        for _ in range(n_bodies):
            body_id = lines[pos].split()[0]
            pos += 1
            n_joints = int(lines[pos])
            pos += 1
            joints = np.array([lines[pos + j].split()[:3] for j in range(n_joints)], dtype=np.float64)
            pos += n_joints
            if n_joints != N_JOINTS:
                continue
            if body_id not in bodies:
                bodies[body_id] = np.zeros((n_frames, N_JOINTS, 3), dtype=np.float64)
            bodies[body_id][frame] = joints
    return bodies


NORMALIZATIONS = ("max_abs", "body_frame", "none")
# denoising thresholds commonly used for the NTU skeletons
_MIN_TRACK_FRAMES = 11  # shorter tracks are tracker glitches
_SPREAD_RATIO = 0.8  # a frame is "wide" if its x-extent exceeds 0.8 x its y-extent ...
_WIDE_FRAMES = 0.7  # ... and a track is an object (table, chair) if most of its frames are wide


def select_bodies(bodies: Dict[str, np.ndarray], max_bodies: int = MAX_BODIES) -> List[np.ndarray]:
    """Reduce the tracked bodies of a clip to at most ``max_bodies`` actors, main actor first.

    The Kinect tracker reports spurious bodies (furniture, reflections) and sometimes gives
    a new id to the same person.  Following the usual practice for this data set:

    1. tracks that are very short or wider than tall in most frames are discarded as noise
       (the data set FAQ suggests filtering on the X / Y spread of the joints);
    2. the remaining tracks are ranked by motion energy (standard deviation of the joints);
    3. tracks that do not overlap in time are merged into the same actor (id switches).
    """
    tracks = []
    for joints in bodies.values():
        tracked = np.abs(joints).sum(axis=(1, 2)) > 0
        count = int(tracked.sum())
        if count == 0:
            continue
        seen = joints[tracked]
        x_spread = seen[:, :, 0].max(axis=1) - seen[:, :, 0].min(axis=1)
        y_spread = seen[:, :, 1].max(axis=1) - seen[:, :, 1].min(axis=1)
        tracks.append(dict(
            joints=joints, tracked=tracked, count=count,
            wide=float(np.mean(x_spread > _SPREAD_RATIO * y_spread)),
            energy=float(seen.std(axis=0).sum()) if count >= 2 else 0.0,
        ))
    if len(tracks) > 1:
        clean = [t for t in tracks if t["count"] >= _MIN_TRACK_FRAMES and t["wide"] <= _WIDE_FRAMES]
        if clean:  # never discard everything
            tracks = clean
    tracks.sort(key=lambda t: t["energy"], reverse=True)
    actors: List[Dict[str, np.ndarray]] = []
    for track in tracks:
        for actor in actors:
            if not (actor["tracked"] & track["tracked"]).any():  # same person, new tracking id
                actor["joints"][track["tracked"]] = track["joints"][track["tracked"]]
                actor["tracked"] |= track["tracked"]
                break
        else:
            if len(actors) < max_bodies:
                actors.append(dict(joints=track["joints"].copy(), tracked=track["tracked"].copy()))
    return [a["joints"] for a in actors]


def body_frame(joints: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Origin, rotation and scale of the skeleton normalisation of the NTU RGB+D benchmark.

    Shahroudy et al. (CVPR 2016, Section 5.1), also used for NTU RGB+D 120 [23]: the origin
    is the "middle of the spine" joint, the X axis is parallel to the vector from the right
    to the left shoulder, the Y axis points from the "spine base" to the "spine" joint,
    Z = X x Y, and lengths are divided by the distance between "spine base" and "spine".
    ``joints`` is one ``(25, 3)`` frame; a point ``p`` is mapped to ``R (p - origin) / scale``.
    """
    origin = joints[1].copy()  # joint 2: middle of the spine (copied: callers transform in place)
    x_axis = joints[4] - joints[8]  # joint 9 (right shoulder) -> joint 5 (left shoulder)
    spine = joints[20] - joints[0]  # joint 1 (spine base) -> joint 21 (spine)
    scale = float(np.linalg.norm(spine))
    if scale < 1e-6 or np.linalg.norm(x_axis) < 1e-6:
        return origin, np.eye(3), 1.0
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = spine - (spine @ x_axis) * x_axis
    if np.linalg.norm(y_axis) < 1e-6:
        return origin, np.eye(3), scale
    y_axis = y_axis / np.linalg.norm(y_axis)
    rotation = np.stack([x_axis, y_axis, np.cross(x_axis, y_axis)])
    return origin, rotation, scale


def preprocess_sample(bodies: List[np.ndarray], n_frames: int = N_FRAMES, normalize: str = "max_abs") -> np.ndarray:
    """``[(T, 25, 3)] -> (n_frames, 25, 6)``: two bodies stacked on the coordinate axis.

    The clip is restricted to the frames where the main actor is tracked, normalised and
    re-sampled to ``n_frames`` frames by linear interpolation.  A missing second body stays
    all-zero.  Normalisations (the paper does not describe the one used for this data set):

    ``"max_abs"``
        the pre-processing the paper describes for Chalearn 2013: subtract the average
        joint position of the (main actor's) clip, then scale the clip into ``[-1, 1]``;
    ``"body_frame"``
        the skeleton normalisation of the NTU RGB+D benchmark (see :func:`body_frame`),
        computed on the first frame of the main actor and applied to the whole clip and to
        both bodies;
    ``"none"``
        raw camera coordinates.
    """
    if normalize not in NORMALIZATIONS:
        raise ValueError(f"unknown normalisation {normalize!r}")
    main = bodies[0]
    frames = np.abs(main).sum(axis=(1, 2)) > 0
    clip = np.zeros((int(frames.sum()), N_JOINTS, 3 * MAX_BODIES), dtype=np.float64)
    valid = np.zeros(clip.shape[:2] + (MAX_BODIES,), dtype=bool)
    for m, body in enumerate(bodies[:MAX_BODIES]):
        joints = body[frames]
        clip[:, :, 3 * m : 3 * m + 3] = joints
        valid[:, :, m] = np.abs(joints).sum(axis=2) > 0
    if normalize == "max_abs":
        centre = clip[:, :, :3][valid[:, :, 0]].mean(axis=0)
        for m in range(MAX_BODIES):
            clip[:, :, 3 * m : 3 * m + 3][valid[:, :, m]] -= centre
        peak = float(np.abs(clip).max())
        if peak > 0:
            clip /= peak
    elif normalize == "body_frame":
        origin, rotation, scale = body_frame(clip[0, :, :3])
        for m in range(MAX_BODIES):
            block = clip[:, :, 3 * m : 3 * m + 3]
            block[valid[:, :, m]] = (block[valid[:, :, m]] - origin) @ rotation.T / scale
    return resample_frames(clip, n_frames).astype(np.float32)


def _process_file(args: Tuple[str, int, Tuple[str, ...]]) -> Optional[Dict[str, np.ndarray]]:
    path, n_frames, normalizations = args
    try:
        bodies = select_bodies(read_skeleton_file(path))
        if not bodies:
            return None
        return {name: preprocess_sample(bodies, n_frames, name) for name in normalizations}
    except Exception as exc:  # corrupted file: report and skip
        print(f"  skipped {os.path.basename(path)}: {exc}", flush=True)
        return None


def prepare_ntu120(
    raw_dirs: List[str],
    out_dir: str,
    n_frames: int = N_FRAMES,
    normalize="max_abs",
    ignore_file: Optional[str] = None,
    workers: int = 4,
) -> None:
    """Convert all ``.skeleton`` files into ``ntu120_x.npy`` and ``ntu120_meta.npz``.

    ``normalize`` is one normalisation name or a list of names; with a list, the files are
    parsed once and one data set per normalisation is written to ``<out_dir>_<name>``.
    ``ignore_file`` is the official list of samples with missing skeletons
    (``NTU_RGBD120_samples_with_missing_skeletons.txt``); files without any tracked body
    are skipped in any case.
    """
    names = (normalize,) if isinstance(normalize, str) else tuple(normalize)
    out_dirs = {name: out_dir if len(names) == 1 else f"{out_dir}_{name}" for name in names}
    files: List[str] = []
    for raw_dir in raw_dirs:
        files += glob.glob(os.path.join(raw_dir, "**", "*.skeleton"), recursive=True)
    files = sorted(set(files), key=os.path.basename)
    if ignore_file:
        with open(ignore_file) as handle:
            ignored = {line.strip() for line in handle if line.strip()}
        files = [f for f in files if os.path.splitext(os.path.basename(f))[0] not in ignored]
    if not files:
        raise FileNotFoundError(f"no .skeleton files found under {raw_dirs}")
    print(f"processing {len(files)} skeleton files with {workers} workers", flush=True)

    jobs = [(f, n_frames, names) for f in files]
    arrays = {}
    for name, folder in out_dirs.items():
        os.makedirs(folder, exist_ok=True)
        arrays[name] = np.lib.format.open_memmap(
            os.path.join(folder, "ntu120_x.npy"), mode="w+", dtype=np.float32,
            shape=(len(files), n_frames, N_JOINTS, 3 * MAX_BODIES),
        )
    keep = np.zeros(len(files), dtype=bool)

    def store(i: int, sample: Optional[Dict[str, np.ndarray]]) -> None:
        if sample is not None:
            for name in names:
                arrays[name][i] = sample[name]
            keep[i] = True
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, sample in enumerate(pool.map(_process_file, jobs, chunksize=64)):
                store(i, sample)
    else:
        for i, job in enumerate(jobs):
            store(i, _process_file(job))
    meta = [parse_name(os.path.basename(f)) for f in files]
    for name, folder in out_dirs.items():
        arrays[name].flush()
        np.savez(
            os.path.join(folder, "ntu120_meta.npz"),
            names=np.array([os.path.splitext(os.path.basename(f))[0] for f in files]),
            keep=keep,
            normalize=name,
            **{key: np.array([m[key] for m in meta], dtype=np.int64) for key in meta[0]},
        )
        print(f"saved {int(keep.sum())} samples ({int((~keep).sum())} without skeleton) to {folder}")


def split_indices(meta: Dict[str, np.ndarray], protocol: str) -> Tuple[np.ndarray, np.ndarray]:
    """Train / test indices of the ``"xsub"`` or ``"xset"`` protocol."""
    if protocol == "xsub":
        is_train = np.isin(meta["subject"], list(XSUB_TRAIN_SUBJECTS))
    elif protocol == "xset":
        is_train = meta["setup"] % 2 == 0
    else:
        raise ValueError("protocol must be 'xsub' or 'xset'")
    keep = meta["keep"].astype(bool)
    return np.where(keep & is_train)[0], np.where(keep & ~is_train)[0]


def load_ntu120(data_dir: str, protocol: str, mmap: bool = True):
    """Return ``x_train, y_train, x_test, y_test`` for a protocol (labels are 0-based)."""
    x = np.load(os.path.join(data_dir, "ntu120_x.npy"), mmap_mode="r" if mmap else None)
    with np.load(os.path.join(data_dir, "ntu120_meta.npz")) as data:
        meta = {key: data[key] for key in data.files}
    train_idx, test_idx = split_indices(meta, protocol)
    labels = meta["action"] - 1
    return x[train_idx], labels[train_idx], x[test_idx], labels[test_idx]
