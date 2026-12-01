"""What changes along the session identifiers of Chalearn 2013?

    python -I scripts/diagnostics/chalearn_sessions.py <train folder> <validation folder> <output .npz>

Per recording session: which hand moves more, the distance to the camera, the body height and a
body signature (median bone lengths), for the labelled training recordings and for the
unlabelled validation recordings.  ``chalearn_body_signatures.py`` compares the signatures.
"""
import os
import sys

import numpy as np
from scipy.io import loadmat

BONES = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (5, 6), (2, 8), (8, 9), (9, 10), (0, 12), (12, 13), (13, 14), (0, 16), (16, 17), (17, 18)]
HAND_LEFT, HAND_RIGHT, HIP_CENTRE, HEAD, FOOT_LEFT = 7, 11, 0, 3, 15


def describe(folder: str) -> np.ndarray:
    rows = []
    for file in sorted(f for f in os.listdir(folder) if f.endswith("_data.mat")):
        video = loadmat(os.path.join(folder, file), squeeze_me=True, struct_as_record=False)["Video"]
        frames = np.atleast_1d(video.Frames)
        world = np.zeros((len(frames), 20, 3))
        for i, frame in enumerate(frames):
            w = np.asarray(frame.Skeleton.WorldPosition, dtype=float)
            if w.shape == (20, 3):
                world[i] = w
        tracked = np.abs(world).sum(axis=(1, 2)) > 0
        if not tracked.any():                                    # a session without any tracked skeleton
            rows.append((int(file[6:11]), *([np.nan] * 24)))
            continue
        ok = tracked[1:] & tracked[:-1]
        step = np.linalg.norm(np.diff(world, axis=0), axis=2)[ok]                    # (frames, joints)
        left, right = float(step[:, HAND_LEFT].sum()), float(step[:, HAND_RIGHT].sum())   # path lengths of the hands
        w = world[tracked]
        bones = np.array([np.median(np.linalg.norm(w[:, a] - w[:, b], axis=1)) for a, b in BONES])
        # where the hands are held on average, relative to the hip centre (x: left/right of the body)
        rest = np.median(w[:, [HAND_LEFT, HAND_RIGHT]] - w[:, [HIP_CENTRE]], axis=0)
        rows.append((int(file[6:11]), left / (left + right + 1e-12), float(np.median(w[:, HIP_CENTRE, 2])),
                     float(np.median(w[:, HEAD, 1] - w[:, FOOT_LEFT, 1])), *bones, *rest.reshape(-1)))
    return np.array(rows)


def main() -> None:
    np.set_printoptions(precision=2, suppress=True, linewidth=170)
    train, val = describe(sys.argv[1]), describe(sys.argv[2])
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[3])), exist_ok=True)
    np.savez_compressed(sys.argv[3], train=train, val=val)
    print("columns: id, share of hand motion done by the LEFT hand, distance to camera (m), head-to-foot height (m), "
          "15 bone lengths, rest position of both hands")
    for name, rows in (("train", train), ("val", val)):
        untracked = int(np.isnan(rows[:, 1]).sum())
        print(f"== {name}: {len(rows)} sessions ({untracked} without a tracked skeleton)")
        for block in np.array_split(np.arange(len(rows)), min(len(rows), 9 if name == "train" else 6)):
            part = rows[block]
            part = part[~np.isnan(part[:, 1])]
            if not len(part):
                continue
            print(f"   ids {int(rows[block][0, 0]):4d}-{int(rows[block][-1, 0]):4d}: left-hand share mean {part[:, 1].mean():.2f} "
                  f"(sessions mostly left-handed: {int((part[:, 1] > 0.6).sum())}, mostly right-handed: "
                  f"{int((part[:, 1] < 0.4).sum())}, both: {int(((part[:, 1] >= 0.4) & (part[:, 1] <= 0.6)).sum())}) | "
                  f"distance {part[:, 2].mean():.2f} m | height {part[:, 3].mean():.2f} m")


if __name__ == "__main__":
    main()
