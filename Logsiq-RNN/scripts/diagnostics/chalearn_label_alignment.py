"""Do the gesture labels of Chalearn 2013 recordings sit on the gestures?

    python -I scripts/diagnostics/chalearn_label_alignment.py <folder with *_data.mat> [<folder with label files>]

The hands move during a gesture and rest between gestures.  The script shifts all labels of a
recording by -40 ... +40 frames and reports, for every shift, how much faster the hands move
inside the shifted labels than outside (ratio of the mean hand speeds, all recordings pooled).
Labels that are aligned with the skeleton stream give the largest ratio at shift 0; a constant
offset between labels and frames (e.g. label files that belong to another version of the
recordings) would move the maximum.  With a second argument the labels are those of the label
files ``SampleXXXXX.txt`` published by the organisers for the validation set.
"""
import os
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: E402,F401  (makes the project importable)
from logsig_rnn.data.chalearn2013 import read_label_file  # noqa: E402

HAND_LEFT, HAND_RIGHT = 7, 11
SHIFTS = list(range(-40, 41, 4))


def main() -> None:
    folder = sys.argv[1]
    labels_dir = sys.argv[2] if len(sys.argv) > 2 else None
    files = sorted(f for f in os.listdir(folder) if f.endswith("_data.mat"))
    inside_sum, inside_n = np.zeros(len(SHIFTS)), np.zeros(len(SHIFTS))
    outside_sum, outside_n = np.zeros(len(SHIFTS)), np.zeros(len(SHIFTS))
    best_per_session, n_used = [], 0
    for file in files:
        video = loadmat(os.path.join(folder, file), squeeze_me=True, struct_as_record=False)["Video"]
        frames = np.atleast_1d(video.Frames)
        positions = np.zeros((len(frames), 20, 3))
        for i, frame in enumerate(frames):
            world = np.asarray(frame.Skeleton.WorldPosition, dtype=float)
            if world.shape == (20, 3):
                positions[i] = world
        tracked = np.abs(positions).sum(axis=(1, 2)) > 0
        if labels_dir is None:
            spans = [(int(lab.Begin), int(lab.End)) for lab in np.atleast_1d(video.Labels) if hasattr(lab, "_fieldnames")]
        else:
            spans = [(begin, end) for _, begin, end in read_label_file(os.path.join(labels_dir, file[:11] + ".txt"))]
        if not spans or tracked.sum() < 2:
            continue
        hands = positions[:, [HAND_LEFT, HAND_RIGHT], :]
        speed = np.linalg.norm(np.diff(hands, axis=0), axis=2).sum(axis=1)   # movement from frame t to t + 1
        valid = tracked[:-1] & tracked[1:]
        labelled = np.zeros(len(frames), dtype=bool)
        for begin, end in spans:
            labelled[max(begin - 1, 0): min(end, len(frames))] = True
        ratios = []
        for k, shift in enumerate(SHIFTS):
            shifted = np.zeros_like(labelled)
            if shift >= 0:
                shifted[shift:] = labelled[: len(labelled) - shift]
            else:
                shifted[:shift] = labelled[-shift:]
            inside, outside = shifted[:-1] & valid, ~shifted[:-1] & valid
            inside_sum[k] += speed[inside].sum()
            inside_n[k] += inside.sum()
            outside_sum[k] += speed[outside].sum()
            outside_n[k] += outside.sum()
            ratios.append(speed[inside].mean() / speed[outside].mean() if inside.any() and outside.any() and speed[outside].mean() > 0
                          else np.nan)
        if np.isfinite(ratios).any():
            best_per_session.append(SHIFTS[int(np.nanargmax(ratios))])
        n_used += 1
    ratio = (inside_sum / np.maximum(inside_n, 1)) / (outside_sum / np.maximum(outside_n, 1))
    print(f"{n_used} recordings with labels; share of frames inside a label: {inside_n[SHIFTS.index(0)] / (inside_n[SHIFTS.index(0)] + outside_n[SHIFTS.index(0)]):.1%}")
    print("shift of the labels (frames) -> mean hand speed inside the labels / outside:")
    print("  " + "  ".join(f"{shift:+d}: {value:.2f}" for shift, value in zip(SHIFTS, ratio)))
    print(f"largest ratio at shift {SHIFTS[int(np.argmax(ratio))]:+d} frames ({ratio.max():.2f}); at shift 0: {ratio[SHIFTS.index(0)]:.2f}")
    best = np.array(best_per_session)
    print(f"best shift per recording: median {np.median(best):+.0f}, quartiles {np.percentile(best, 25):+.0f} / {np.percentile(best, 75):+.0f}; "
          f"recordings whose best shift is within 8 frames of 0: {(np.abs(best) <= 8).mean():.0%}")


if __name__ == "__main__":
    main()
