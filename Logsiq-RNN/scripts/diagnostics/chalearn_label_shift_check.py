"""Does the accuracy on the Chalearn 2013 validation set depend on where exactly its labels cut
the gestures out of the recordings?

    python -I scripts/diagnostics/chalearn_label_shift_check.py <training gestures .npz of chalearn_labels.py> \
        <folder with the validation *_data.mat> <folder with their label files> [epochs]

The labels of the training set are coarser than those of the validation set (many are equal time
slots, see chalearn_labels.py) and start a few frames late (chalearn_label_alignment.py).  RNN_0
is trained once on all training sessions; the validation gestures are then cut out again with
every label moved by some frames, or widened / narrowed on both sides, and classified.  If the
two label styles were the reason for the low accuracy, some shift or width would do clearly
better than the labels as published.
"""
import os
import sys

import numpy as np
import torch
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import describe, fit_rnn0  # noqa: E402
from logsig_rnn.data.chalearn2013 import GESTURES, read_label_file  # noqa: E402
from logsig_rnn.data.skeleton import preprocess_clip  # noqa: E402

SHIFTS = (-12, -8, -4, 0, 4, 8, 12)        # frames; positive: later
WIDENINGS = (-8, -4, 0, 4, 8, 12, 20)      # frames added on both sides


def load_sessions(folder: str, labels_dir: str):
    """Skeleton stream, tracked frames and labels of every recording."""
    index = {name: i for i, name in enumerate(GESTURES)}
    sessions = []
    for file in sorted(f for f in os.listdir(folder) if f.endswith("_data.mat")):
        video = loadmat(os.path.join(folder, file), squeeze_me=True, struct_as_record=False)["Video"]
        frames = np.atleast_1d(video.Frames)
        positions = np.zeros((len(frames), 20, 3))
        for i, frame in enumerate(frames):
            world = np.asarray(frame.Skeleton.WorldPosition, dtype=float)
            if world.shape == (20, 3):
                positions[i] = world
        tracked = np.abs(positions).sum(axis=(1, 2)) > 0
        labels = [(index[name.strip().lower()], begin, end)
                  for name, begin, end in read_label_file(os.path.join(labels_dir, file[:11] + ".txt"))
                  if name.strip().lower() in index]
        sessions.append((positions, tracked, labels))
    return sessions


def cut(sessions, shift: int, widen: int):
    """The gestures of all recordings with every label moved by ``shift`` and widened by ``widen``."""
    clips, classes = [], []
    for positions, tracked, labels in sessions:
        for label, begin, end in labels:
            first, last = begin + shift - widen, end + shift + widen       # 1-based, inclusive
            idx = np.arange(max(first - 1, 0), min(last, len(positions)))
            idx = idx[tracked[idx]]
            if len(idx) >= 2:
                clips.append(preprocess_clip(positions[idx], 39, "max_abs"))
                classes.append(label)
    return np.stack(clips).astype(np.float32), np.array(classes)


def accuracy(model, x: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    with torch.no_grad():
        return float((model(torch.from_numpy(x)).argmax(dim=1).numpy() == y).mean())


def main() -> None:
    train = np.load(sys.argv[1])
    sessions = load_sessions(sys.argv[2], sys.argv[3])
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    x_val, y_val = cut(sessions, 0, 0)
    fit, model, _ = fit_rnn0(train["x"], train["y"], x_val, y_val, epochs)
    print(f"RNN_0 trained on all {len(train['y'])} training gestures, {epochs} epochs; "
          f"{len(sessions)} validation recordings, {len(y_val)} gestures -> {describe(fit)}", flush=True)
    print("every validation label moved by (frames; positive: later) -> test accuracy:")
    print("  " + "  ".join(f"{shift:+d}: {accuracy(model, *cut(sessions, shift, 0)):.3f}" for shift in SHIFTS), flush=True)
    print("every validation label widened on both sides by (frames; negative: narrowed) -> test accuracy:")
    print("  " + "  ".join(f"{widen:+d}: {accuracy(model, *cut(sessions, 0, widen)):.3f}" for widen in WIDENINGS), flush=True)


if __name__ == "__main__":
    main()
