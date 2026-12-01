"""Test accuracy of RNN_0 per held-out session (hold-out mode ``last``), next to properties of
the sessions: is the low accuracy caused by a few broken sessions, by left-handed people or by
the kind of labels?

    python -I scripts/diagnostics/chalearn_per_session.py <gestures .npz of chalearn_labels.py> \
        <session stats .npz of chalearn_sessions.py> [epochs]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import N_CLASSES, fit_rnn0  # noqa: E402


def mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else float("nan")


def main() -> None:
    data, stats = np.load(sys.argv[1]), np.load(sys.argv[2])["train"]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    x, y, session = data["x"], data["y"], data["session"]
    regular, ids = data["session_regular"], data["session_id"]
    n = int(data["n_sessions"])
    left = stats[:, 1]
    cut = n - round(n / 3)
    tr, te = session < cut, session >= cut
    _, model, test = fit_rnn0(x[tr], y[tr], x[te], y[te], epochs, eval_every=epochs)
    model.eval()
    with torch.no_grad():
        pred = model(test["x"]).argmax(dim=1).numpy()
        pred_mirror = model(test["x"] * torch.tensor([-1.0, 1.0, 1.0])).argmax(dim=1).numpy()  # x -> -x: left and right swapped
    correct, correct_mirror = pred == y[te], pred_mirror == y[te]
    print(f"{epochs} epochs; test accuracy {correct.mean():.3f}; with the test clips mirrored left-right {correct_mirror.mean():.3f}")
    sess_te = session[te]
    acc = np.array([correct[sess_te == s].mean() for s in range(cut, n)])
    acc_m = np.array([correct_mirror[sess_te == s].mean() for s in range(cut, n)])
    print("per-session accuracy: min, quartiles, max", np.round(np.percentile(acc, [0, 25, 50, 75, 100]), 2).tolist())
    print("sessions with accuracy < 0.25: %d, 0.25-0.75: %d, > 0.75: %d (of %d)" % (
        (acc < 0.25).sum(), ((acc >= 0.25) & (acc <= 0.75)).sum(), (acc > 0.75).sum(), len(acc)))
    lt, rg = left[cut:] > 0.6, regular[cut:] >= 0.8
    print(f"mostly left-handed test sessions: {lt.sum()}, accuracy {mean(acc[lt]):.3f} (mirrored {mean(acc_m[lt]):.3f}); "
          f"the others: {(~lt).sum()}, accuracy {mean(acc[~lt]):.3f} (mirrored {mean(acc_m[~lt]):.3f})")
    print(f"slot-like labels: {rg.sum()} sessions, accuracy {mean(acc[rg]):.3f}; "
          f"other labels: {(~rg).sum()} sessions, accuracy {mean(acc[~rg]):.3f}")
    print("left-hand share in the training part: mostly left %d, mostly right %d, both %d" % (
        (left[:cut] > 0.6).sum(), (left[:cut] < 0.4).sum(), ((left[:cut] >= 0.4) & (left[:cut] <= 0.6)).sum()))
    print("id, accuracy, mirrored accuracy, left-hand share, slot-like share, distance (m), height (m)  (every 5th test session):")
    for s in range(cut, n, 5):
        print(f"   {ids[s]:4d}  {acc[s - cut]:.2f}  {acc_m[s - cut]:.2f}  {left[s]:.2f}  {regular[s]:.2f}  {stats[s, 2]:.2f}  {stats[s, 3]:.2f}")
    conf = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for t, p in zip(y[te], pred):
        conf[t, p] += 1
    totals = conf.sum(axis=1)
    per_class = np.where(totals > 0, conf.diagonal() / np.maximum(totals, 1), np.nan)   # nan: class absent from the test part
    print("per-class accuracy:", np.round(per_class, 2).tolist())


if __name__ == "__main__":
    main()
