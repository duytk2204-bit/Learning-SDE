"""Accuracy of the baseline RNN_0 on Chalearn 2013 sessions of people it has not seen, as a
function of how many training sessions (i.e. how many people) it is given.

    python -I scripts/diagnostics/chalearn_learning_curve.py <gestures .npz of chalearn_labels.py> [epochs at the full size]

A  the test sessions are the last third, the training sessions the first k sessions;
B  the test sessions are the first third, the training sessions the last k sessions.

The number of epochs grows as the training set shrinks, so that every run makes about the same
number of gradient steps.
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import describe, fit_rnn0  # noqa: E402


def main() -> None:
    data = np.load(sys.argv[1])
    base_epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    x, y, session = data["x"], data["y"], data["session"]
    n_sessions = int(data["n_sessions"])
    torch.set_num_threads(8)

    def run(name, train_sessions, test_sessions, full_size):
        tr, te = np.isin(session, train_sessions), np.isin(session, test_sessions)
        epochs = int(round(base_epochs * full_size / len(train_sessions)))
        start = time.time()
        fit, _, _ = fit_rnn0(x[tr], y[tr], x[te], y[te], epochs, eval_every=max(1, epochs // 4))
        print(f"{name}: {len(train_sessions)} training sessions ({int(tr.sum())} gestures, {epochs} epochs) / "
              f"{len(test_sessions)} test sessions ({int(te.sum())} gestures) -> {describe(fit)}  [{time.time() - start:.0f}s]",
              flush=True)

    sessions = np.arange(n_sessions)
    third = round(n_sessions / 3)
    cut = n_sessions - third
    sizes = sorted({max(1, int(cut * share + 0.5)) for share in (1 / 8, 1 / 4, 1 / 2, 3 / 4, 1)})  # 33 ... 262 of 393
    print(f"{n_sessions} sessions; test = last {third} sessions, training = the first k sessions", flush=True)
    for k in sizes:
        run(f"A  first {k:3d}", sessions[:k], sessions[cut:], cut)
    print(f"test = first {third} sessions, training = the last k sessions", flush=True)
    for k in sizes:
        run(f"B  last {k:3d}", sessions[n_sessions - k:], sessions[:third], cut)


if __name__ == "__main__":
    main()
