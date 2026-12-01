"""RNN_0 trained on Chalearn 2013 training sessions and tested on the validation set (the
protocol of the paper): which training sessions matter, and how much is lost because the people
of the validation set are not in the training set?

    python -I scripts/diagnostics/chalearn_validation_checks.py <training gestures .npz> \
        <validation gestures .npz> [epochs] [checks]

Both files come from ``chalearn_labels.py`` (the validation one read with the label files of the
organisers).  ``checks`` is a string of letters (default ``GHIJK``):

G  all training sessions (the protocol of the paper), also per validation session;
H  the training sessions with precise labels only;
I  the training sessions with slot-like labels only;
J  the first two thirds of the training sessions (the training part of hold-out mode ``last``);
K  all training sessions plus every second validation session, tested on the other validation
   sessions, next to the accuracy of G on these same sessions.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import describe, fit_rnn0  # noqa: E402


def kinds(data):
    """Indices of the sessions with precise and with slot-like labels (see chalearn_labels.py)."""
    regular, back = data["session_regular"], data["session_back_to_back"]
    return np.where((regular <= 0.2) & (back <= 0.2))[0], np.where((regular >= 0.8) | (back >= 0.8))[0]


def predict(model, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(np.asarray(x, dtype=np.float32))).argmax(dim=1).numpy()


def mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else float("nan")


def main() -> None:
    train, val = np.load(sys.argv[1]), np.load(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    which = sys.argv[4] if len(sys.argv) > 4 else "GHIJK"
    x, y, session = train["x"], train["y"], train["session"]
    xv, yv, session_v = val["x"], val["y"], val["session"]
    n, n_val = int(train["n_sessions"]), int(val["n_sessions"])
    precise, slots = kinds(train)
    precise_v, slots_v = kinds(val)
    print(f"training: {n} sessions ({len(precise)} precise, {len(slots)} slot-like), {len(y)} gestures; "
          f"validation: {n_val} sessions ({len(precise_v)} precise, {len(slots_v)} slot-like), {len(yv)} gestures; "
          f"{epochs} epochs")

    def run(name: str, keep: np.ndarray):
        fit, model, _ = fit_rnn0(x[keep], y[keep], xv, yv, epochs)
        print(f"{name}: train {int(keep.sum())} gestures / test {len(yv)} -> {describe(fit)}", flush=True)
        return model

    correct = None
    if "G" in which:
        model = run("G  all training sessions (protocol of the paper)", np.ones(len(y), dtype=bool))
        correct = predict(model, xv) == yv
        mirrored = predict(model, xv * np.array([-1.0, 1.0, 1.0], dtype=np.float32)) == yv  # left and right swapped
        acc = np.array([mean(correct[session_v == s]) for s in range(n_val)])
        acc = acc[np.isfinite(acc)]
        print(f"   test accuracy {correct.mean():.3f}; with the test clips mirrored left-right {mirrored.mean():.3f}")
        print("   per validation session: min, quartiles, max", np.round(np.percentile(acc, [0, 25, 50, 75, 100]), 2).tolist(),
              "; sessions with accuracy < 0.25: %d, > 0.75: %d (of %d)" % ((acc < 0.25).sum(), (acc > 0.75).sum(), len(acc)))
        in_precise = np.isin(session_v, precise_v)
        print(f"   gestures of validation sessions with precise labels: {int(in_precise.sum())}, accuracy {mean(correct[in_precise]):.3f}; "
              f"of the other sessions: {int((~in_precise).sum())}, accuracy {mean(correct[~in_precise]):.3f}", flush=True)
    if "H" in which:
        run("H  training sessions with precise labels only", np.isin(session, precise))
    if "I" in which:
        run("I  training sessions with slot-like labels only", np.isin(session, slots))
    if "J" in which:
        cut = n - round(n / 3)
        run(f"J  first {cut} training sessions (the training part of 'last')", session < cut)
    if "K" in which:
        half = session_v % 2 == 1  # the validation sessions kept for testing
        fit, _, _ = fit_rnn0(np.concatenate([x, xv[~half]]), np.concatenate([y, yv[~half]]), xv[half], yv[half], epochs)
        print(f"K  all training sessions + every second validation session: train {len(y) + int((~half).sum())} gestures / "
              f"test {int(half.sum())} (the other validation sessions) -> {describe(fit)}", flush=True)
        if correct is not None:
            print(f"   G on these same {int(half.sum())} test gestures: test acc {mean(correct[half]):.3f}", flush=True)


if __name__ == "__main__":
    main()
