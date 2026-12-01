"""Does another skeleton normalisation make RNN_0 generalise to new people on Chalearn 2013?

    python -I scripts/diagnostics/chalearn_normalisation_checks.py <gestures .npz of chalearn_labels.py> [epochs] \
        [<validation gestures .npz>]

Split: the last third of the training sessions held out (hold-out mode ``last``) or, with the
gestures of the validation set as third argument, all training sessions against the validation
set (the protocol of the paper).  The variants are derived from the clips as pre-processed by the
project; these are affine maps of the raw coordinates, so re-centring and re-scaling them is exact.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import describe, fit_rnn0  # noqa: E402

UPPER = list(range(12))  # hip centre, spine, shoulder centre, head, both arms
SWAP_LEFT_RIGHT = [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 16, 17, 18, 19, 12, 13, 14, 15]


def max_abs(c):
    c = c - c.reshape(len(c), -1, 3).mean(axis=1)[:, None, None, :]
    return c / np.abs(c).reshape(len(c), -1).max(axis=1)[:, None, None, None]


def body_relative(c):
    c = c - c[:, :, :1, :]                                               # hip centre of every frame at the origin
    spine = np.median(np.linalg.norm(c[:, :, 2, :], axis=2), axis=1)     # hip centre -> shoulder centre
    return c / spine[:, None, None, None]


def mirror_left_handed(c):
    left = np.linalg.norm(np.diff(c[:, :, 7, :], axis=1), axis=2).sum(axis=1)
    right = np.linalg.norm(np.diff(c[:, :, 11, :], axis=1), axis=2).sum(axis=1)
    out = c.copy()
    flip = left > right
    out[flip, :, :, 0] *= -1
    out[flip] = out[flip][:, :, SWAP_LEFT_RIGHT, :]
    return out, flip.mean()


def main() -> None:
    data = np.load(sys.argv[1])
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    x, y, session = data["x"].astype(np.float64), data["y"], data["session"]
    if len(sys.argv) > 3:
        val = np.load(sys.argv[3])
        tr = np.arange(len(y) + len(val["y"])) < len(y)
        x, y = np.concatenate([x, val["x"].astype(np.float64)]), np.concatenate([y, val["y"]])
        te = ~tr
        print(f"all training sessions / validation set; {epochs} epochs")
    else:
        n = int(data["n_sessions"])
        cut = n - round(n / 3)
        tr, te = session < cut, session >= cut
        print(f"last third of the sessions held out; {epochs} epochs")

    def run(name, clips):
        fit, _, _ = fit_rnn0(clips[tr], y[tr], clips[te], y[te], epochs)
        print(f"{name}: {describe(fit)}", flush=True)

    run("V0  as in the project: 20 joints, centred on the mean joint position, max-abs scaling", x)
    run("V1  upper body only (12 joints), same centring and scaling", max_abs(x[:, :, UPPER, :]))
    run("V2  upper body, hip-centred in every frame, unit spine length", body_relative(x)[:, :, UPPER, :])
    mirrored, share = mirror_left_handed(body_relative(x))
    run(f"V3  V2 + clips where the left hand moves more are mirrored ({share:.0%} of the clips)", mirrored[:, :, UPPER, :])
    run("V4  20 joints, hip-centred in every frame, unit spine length", body_relative(x))


if __name__ == "__main__":
    main()
