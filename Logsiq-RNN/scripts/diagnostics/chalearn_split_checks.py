"""How does the test accuracy of the baseline RNN_0 depend on which Chalearn 2013 training
sessions are held out?

    python -I scripts/diagnostics/chalearn_split_checks.py <gestures .npz of chalearn_labels.py> [epochs] [checks]

``checks`` is a string of letters (default ``ABCDEF``):

A  the last third of the sessions held out (hold-out mode ``last`` of ``prepare_data.py``);
B  sessions with precise labels only, the last third of them held out;
C  trained on the first two thirds of the precise sessions, tested on the slot-like sessions;
D  slot-like sessions only, the last third of them held out;
E  every third session held out (hold-out mode ``interleaved``);
F  a random third of the gestures held out (gestures of one session on both sides).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import describe, fit_rnn0  # noqa: E402


def main() -> None:
    data = np.load(sys.argv[1])
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    which = sys.argv[3] if len(sys.argv) > 3 else "ABCDEF"
    x, y, session = data["x"], data["y"], data["session"]
    regular, back = data["session_regular"], data["session_back_to_back"]
    n_sessions = int(data["n_sessions"])
    precise = np.where((regular <= 0.2) & (back <= 0.2))[0]      # irregular label lengths, pauses between gestures
    slots = np.where((regular >= 0.8) | (back >= 0.8))[0]        # labels that look like equal time slots
    print(f"sessions: {n_sessions}, precise {len(precise)}, slot-like {len(slots)}, other {n_sessions - len(precise) - len(slots)}")
    print(f"gestures: precise {np.isin(session, precise).sum()}, slot-like {np.isin(session, slots).sum()}; {epochs} epochs")

    def run(name, train_groups, test_groups, groups=session):
        tr, te = np.isin(groups, train_groups), np.isin(groups, test_groups)
        fit, _, _ = fit_rnn0(x[tr], y[tr], x[te], y[te], epochs)
        print(f"{name}: train {int(tr.sum())} gestures / test {int(te.sum())} -> {describe(fit)}", flush=True)

    all_sessions = np.arange(n_sessions)
    cut = n_sessions - round(n_sessions / 3)
    if "A" in which:
        run("A  all sessions, last third held out", all_sessions[:cut], all_sessions[cut:])
    cut_p = len(precise) - round(len(precise) / 3)
    if "B" in which:
        run("B  precise sessions only, last third of them held out", precise[:cut_p], precise[cut_p:])
    if "C" in which:
        run("C  train on the first two thirds of the precise sessions, test on slot-like sessions", precise[:cut_p], slots)
    cut_s = len(slots) - round(len(slots) / 3)
    if "D" in which:
        run("D  slot-like sessions only, last third of them held out", slots[:cut_s], slots[cut_s:])
    if "E" in which:
        run("E  every third session held out (interleaved along the identifiers)",
            all_sessions[all_sessions % 3 != 2], all_sessions[all_sessions % 3 == 2])
    if "F" in which:
        order = np.random.default_rng(0).permutation(len(y))
        n_test = len(y) // 3
        run("F  random third of the gestures held out (gestures of one session on both sides)",
            order[n_test:], order[:n_test], groups=np.arange(len(y)))


if __name__ == "__main__":
    main()
