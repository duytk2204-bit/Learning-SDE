"""The Chalearn diagnostics of ``scripts/diagnostics`` run end to end on synthetic recordings."""
import contextlib
import importlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import _bootstrap  # noqa: F401
from test_data import write_chalearn_mat

from logsig_rnn.data import chalearn2013

DIAGNOSTICS = os.path.join(_bootstrap.ROOT, "scripts", "diagnostics")


def run_script(name: str, *args: str) -> str:
    """Run ``main()`` of a diagnostics script with the given command line; return what it printed."""
    if DIAGNOSTICS not in sys.path:
        sys.path.insert(0, DIAGNOSTICS)
    module = importlib.import_module(name)
    output = io.StringIO()
    with mock.patch.object(sys, "argv", [name + ".py", *args]), contextlib.redirect_stdout(output):
        module.main()
    return output.getvalue()


class TestChalearnDiagnostics(unittest.TestCase):
    def test_all_checks_on_synthetic_sessions(self):
        names = chalearn2013.GESTURES
        with tempfile.TemporaryDirectory() as tmp:
            train_dir, val_dir = os.path.join(tmp, "train"), os.path.join(tmp, "val")
            os.makedirs(train_dir)
            os.makedirs(val_dir)
            for session in range(9):
                if session < 5:   # labels that are equal time slots: 40 frames each, back to back
                    gestures = [(names[session], 1, 40), (names[session + 1], 41, 80), (names[session + 2], 81, 120)]
                else:             # labels with irregular lengths and pauses
                    gestures = [(names[session], 3, 31), (names[session + 1], 45, 77), (names[session + 2], 90, 117)]
                write_chalearn_mat(os.path.join(train_dir, f"Sample{session + 1:05d}_data.mat"), 125, gestures, seed=session)
            for session in range(3):
                write_chalearn_mat(os.path.join(val_dir, f"Sample{session + 410:05d}_data.mat"), 60, [], seed=100 + session)
            gestures_file, sessions_file = os.path.join(tmp, "checks", "gestures.npz"), os.path.join(tmp, "checks", "sessions.npz")

            out = run_script("chalearn_labels", train_dir, gestures_file)
            self.assertIn("9 sessions, 27 labels, 27 gestures kept", out)
            self.assertIn("labels of length exactly 40, 60 or 80: 15 of 27", out)
            self.assertIn("precise sessions: 4, slot-like sessions: 5, other: 0", out)

            # the validation sessions carry no labels: theirs come from the label files of the organisers
            labels_dir = os.path.join(tmp, "val_labels")
            os.makedirs(labels_dir)
            for session in range(3):
                with open(os.path.join(labels_dir, f"Sample{session + 410:05d}.txt"), "w") as handle:
                    handle.write(f"{names[session]};2;25\n{names[session + 1]};31;58\n")
            out = run_script("chalearn_labels", val_dir, os.path.join(tmp, "checks", "gestures_validation.npz"), labels_dir)
            self.assertIn("3 sessions, 6 labels, 6 gestures kept", out)
            self.assertIn("labels outside the recording or with End < Begin: 0", out)
            self.assertIn("gestures kept per class: min 0, max 2", out)
            validation_file = os.path.join(tmp, "checks", "gestures_validation.npz")

            out = run_script("chalearn_label_alignment", train_dir)
            self.assertIn("9 recordings with labels", out)
            self.assertIn("largest ratio at shift", out)
            out = run_script("chalearn_label_alignment", val_dir, labels_dir)
            self.assertIn("3 recordings with labels", out)

            out = run_script("chalearn_label_shift_check", gestures_file, val_dir, labels_dir, "1")
            self.assertIn("3 validation recordings, 6 gestures", out)
            self.assertIn("every validation label moved by", out)
            self.assertIn("every validation label widened on both sides by", out)

            out = run_script("chalearn_sessions", train_dir, val_dir, sessions_file)
            self.assertIn("== train: 9 sessions (0 without a tracked skeleton)", out)
            self.assertIn("== val: 3 sessions", out)

            out = run_script("chalearn_body_signatures", sessions_file)
            self.assertIn("'interleaved': test -> nearest training", out)
            self.assertIn("first third -> nearest in the other two", out)

            out = run_script("chalearn_split_checks", gestures_file, "1", "AEF")
            self.assertIn("A  all sessions, last third held out: train 18 gestures / test 9", out)
            self.assertIn("E  every third session held out", out)
            self.assertIn("F  random third of the gestures held out", out)
            self.assertNotIn("B  precise sessions only", out)

            out = run_script("chalearn_validation_checks", gestures_file, validation_file, "1")
            self.assertIn("training: 9 sessions (4 precise, 5 slot-like), 27 gestures; validation: 3 sessions", out)
            self.assertIn("G  all training sessions (protocol of the paper): train 27 gestures / test 6", out)
            self.assertIn("H  training sessions with precise labels only: train 12 gestures / test 6", out)
            self.assertIn("I  training sessions with slot-like labels only: train 15 gestures / test 6", out)
            self.assertIn("J  first 6 training sessions (the training part of 'last'): train 18 gestures / test 6", out)
            self.assertIn("K  all training sessions + every second validation session: train 31 gestures / test 2", out)
            self.assertIn("G on these same 2 test gestures", out)

            out = run_script("chalearn_readout_check", gestures_file, validation_file, "1")
            self.assertIn("all training sessions (27 gestures) / validation set (6 gestures)", out)
            self.assertIn("RNN_0 of the project (whole output sequence -> dense)", out)
            self.assertIn("last output -> dense, 2 x LSTM(256)", out)

            out = run_script("chalearn_normalisation_checks", gestures_file, "1")
            self.assertEqual(sum(line.startswith("V") for line in out.splitlines()), 5)
            self.assertIn("last third of the sessions held out", out)
            out = run_script("chalearn_normalisation_checks", gestures_file, "1", validation_file)
            self.assertEqual(sum(line.startswith("V") for line in out.splitlines()), 5)
            self.assertIn("all training sessions / validation set", out)

            out = run_script("chalearn_per_session", gestures_file, sessions_file, "1")
            self.assertIn("per-class accuracy", out)

            out = run_script("chalearn_learning_curve", gestures_file, "1")
            self.assertIn("A  first   6: 6 training sessions (18 gestures, 1 epochs) / 3 test sessions (9 gestures)", out)
            self.assertIn("B  last   6: 6 training sessions", out)


if __name__ == "__main__":
    unittest.main()
