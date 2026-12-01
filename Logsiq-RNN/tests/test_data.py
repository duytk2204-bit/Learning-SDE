"""Data simulation, parsing, pre-processing and augmentation."""
import io
import math
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile

import _bootstrap  # noqa: F401
import numpy as np
import torch

from logsig_rnn.data import augment, chalearn2013, ntu120, pendigits, skeleton
from logsig_rnn.data.sde import closed_form_solution, downsample, drop_points, simulate_sde, time_augment
from logsig_rnn.data.segmentation import pad_segments_by_index, pad_segments_by_time, sequence_features
from logsig_rnn.layers import LogSignatureSequence, StartPoints


# ------------------------------------------------------------------------------------ SDE
class TestSDE(unittest.TestCase):
    def test_milstein_matches_the_explicit_solution(self):
        for interpretation, other in (("stratonovich", "ito"), ("ito", "stratonovich")):
            data = simulate_sde(n_samples=8, n_steps=20000, horizon=10.0, seed=1, interpretation=interpretation)
            exact = closed_form_solution(data.times, data.paths, interpretation)
            wrong = closed_form_solution(data.times, data.paths, other)
            self.assertLess(np.abs(data.targets - exact).max(), 5e-3, msg=interpretation)
            self.assertGreater(np.abs(data.targets - wrong).mean(), 5e-3, msg=interpretation)

    def test_brownian_paths(self):
        data = simulate_sde(n_samples=400, n_steps=500, horizon=10.0, seed=0)
        self.assertEqual(data.paths.shape, (400, 501))
        self.assertTrue(np.all(data.paths[:, 0] == 0))
        self.assertAlmostEqual(float(data.times[-1]), 10.0)
        increments = np.diff(data.paths, axis=1)
        self.assertAlmostEqual(float(increments.var()), 10.0 / 500, delta=10.0 / 500 * 0.05)
        self.assertEqual(data.targets.shape, (400,))

    def test_regimes(self):
        data = simulate_sde(n_samples=5, n_steps=2000, horizon=10.0, seed=0)
        t, w = downsample(data.times, data.paths, 1000)
        self.assertEqual((t.shape, w.shape), ((1001,), (5, 1001)))
        self.assertTrue(np.array_equal(w, data.paths[:, ::2]))
        tk, wk = drop_points(t, w, drop_rate=0.05, seed=3)
        self.assertEqual(tk.shape, (5, 951))  # 5% of 1001 points -> 50 dropped
        self.assertTrue(np.all(tk[:, 0] == 0) and np.allclose(tk[:, -1], 10.0))
        self.assertTrue(np.all(np.diff(tk, axis=1) > 0))
        self.assertFalse(np.array_equal(tk[0], tk[1]))  # different points are dropped per sample
        self.assertEqual(time_augment(t, w).shape, (5, 1001, 2))


class TestSegmentation(unittest.TestCase):
    def test_time_cut_equals_layer_on_a_regular_grid(self):
        rng = np.random.default_rng(0)
        times = np.linspace(0.0, 10.0, 101)
        w = rng.normal(size=(6, 101)).cumsum(axis=1) * 0.1
        path = time_augment(times, w)
        layer = LogSignatureSequence(4, 4)
        expected = layer(torch.as_tensor(path))
        increments, starts = pad_segments_by_time([times] * 6, list(path), np.linspace(0.0, 10.0, 5))
        self.assertTrue(torch.allclose(sequence_features(increments, 4), expected, rtol=1e-9, atol=1e-11))
        self.assertTrue(torch.allclose(torch.as_tensor(starts), StartPoints(4)(torch.as_tensor(path))))

    def test_time_cut_interpolates_at_unobserved_cut_times(self):
        # A piecewise linear path observed at its knots only, or at its knots plus extra
        # points lying on the linear pieces, is the same path: the features must agree even
        # though the cut times (2.5, 5, 7.5) are never observed in the first case.
        rng = np.random.default_rng(1)
        knots_t = np.array([0.0, 1.3, 2.9, 4.1, 6.6, 8.2, 10.0])
        knots_v = np.stack([knots_t, rng.normal(size=7)], axis=1)
        fine_t = np.unique(np.concatenate([knots_t, np.linspace(0, 10, 81)]))
        fine_v = np.stack([fine_t, np.interp(fine_t, knots_t, knots_v[:, 1])], axis=1)
        edges = np.linspace(0.0, 10.0, 5)
        coarse = sequence_features(pad_segments_by_time([knots_t], [knots_v], edges)[0], 4)
        fine = sequence_features(pad_segments_by_time([fine_t], [fine_v], edges)[0], 4)
        self.assertTrue(torch.allclose(coarse, fine, rtol=1e-9, atol=1e-11))
        # the first coordinate of each log-signature is the time increment of the sub-interval
        self.assertTrue(torch.allclose(coarse[0, :, 0], torch.full((4,), 2.5, dtype=torch.float64)))

    def test_index_cut_of_variable_length_paths(self):
        rng = np.random.default_rng(2)
        paths = [rng.normal(size=(n, 2)).cumsum(axis=0) for n in (53, 78, 39, 8)]
        increments, starts = pad_segments_by_index(paths, 4)
        feats = sequence_features(increments, 3)
        for i, path in enumerate(paths):
            x = torch.as_tensor(path).unsqueeze(0)
            self.assertTrue(torch.allclose(feats[i : i + 1], LogSignatureSequence(3, 4)(x), rtol=1e-9, atol=1e-11))
            self.assertTrue(torch.allclose(torch.as_tensor(starts[i : i + 1]), StartPoints(4)(x)))


# ------------------------------------------------------------------------------ pen-digits
def lzw_compress(data: bytes, max_bits: int = 16) -> bytes:
    """Reference encoder of the Unix ``compress`` format (block mode), for the round trip."""
    out = bytearray([0x1F, 0x9D, 0x80 | max_bits])
    if not data:
        return bytes(out)
    table = {}
    n_bits, max_code, max_max_code = 9, 511, 1 << max_bits
    free_ent = 257
    bit_buf, bit_cnt, group = 0, 0, bytearray()

    def output(code):
        nonlocal bit_buf, bit_cnt, n_bits, max_code, group
        bit_buf |= code << bit_cnt
        bit_cnt += n_bits
        while bit_cnt >= 8:
            group.append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_cnt -= 8
        if len(group) >= n_bits and bit_cnt == 0 and len(group) % n_bits == 0:
            out.extend(group)
            group = bytearray()
        if free_ent > max_code and n_bits < max_bits:
            if bit_cnt:
                group.append(bit_buf & 0xFF)
                bit_buf, bit_cnt = 0, 0
            while len(group) % n_bits:
                group.append(0)  # pad the block of 8 codes
            out.extend(group)
            group = bytearray()
            n_bits += 1
            max_code = max_max_code if n_bits == max_bits else (1 << n_bits) - 1

    ent = data[0]
    for c in data[1:]:
        key = (ent, c)
        if key in table:
            ent = table[key]
            continue
        output(ent)
        if free_ent < max_max_code:
            table[key] = free_ent
            free_ent += 1
        ent = c
    output(ent)
    if bit_cnt:
        group.append(bit_buf & 0xFF)
    out.extend(group)
    return bytes(out)


UNIPEN_SAMPLE = """NAME pendigits-orig
.X_DIM 500
.SEGMENT DIGIT ? ? "8"
.COMMENT 8 11
.PEN_DOWN
 267  333
 268  336
.PEN_UP
.DT 46
.PEN_DOWN
 270  340
.PEN_UP
.SEGMENT DIGIT ? ? "2"
.COMMENT 2 11
.PEN_DOWN
 1 2
 3 4
.PEN_UP
"""


class TestPenDigits(unittest.TestCase):
    def test_parse_original_format(self):
        paths, labels = pendigits.parse_original(UNIPEN_SAMPLE)
        self.assertEqual(labels.tolist(), [8, 2])
        self.assertEqual([p.shape for p in paths], [(3, 2), (2, 2)])
        self.assertTrue(np.array_equal(paths[0], [[267, 333], [268, 336], [270, 340]]))

    def test_normalisation(self):
        path = np.array([[10.0, 0.0], [30.0, 100.0], [20.0, 50.0]])
        out = pendigits.normalize_path(path)
        self.assertTrue(np.allclose(out[:, 1], [-1.0, 1.0, 0.0]))  # the larger extent spans [-1, 1]
        self.assertTrue(np.allclose(out[:, 0], [-0.2, 0.2, 0.0]))  # aspect ratio is preserved

    def test_unlzw_round_trip(self):
        rng = np.random.default_rng(0)
        cases = [
            b"",
            b"a",
            b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",  # KwKwK codes
            b"TOBEORNOTTOBEORTOBEORNOT" * 20,
            bytes(rng.integers(0, 256, size=4000, dtype=np.uint8)),  # forces 10- and 11-bit codes
            (" 267  333\n 268  336\n.PEN_UP\n.PEN_DOWN\n" * 3000).encode(),
            bytes(rng.integers(48, 58, size=300000, dtype=np.uint8)),  # up to 16-bit codes
        ]
        for case in cases:
            self.assertEqual(pendigits.unlzw(lzw_compress(case)), case)

    def test_unlzw_against_system_gzip_on_real_files(self):
        gzip = shutil.which("gzip")
        root = os.path.join(_bootstrap.ROOT, "data", "pendigits")
        archives = [os.path.join(root, name + ".Z") for name in pendigits.ORIG_FILES.values()]
        if gzip is None or not all(os.path.exists(a) for a in archives):
            self.skipTest("needs gzip and the downloaded .Z files")
        for archive in archives:
            with open(archive, "rb") as handle:
                ours = pendigits.unlzw(handle.read())
            reference = subprocess.run([gzip, "-dc", archive], check=True, capture_output=True).stdout
            self.assertEqual(ours, reference)

    def test_drop_and_pad(self):
        rng = np.random.default_rng(0)
        paths = [rng.normal(size=(n, 2)) for n in (50, 20)]
        dropped = pendigits.drop_random_points(paths, 0.3, rng)
        self.assertEqual([len(p) for p in dropped], [35, 14])
        padded, lengths = pendigits.pad_paths(dropped, 40)
        self.assertEqual(padded.shape, (2, 40, 2))
        self.assertEqual(lengths.tolist(), [35, 14])
        self.assertTrue(np.all(padded[1, 14:] == 0))


# ------------------------------------------------------------------------------- skeleton
class TestSkeletonPreprocessing(unittest.TestCase):
    def test_resample_is_linear_interpolation(self):
        seq = np.arange(10, dtype=np.float64).reshape(10, 1, 1) * np.ones((1, 3, 2))
        out = skeleton.resample_frames(seq, 19)
        self.assertEqual(out.shape, (19, 3, 2))
        self.assertTrue(np.allclose(out[:, 0, 0], np.linspace(0, 9, 19)))
        self.assertTrue(np.allclose(skeleton.resample_frames(seq, 10), seq))

    def test_centre_and_scale(self):
        rng = np.random.default_rng(0)
        clip = rng.normal(size=(30, 20, 3)) + np.array([5.0, -2.0, 3.0])
        out = skeleton.preprocess_clip(clip, 39)
        self.assertEqual(out.shape, (39, 20, 3))
        centred = skeleton.scale_clip(skeleton.center_clip(clip))
        self.assertTrue(np.allclose(centred.reshape(-1, 3).mean(axis=0), 0.0, atol=1e-12))
        self.assertAlmostEqual(float(np.abs(centred).max()), 1.0)

    def test_zero_frames(self):
        x = torch.rand(7, 39, 20, 3) + 0.1
        for rate, expected in ((0.1, 4), (0.2, 8), (0.3, 12), (0.5, 20)):
            out = skeleton.zero_frames(x, rate, torch.Generator().manual_seed(0))
            zeroed = out.abs().sum(dim=(2, 3)) == 0
            self.assertTrue(torch.all(zeroed.sum(dim=1) == expected))
            self.assertTrue(torch.equal(out[~zeroed], x[~zeroed]))
        self.assertTrue(torch.equal(skeleton.zero_frames(x, 0.0), x))


class TestAugmentation(unittest.TestCase):
    def test_rotation(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(16, 39, 20, 3, dtype=torch.float64)
        out = augment.random_rotation(x, generator=g)
        self.assertTrue(torch.allclose(out.norm(dim=-1), x.norm(dim=-1)))  # rigid motion
        self.assertFalse(torch.allclose(out, x))
        rot = augment.rotation_matrices(torch.tensor([[math.pi / 36, math.pi / 18, math.pi / 36]], dtype=torch.float64))
        self.assertTrue(torch.allclose(rot @ rot.transpose(1, 2), torch.eye(3, dtype=torch.float64).unsqueeze(0)))
        self.assertAlmostEqual(float(torch.det(rot[0])), 1.0, places=10)
        # two bodies (C = 6) are rotated by the same matrix
        two = torch.cat([x, x], dim=-1)
        out2 = augment.random_rotation(two, generator=torch.Generator().manual_seed(1))
        self.assertTrue(torch.allclose(out2[..., :3], out2[..., 3:]))

    def test_temporal_shift_pads_with_edge_frames(self):
        x = torch.arange(39, dtype=torch.float32).view(1, 39, 1, 1).repeat(64, 1, 2, 3)
        out = augment.random_temporal_shift(x, 5, torch.Generator().manual_seed(0))
        shifts = set()
        for sample in out[:, :, 0, 0]:
            diff = sample - torch.arange(39)
            interior = diff[5:-5]
            self.assertTrue(torch.all(interior == interior[0]))  # a pure shift ...
            s = int(interior[0])
            self.assertTrue(-5 <= s <= 5)
            shifts.add(s)
            self.assertTrue(torch.all((sample >= 0) & (sample <= 38)))  # ... with edge padding
        self.assertGreater(len(shifts), 5)

    def test_noise_and_concat(self):
        x = torch.zeros(8, 39, 20, 3)
        noisy = augment.gaussian_noise(x, 0.001, torch.Generator().manual_seed(0))
        self.assertAlmostEqual(float(noisy.std()), 0.001, delta=1e-4)
        y = torch.arange(8)
        xa, ya = augment.ConcatAugmentation(seed=0)(torch.randn(8, 39, 20, 3), y)
        self.assertEqual(xa.shape, (32, 39, 20, 3))
        self.assertTrue(torch.equal(ya, y.repeat(4)))


# ------------------------------------------------------------------------------ Chalearn
def write_chalearn_mat(target, n_frames, gestures, seed=0):
    """Write a ``*_data.mat`` with the layout of the challenge files (see chalearn2013.py)."""
    from scipy.io import savemat

    rng = np.random.default_rng(seed)
    positions = rng.normal(size=(n_frames, 20, 3)) + 1.0
    frames = np.zeros((n_frames,), dtype=[("Skeleton", object)])
    for i in range(n_frames):
        frames[i]["Skeleton"] = {
            "WorldPosition": positions[i],
            "WorldRotation": np.zeros((20, 4)),
            "PixelPosition": np.zeros((20, 2)),
        }
    labels = np.zeros((len(gestures),), dtype=[("Name", object), ("Begin", object), ("End", object)])
    for j, (name, begin, end) in enumerate(gestures):
        labels[j] = (name, begin, end)
    savemat(target, {"Video": {"NumFrames": n_frames, "FrameRate": 20, "MaxDepth": 2047, "Frames": frames, "Labels": labels}})
    return positions


class TestChalearn(unittest.TestCase):
    def test_gesture_list(self):
        self.assertEqual(len(chalearn2013.GESTURES), 20)
        self.assertEqual(len(set(chalearn2013.GESTURES)), 20)

    def test_read_mat_and_build_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            train_dir, val_dir = os.path.join(tmp, "train"), os.path.join(tmp, "val")
            os.makedirs(train_dir)
            os.makedirs(val_dir)
            gestures = [("vattene", 5, 30), ("ok", 40, 75), ("sonostufo", 80, 99)]
            positions = write_chalearn_mat(os.path.join(train_dir, "Sample00001_data.mat"), 100, gestures)
            parsed = chalearn2013.read_sample_mat(os.path.join(train_dir, "Sample00001_data.mat"))
            self.assertEqual([label for label, _ in parsed], [0, 10, 19])
            self.assertTrue(np.allclose(parsed[0][1], positions[4:30]))  # frames Begin..End, 1-based inclusive
            # a second session delivered as a zip archive, as distributed by the challenge
            buffer = io.BytesIO()
            write_chalearn_mat(buffer, 60, [("basta", 1, 20), ("fame", 25, 60)], seed=1)
            with zipfile.ZipFile(os.path.join(val_dir, "Sample00410.zip"), "w") as zf:
                zf.writestr("Sample00410_data.mat", buffer.getvalue())
                zf.writestr("Sample00410_color.mp4", b"not a video")
            out_file = os.path.join(tmp, "out", "chalearn.npz")
            chalearn2013.prepare_chalearn2013(train_dir, val_dir, out_file)
            x_train, y_train, x_test, y_test = chalearn2013.load_chalearn2013(out_file)
            self.assertEqual(x_train.shape, (3, 39, 20, 3))
            self.assertEqual(x_test.shape, (2, 39, 20, 3))
            self.assertEqual(y_train.tolist(), [0, 10, 19])
            self.assertEqual(y_test.tolist(), [12, 15])
            self.assertLessEqual(float(np.abs(x_train).max()), 1.0 + 1e-6)

    def test_validation_labels_from_text_files(self):
        """The validation sessions carry no labels; the organisers published them as text files."""
        with tempfile.TemporaryDirectory() as tmp:
            train_dir, val_dir, labels_dir = (os.path.join(tmp, name) for name in ("train", "val", "labels"))
            for folder in (train_dir, val_dir, labels_dir):
                os.makedirs(folder)
            write_chalearn_mat(os.path.join(train_dir, "Sample00001_data.mat"), 100, [("vattene", 5, 30), ("ok", 40, 75)])
            # one unlabelled session as an extracted .mat file, one inside a zip archive
            positions = write_chalearn_mat(os.path.join(val_dir, "Sample00410_data.mat"), 60, [], seed=1)
            buffer = io.BytesIO()
            write_chalearn_mat(buffer, 50, [], seed=2)
            with zipfile.ZipFile(os.path.join(val_dir, "Sample00411.zip"), "w") as zf:
                zf.writestr("Sample00411_data.mat", buffer.getvalue())
            with open(os.path.join(labels_dir, "Sample00410.txt"), "w") as handle:
                handle.write("basta;1;20\nFAME;25;60\n\nnotagesture;30;40\n")
            self.assertEqual(chalearn2013.read_label_file(os.path.join(labels_dir, "Sample00410.txt")),
                             [("basta", 1, 20), ("FAME", 25, 60), ("notagesture", 30, 40)])
            self.assertEqual(chalearn2013.read_sample_mat(os.path.join(val_dir, "Sample00410_data.mat")), [])
            parsed = chalearn2013.read_sample_mat(os.path.join(val_dir, "Sample00410_data.mat"),
                                                  [("basta", 1, 20), ("FAME", 25, 60), ("notagesture", 30, 40)])
            self.assertEqual([label for label, _ in parsed], [12, 15])
            self.assertTrue(np.allclose(parsed[1][1], positions[24:60]))
            out_file = os.path.join(tmp, "official.npz")
            with self.assertRaises(FileNotFoundError):   # every session needs its label file
                chalearn2013.prepare_chalearn2013(train_dir, val_dir, out_file, val_labels=labels_dir)
            with open(os.path.join(labels_dir, "Sample00411.txt"), "w") as handle:
                handle.write("ok;10;45\n")
            chalearn2013.prepare_chalearn2013(train_dir, val_dir, out_file, val_labels=labels_dir)
            x_train, y_train, x_test, y_test = chalearn2013.load_chalearn2013(out_file)
            self.assertEqual((x_train.shape, x_test.shape), ((2, 39, 20, 3), (3, 39, 20, 3)))
            self.assertEqual(y_test.tolist(), [12, 15, 10])
            # the same clips as from a session that carries these labels itself
            labelled_dir = os.path.join(tmp, "labelled")
            os.makedirs(labelled_dir)
            write_chalearn_mat(os.path.join(labelled_dir, "Sample00410_data.mat"), 60, [("basta", 1, 20), ("fame", 25, 60)], seed=1)
            x_ref, y_ref = chalearn2013.build_split(labelled_dir, verbose=False)
            self.assertTrue(np.array_equal(x_test[:2], x_ref))
            self.assertEqual(y_ref.tolist(), [12, 15])
            with np.load(out_file) as data:
                self.assertIn("official: training set / validation set (validation labels", str(data["protocol"]))
            with self.assertRaises(ValueError):          # label files belong to the validation set
                chalearn2013.prepare_chalearn2013(train_dir, None, out_file, holdout_fraction=0.5, val_labels=labels_dir)

    def test_holdout_of_training_sessions(self):
        """Without labelled validation data the last training sessions are held out for testing."""
        names = chalearn2013.GESTURES
        with tempfile.TemporaryDirectory() as tmp:
            train_dir = os.path.join(tmp, "train")
            os.makedirs(train_dir)
            for session in range(6):  # session k holds two gestures of class k and one of class k + 6
                gestures = [(names[session], 1, 20), (names[session], 25, 44), (names[session + 6], 50, 70)]
                write_chalearn_mat(os.path.join(train_dir, f"Sample{session + 1:05d}_data.mat"), 80, gestures, seed=session)
            out_file = os.path.join(tmp, "chalearn_holdout.npz")
            chalearn2013.prepare_chalearn2013(train_dir, None, out_file, holdout_fraction=1 / 3)
            x_train, y_train, x_test, y_test = chalearn2013.load_chalearn2013(out_file)
            self.assertEqual((x_train.shape, x_test.shape), ((12, 39, 20, 3), (6, 39, 20, 3)))
            self.assertEqual(sorted(set(y_train.tolist())), [0, 1, 2, 3, 6, 7, 8, 9])   # sessions 1-4
            self.assertEqual(y_test.tolist(), [4, 4, 10, 5, 5, 11])                     # sessions 5-6
            with np.load(out_file) as data:
                self.assertIn("held-out: first 4 labelled training sessions", str(data["protocol"]))
            # neither both sources of test data nor none of them
            with self.assertRaises(ValueError):
                chalearn2013.prepare_chalearn2013(train_dir, None, out_file)
            self.assertEqual(chalearn2013.holdout_sessions(list(range(393)), 1 / 3)[1][0], 262)
            # interleaved: every third session, so that both parts cover the whole range
            train_part, test_part = chalearn2013.holdout_sessions(list(range(393)), 1 / 3, "interleaved")
            self.assertEqual((len(train_part), len(test_part), test_part[:3]), (262, 131, [2, 5, 8]))
            chalearn2013.prepare_chalearn2013(train_dir, None, out_file, holdout_fraction=1 / 3, holdout_mode="interleaved")
            self.assertEqual(chalearn2013.load_chalearn2013(out_file)[3].tolist(), [2, 2, 8, 5, 5, 11])  # sessions 3 and 6


# ------------------------------------------------------------------------------------ NTU
def write_skeleton_file(path, n_frames, n_bodies, seed=0, static_extra_body=False):
    rng = np.random.default_rng(seed)
    lines = [str(n_frames)]
    base = rng.normal(size=(n_bodies, 25, 3)) * np.array([0.3, 1.0, 0.3])  # people are taller than wide
    for f in range(n_frames):
        count = n_bodies + (1 if static_extra_body else 0)
        lines.append(str(count))
        for b in range(count):
            lines.append(f"7205759404{b} 0 1 1 1 1 0 0.02 0.1 2")
            lines.append("25")
            for j in range(25):
                if b < n_bodies:
                    x, y, z = base[b, j] + 0.05 * f * (b + 1) + 0.01 * rng.normal(size=3)
                else:  # spurious, motionless detection
                    x, y, z = 3.0 + j * 0.01, 1.0, 2.0
                lines.append(f"{x:.6f} {y:.6f} {z:.6f} 250.0 200.0 1000.0 500.0 0.1 0.2 0.3 0.4 2")
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


class TestNTU(unittest.TestCase):
    def test_protocols(self):
        self.assertEqual(len(ntu120.XSUB_TRAIN_SUBJECTS), 53)
        info = ntu120.parse_name("S018C002P045R001A120.skeleton")
        self.assertEqual(info, dict(setup=18, camera=2, subject=45, replication=1, action=120))

    def test_read_select_and_preprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "S001C001P001R001A050.skeleton")
            write_skeleton_file(path, 40, 2, static_extra_body=True)
            bodies = ntu120.read_skeleton_file(path)
            self.assertEqual(len(bodies), 3)
            self.assertTrue(all(b.shape == (40, 25, 3) for b in bodies.values()))
            selected = ntu120.select_bodies(bodies)
            self.assertEqual(len(selected), 2)  # the motionless spurious body is discarded
            sample = ntu120.preprocess_sample(selected)
            self.assertEqual(sample.shape, (72, 25, 6))  # Table 7: Input (72, 25, 6)
            self.assertAlmostEqual(float(np.abs(sample).max()), 1.0, places=5)

    def test_tracks_of_the_same_person_are_merged(self):
        rng = np.random.default_rng(0)
        person = rng.normal(size=(30, 25, 3)) * np.array([0.3, 1.0, 0.3]) + np.arange(30)[:, None, None] * 0.05
        first, second = np.zeros_like(person), np.zeros_like(person)
        first[:18], second[18:] = person[:18], person[18:]  # the tracker changed the body id at frame 18
        glitch = np.zeros_like(person)
        glitch[3:6] = rng.normal(size=(3, 25, 3))  # a 3-frame false detection
        actors = ntu120.select_bodies({"a": first, "b": second, "c": glitch})
        self.assertEqual(len(actors), 1)
        self.assertTrue(np.allclose(actors[0], person))

    def test_body_frame_normalisation(self):
        rng = np.random.default_rng(1)
        body = rng.normal(size=(12, 25, 3)) + np.array([0.5, -0.2, 3.0])
        other = rng.normal(size=(12, 25, 3)) + np.array([1.5, -0.2, 3.0])
        sample = ntu120.preprocess_sample([body, other], n_frames=12, normalize="body_frame").astype(np.float64)
        first = sample[0, :, :3]
        self.assertTrue(np.allclose(first[1], 0.0, atol=1e-5))  # origin: middle of the spine
        spine = first[20] - first[0]
        self.assertAlmostEqual(float(np.linalg.norm(spine)), 1.0, places=4)  # unit spine length
        shoulders = first[4] - first[8]
        self.assertGreater(shoulders[0], 0.0)  # X axis: right shoulder -> left shoulder
        self.assertTrue(np.allclose(shoulders[1:], 0.0, atol=1e-4))
        self.assertAlmostEqual(float(spine[2]), 0.0, places=4)  # the spine lies in the X-Y plane
        # a rigid motion of the whole scene (another camera view) gives the same normalised clip
        angle = 0.7
        rot = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        moved = ntu120.preprocess_sample([body @ rot.T + 2.0, other @ rot.T + 2.0], n_frames=12, normalize="body_frame")
        self.assertTrue(np.allclose(moved, sample, atol=1e-4))
        raw = ntu120.preprocess_sample([body, other], n_frames=12, normalize="none")
        self.assertTrue(np.allclose(raw[..., :3], body, atol=1e-5))

    def test_prepare_several_normalisations_in_one_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = os.path.join(tmp, "raw")
            os.makedirs(raw)
            write_skeleton_file(os.path.join(raw, "S001C001P001R001A001.skeleton"), 20, 1)
            write_skeleton_file(os.path.join(raw, "S002C001P003R001A055.skeleton"), 25, 2, seed=1)
            ntu120.prepare_ntu120([raw], os.path.join(tmp, "ntu"), normalize=["max_abs", "body_frame"], workers=1)
            a = np.asarray(ntu120.load_ntu120(os.path.join(tmp, "ntu_max_abs"), "xsub")[0])
            b = np.asarray(ntu120.load_ntu120(os.path.join(tmp, "ntu_body_frame"), "xsub")[0])
            self.assertEqual(a.shape, b.shape)
            self.assertFalse(np.allclose(a, b))
            self.assertLessEqual(float(np.abs(a).max()), 1.0 + 1e-6)

    def test_prepare_and_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = os.path.join(tmp, "raw"), os.path.join(tmp, "out")
            os.makedirs(raw)
            names = ["S001C001P001R001A001", "S002C001P003R001A002", "S003C002P001R002A120", "S004C003P006R001A007"]
            for i, name in enumerate(names):
                write_skeleton_file(os.path.join(raw, name + ".skeleton"), 20 + 5 * i, 1 + i % 2, seed=i)
            with open(os.path.join(raw, "S005C001P001R001A003.skeleton"), "w") as handle:
                handle.write("3\n0\n0\n0\n")  # a sample with missing skeletons
            ntu120.prepare_ntu120([raw], out, workers=1)
            x_train, y_train, x_test, y_test = ntu120.load_ntu120(out, "xsub")
            self.assertEqual(x_train.shape[1:], (72, 25, 6))
            self.assertEqual(sorted(y_train.tolist()), [0, 119])  # subject 1 is a training subject
            self.assertEqual(sorted(y_test.tolist()), [1, 6])  # subjects 3 and 6 are test subjects
            x_train, y_train, x_test, y_test = ntu120.load_ntu120(out, "xset")
            self.assertEqual(sorted(y_train.tolist()), [1, 6])  # even setups (2, 4)
            self.assertEqual(sorted(y_test.tolist()), [0, 119])  # odd setups (1, 3)
            single = np.asarray(ntu120.load_ntu120(out, "xsub")[0])
            self.assertTrue(np.any(single[..., 3:] == 0))  # samples with one body keep a zero second body


if __name__ == "__main__":
    unittest.main()
