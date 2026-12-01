"""Seminar experiments: data, masks, imputation, noise, features and the job runner."""
import json
import os
import tempfile
import unittest

import _bootstrap  # noqa: F401

import numpy as np
import torch

from logsig_rnn.data.sde import simulate_sde
from logsig_rnn.signature import logsignature, signature
from logsig_rnn.seminar import experiments_train as et
from logsig_rnn.seminar.data import GRID_STEPS, label_moments, simulate_dual
from logsig_rnn.seminar.features import distortion, levy_areas, raw_inputs, sig_sequence
from logsig_rnn.seminar.impute import impute
from logsig_rnn.seminar.missing import make_mask, trailing_gap
from logsig_rnn.seminar.noise import estimate_lag1, estimate_residual, kalman_rts
from logsig_rnn.seminar.ode import heun, ramp, solve_closed_form
from logsig_rnn.seminar.runner import execute, load_runs, pending_seeds
from logsig_rnn.seminar.stats import holm, threshold_onset
from logsig_rnn.seminar.variants import CLEAN, build


def brownian(n_paths=64, n_steps=200, seed=0):
    rng = np.random.default_rng(seed)
    times = np.linspace(0, 1, n_steps + 1)
    paths = np.hstack([np.zeros((n_paths, 1)), np.cumsum(rng.standard_normal((n_paths, n_steps)) * np.sqrt(1 / n_steps), axis=1)])
    return times, paths


class TestData(unittest.TestCase):
    def test_dual_simulator_matches_the_reproduction(self):
        for conv in ("stratonovich", "ito"):
            ref = simulate_sde(n_samples=7, n_steps=300, horizon=1.0, seed=3, interpretation=conv, chunk=100)
            times, paths, y_s, y_i = simulate_dual(7, 1.0, 3, n_steps=300, full_path=True, chunk=100)
            np.testing.assert_array_equal(paths, ref.paths)
            np.testing.assert_array_equal(y_s if conv == "stratonovich" else y_i, ref.targets)
        # thinning keeps exactly every k-th point of the same path
        _, thin, _, _ = simulate_dual(7, 1.0, 3, n_steps=300, keep_every=30, chunk=100)
        np.testing.assert_array_equal(thin, ref.paths[:, ::30])

    def test_label_moments_against_monte_carlo(self):
        _, _, y_s, y_i = simulate_dual(4000, 1.0, 11, n_steps=2000, keep_every=2000)
        for conv, y in (("strat", y_s), ("ito", y_i)):
            mom = label_moments(1.0, conv, n_quad=20001)
            self.assertAlmostEqual(y.mean(), mom["mean"], delta=4 * y.std() / np.sqrt(len(y)))
            self.assertAlmostEqual(np.mean(y ** 2) / mom["second_moment"], 1.0, delta=0.08)


class TestMasks(unittest.TestCase):
    def test_mechanisms(self):
        times, paths = brownian(400, 1000)
        for mech in ("mcar", "mar", "mnar"):
            obs = make_mask({"mech": mech, "rate": 0.2, "keep_end": True}, paths, times)
            self.assertTrue(obs[:, 0].all() and obs[:, -1].all())
            self.assertAlmostEqual((~obs[:, 1:-1]).mean(), 0.2, delta=0.03)
        blocks = make_mask({"mech": "block", "rate": 0.2, "keep_end": True, "block_len": 20}, paths, times)
        for row in blocks[:20]:
            gaps = np.diff(np.flatnonzero(row)) - 1
            self.assertTrue(set(gaps[gaps > 0]) <= {20})
        lose = make_mask({"mech": "mcar", "rate": 0.3, "keep_end": False}, paths, times)
        self.assertAlmostEqual((~lose[:, -1]).mean(), 0.3, delta=0.08)
        self.assertAlmostEqual(trailing_gap(lose).mean(), 0.3 / 0.7, delta=0.12)
        # the mask depends on the description of the variant only (same for every imputation)
        again = make_mask({"mech": "mcar", "rate": 0.3, "keep_end": False}, paths, times)
        np.testing.assert_array_equal(lose, again)


class TestImputation(unittest.TestCase):
    def setUp(self):
        self.times, self.paths = brownian(30, 200)
        self.obs = make_mask({"mech": "mcar", "rate": 0.2, "keep_end": True}, self.paths, self.times)

    def test_observed_points_are_kept(self):
        for method in ("mean", "median", "locf", "nearest", "linear", "poly2", "poly3", "pchip", "spline"):
            t_hat, w_hat = impute(method, self.times, self.paths, self.obs)
            np.testing.assert_allclose(w_hat[self.obs], self.paths[self.obs])
            np.testing.assert_allclose(t_hat, np.broadcast_to(self.times, self.paths.shape))

    def test_exactness_on_polynomials(self):
        t = self.times
        for degree, method in ((1, "linear"), (2, "poly2"), (3, "poly3"), (3, "spline")):
            poly = np.stack([np.polyval(np.random.default_rng(i).standard_normal(degree + 1), t) for i in range(5)])
            obs = self.obs[:5]
            _, w_hat = impute(method, t, poly, obs)
            np.testing.assert_allclose(w_hat, poly, atol=1e-9, err_msg=method)

    def test_zero_and_endpoint_variants(self):
        t_hat, w_hat = impute("zero_tw", self.times, self.paths, self.obs)
        self.assertTrue(np.all(t_hat[~self.obs] == 0) and np.all(w_hat[~self.obs] == 0))
        lose = make_mask({"mech": "mcar", "rate": 0.5, "keep_end": False}, self.paths, self.times)
        _, w_end = impute("endpoint_only", self.times, self.paths, lose)
        np.testing.assert_array_equal(w_end[:, :-1], self.paths[:, :-1])
        _, w_locf = impute("locf", self.times, self.paths, lose)
        np.testing.assert_array_equal(w_end[:, -1], w_locf[:, -1])

    def test_drop_points_equals_linear_interpolation(self):
        t_lin, w_lin = impute("linear", self.times, self.paths, self.obs)
        x_lin = torch.as_tensor(np.stack([t_lin, w_lin], -1))
        for i in range(5):
            idx = np.flatnonzero(self.obs[i])
            x_drop = torch.as_tensor(np.stack([self.times[idx], self.paths[i, idx]], -1))[None]
            np.testing.assert_allclose(signature(x_drop, 5)[0], signature(x_lin[i : i + 1], 5)[0], atol=1e-12)


class TestNoiseAndFeatures(unittest.TestCase):
    def test_blind_estimators_and_kalman(self):
        times, paths = brownian(2000, 400, seed=5)
        rng = np.random.default_rng(1)
        noisy = paths + 0.05 * np.hstack([np.zeros((2000, 1)), rng.standard_normal((2000, 400))])
        est = estimate_lag1(noisy)
        self.assertAlmostEqual(est["s"], 0.05, delta=0.003)
        self.assertAlmostEqual(est["q"] / (1 / 400), 1.0, delta=0.05)
        smooth = kalman_rts(noisy, np.full(noisy.shape, est["s"] ** 2), est["q"])
        # q = s^2 here: the steady-state smoothing variance is s^2 / sqrt(5), an RMS ratio of 0.67
        ratio = np.sqrt(np.mean((smooth - paths) ** 2)) / np.sqrt(np.mean((noisy - paths) ** 2))
        self.assertAlmostEqual(ratio, 5 ** -0.25, delta=0.02)
        np.testing.assert_allclose(kalman_rts(paths, np.zeros(paths.shape), 1 / 400), paths, atol=1e-6)
        obs = make_mask({"mech": "mcar", "rate": 0.2, "keep_end": True}, paths, times)
        filled = np.where(obs, paths, paths + 0.3 * rng.standard_normal(paths.shape))
        self.assertAlmostEqual(estimate_residual(filled, ~obs)["s"], 0.3, delta=0.01)

    def test_levy_area_matches_log_signature(self):
        times, paths = brownian(10, 100)
        area = levy_areas(times, paths, 1)[:, 0]
        x = torch.as_tensor(np.stack([np.broadcast_to(times, paths.shape), paths], -1))
        np.testing.assert_allclose(area, logsignature(x, 2)[:, 2].numpy(), atol=1e-12)
        seg = sig_sequence(np.broadcast_to(times, paths.shape), paths, "logsig", 2, 4, torch.device("cpu"))
        np.testing.assert_allclose(levy_areas(times, paths, 4), seg[:, :, 2].numpy(), atol=1e-12)

    def test_distortion_and_raw_inputs(self):
        times, paths = brownian(50, 200)
        obs = make_mask({"mech": "mcar", "rate": 0.05, "keep_end": True}, paths, times)
        lin = distortion(times, paths, *impute("linear", times, paths, obs), obs)
        zero = distortion(times, paths, *impute("zero_tw", times, paths, obs), obs)
        self.assertLess(lin["rms_error"], zero["rms_error"])
        self.assertAlmostEqual(lin["spike_ratio"], 1.0, delta=0.05)
        self.assertEqual(tuple(raw_inputs(np.broadcast_to(times, paths.shape), paths, 50).shape), (50, 51, 2))

    def test_controlled_equation(self):
        fine = np.linspace(0, 1, 20001)
        w = ramp(fine, 0.3, 0.2, 1.0)
        self.assertAlmostEqual(solve_closed_form(fine, w), heun(fine, w), places=6)


class TestStatsAndExperiments(unittest.TestCase):
    def test_holm_and_threshold(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(threshold_onset([0, 1, 2, 3], [10, 10.5, 13, 20], [0.2, 0.2, 0.2, 0.2], 10, 0.2), 2.0)

    def test_job_lists(self):
        for name, fn in et.JOBS.items():
            jobs = fn()
            names = {(j["exp"], j["variant"]["name"]) for j in jobs}
            descs = {}
            for j in jobs:
                key = (j["exp"], j["variant"]["name"])
                descs.setdefault(key, json.dumps(j["variant"], sort_keys=True))
                self.assertEqual(descs[key], json.dumps(j["variant"], sort_keys=True), msg=f"{name}: name clash {key}")
            self.assertTrue(names)

    def test_runner_end_to_end(self):
        """A tiny cached data set, every model, two seeds, resume, frozen extra test sets."""
        with tempfile.TemporaryDirectory() as tmp:
            data_dir, root = os.path.join(tmp, "data"), os.path.join(tmp, "out")
            os.makedirs(data_dir)
            times, paths = brownian(40, 100, seed=2)
            y = paths[:, -1] ** 2 + 0.1 * paths.mean(axis=1)
            np.savez(os.path.join(data_dir, f"main_T1_S2000_seed2019_grid{GRID_STEPS}.npz"),
                     times=times, paths=paths, y_strat=y, y_ito=0.9 * y)
            extra = [et.dose_variant(0.3), et.endonly_variant(0.2)]
            for model in ("rnn0", "lstm0", "sig_olr", "sig_rnn", "logsig_rnn"):
                job = et.job("main", dict(CLEAN), model, [0, 1], extra=extra)
                job["train"] = {"max_iters": 20}
                execute(job, root, data_dir, torch.device("cpu"))
                self.assertEqual(pending_seeds(job, root), [])
                self.assertEqual(execute(job, root, data_dir, torch.device("cpu")), [])   # resume: nothing to do
            runs = load_runs("main", root)
            self.assertEqual(len(runs), 2 * 4 + 1)
            self.assertTrue(all(set(r["extra"]) == {"dose_s0.3", "endonly20"} for r in runs))
            job = et.job("main", et.missing_variant("mcar", 0.2, False, "pchip"), "logsig_rnn", [0])
            job["train"] = {"max_iters": 5}
            rec = execute(job, root, data_dir, torch.device("cpu"))[0]
            self.assertGreater(rec["info"]["end_lost_fraction"], 0)


class TestVariants(unittest.TestCase):
    def test_variants_build(self):
        from logsig_rnn.seminar.data import GridData

        times, paths = brownian(40, 100, seed=3)
        data = GridData(times, paths, {"strat": paths[:, -1], "ito": paths[:, -1]}, 32, 1.0, 0)
        t0, w0, _ = build(data, CLEAN)
        np.testing.assert_array_equal(w0, paths)
        # dose: the same noise direction at every level, only at the missing points
        _, w1, _ = build(data, et.dose_variant(0.1))
        _, w2, _ = build(data, et.dose_variant(0.2))
        np.testing.assert_allclose(w2 - paths, 2 * (w1 - paths), atol=1e-12)
        for v in et.denoise_variants():
            t_hat, w_hat, info = build(data, v)
            self.assertEqual(w_hat.shape, paths.shape)
            if v["process"] == "kalman":
                self.assertIn("s", info)


if __name__ == "__main__":
    unittest.main()
