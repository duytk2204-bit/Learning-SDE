"""End-to-end smoke tests of the experiment drivers on tiny problems (CPU, a few seconds)."""
import os
import tempfile
import unittest

import _bootstrap  # noqa: F401
import numpy as np
import torch

from logsig_rnn.experiments import paper
from logsig_rnn.experiments.figures import reparameterise, run_figures
from logsig_rnn.experiments.pendigits import fold_raw, run_pendigits
from logsig_rnn.experiments.sde import run_grid, run_table2
from logsig_rnn.experiments.skeleton import print_architecture, run_config, run_table4, run_table5
from logsig_rnn.signature import signature
from logsig_rnn.utils import load_config

CONFIGS = os.path.join(_bootstrap.ROOT, "configs")
DEVICE = torch.device("cpu")


def quiet(*_):
    pass


class TestConfigs(unittest.TestCase):
    def test_paper_settings_in_configs(self):
        sde = load_config(os.path.join(CONFIGS, "sde", "table2.yaml"))
        self.assertEqual((sde["data"]["n_samples"], sde["data"]["n_steps"], sde["data"]["horizon"]), (2000, 50000, 10.0))
        self.assertEqual(sde["data"]["train_fraction"], 0.8)
        self.assertEqual((sde["train"]["max_iters"], sde["train"]["error_tol"]), (25000, 2e-6))
        self.assertEqual((sde["methods"]["logsig_rnn"]["depth"], sde["methods"]["logsig_rnn"]["n_segments"]), (4, 4))
        cha = load_config(os.path.join(CONFIGS, "chalearn2013", "pt_logsig_rnn.yaml"))["model"]
        self.assertEqual((cha["logsig_depth"], cha["n_segments"], cha["embed_dim"]), (2, 4, 30))
        self.assertEqual((cha["embed_dropout"], cha["rnn_dropout"], cha["rnn_hidden"]), (0.3, 0.5, 128))
        rnn0 = load_config(os.path.join(CONFIGS, "chalearn2013", "rnn0.yaml"))["model"]
        self.assertEqual((rnn0["name"], rnn0["rnn_hidden"], rnn0["rnn_dropout"]), ("rnn", 128, 0.5))
        ntu = load_config(os.path.join(CONFIGS, "ntu120", "pt_logsig_lstm.yaml"))
        shapes = print_architecture(ntu, quiet)
        self.assertEqual(shapes, paper.TABLE7)
        self.assertEqual(load_config(os.path.join(CONFIGS, "ntu120", "pt_lstm.yaml"))["model"]["name"], "pt_rnn")
        self.assertEqual(load_config(os.path.join(CONFIGS, "ntu120", "lstm.yaml"))["model"]["name"], "rnn")

    def test_overrides(self):
        cfg = load_config(os.path.join(CONFIGS, "sde", "table2.yaml"), ["train.seeds=[5]", "data.n_samples=10"])
        self.assertEqual((cfg["train"]["seeds"], cfg["data"]["n_samples"]), ([5], 10))

    def test_suite_variant_can_be_switched_off(self):
        from logsig_rnn.experiments.skeleton import _suite_configs

        folder = os.path.join(CONFIGS, "chalearn2013")
        suite = load_config(os.path.join(folder, "table5.yaml"), ["suite.M4=null", "common.train.seeds=[0]"])
        variants = _suite_configs(suite, folder)
        self.assertEqual(list(variants), ["M2", "M3", "rnn0"])
        self.assertEqual((variants["M3"]["model"]["logsig_depth"], variants["M3"]["train"]["seeds"]), (3, [0]))


class TestSDEPipeline(unittest.TestCase):
    def test_table2_and_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(
                os.path.join(CONFIGS, "sde", "table2.yaml"),
                [f"data.dir={tmp}/data", "data.n_samples=60", "data.n_steps=400", "regimes.downsampling.n_steps=100",
                 "regimes.missing_data.n_steps=100", "train.max_iters=30", "train.seeds=[0]",
                 "grid.n_segments=[2,4]", "grid.depths=[2,3]"],
            )
            results = run_table2(cfg, os.path.join(tmp, "out"), DEVICE, quiet)
            self.assertEqual(set(results["regimes"]), {"high_frequency", "downsampling", "missing_data"})
            for regime, methods in results["regimes"].items():
                self.assertEqual(methods["sig_olr"]["feature_dim"], "62")
                self.assertEqual(methods["sig_rnn"]["feature_dim"], "(4, 14)")
                self.assertEqual(methods["logsig_rnn"]["feature_dim"], "(4, 8)")
                self.assertTrue(np.isfinite(methods["logsig_rnn"]["test_mse_mean"]))
            self.assertIn("skipped", results["regimes"]["high_frequency"]["rnn0"])
            self.assertEqual(results["regimes"]["downsampling"]["rnn0"]["feature_dim"], "(100, 1)")
            self.assertEqual(results["regimes"]["missing_data"]["rnn0"]["feature_dim"], "(95, 1)")
            self.assertEqual((results["data"]["n_train"], results["data"]["n_test"]), (48, 12))
            self.assertTrue(os.path.exists(os.path.join(tmp, "out", "table2.md")))
            grid = run_grid(cfg, os.path.join(tmp, "grid"), DEVICE, quiet)
            self.assertEqual(len(grid["cells"]), 4)


class TestSkeletonPipeline(unittest.TestCase):
    def _cfg(self, tmp, extra=()):
        return load_config(
            os.path.join(CONFIGS, "smoke", "synthetic_skeleton.yaml"),
            [f"runs_dir={tmp}/runs", "train.epochs=2", "dataset.args.n_train=96", "dataset.args.n_test=48", *extra],
        )

    def test_train_eval_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg(tmp)
            summary = run_config(cfg, DEVICE, quiet)
            run = summary["runs"][0]
            self.assertEqual(run["epochs_run"], 2)
            self.assertEqual(set(run["missing_frames"]), {"0.0", "0.2", "0.5"})
            self.assertTrue(0.0 <= run["test_acc"] <= 1.0)
            again = run_config(cfg, DEVICE, quiet)  # second call must come from the cache
            self.assertEqual(again["runs"][0]["train_time_s"], run["train_time_s"])
            for name in ("pt_rnn", "rnn"):
                other = run_config(self._cfg(tmp, [f"model.name={name}"]), DEVICE, quiet)
                self.assertEqual(other["runs"][0]["epochs_run"], 2)

    def test_table_suites(self):
        with tempfile.TemporaryDirectory() as tmp:
            synthetic = {"name": "synthetic", "args": {"n_train": 64, "n_test": 32, "n_frames": 39, "n_joints": 20,
                                                       "in_channels": 3, "n_classes": 20, "seed": 0}}
            common = {"dataset": synthetic, "runs_dir": f"{tmp}/runs",
                      "train": {"epochs": 1, "seeds": [0], "eval_every": 1}, "eval": {"missing_repeats": 1}}
            for name, runner in (("table4", run_table4), ("table5", run_table5)):
                cfg = load_config(os.path.join(CONFIGS, "chalearn2013", f"{name}.yaml"))
                cfg["_dir"] = os.path.join(CONFIGS, "chalearn2013")
                cfg["common"] = common
                if name == "table5":  # keep the degree-4 variant small for the smoke test
                    cfg["suite"]["M4"]["overrides"] += ["model.embed_dim=5"]
                    cfg["suite"]["M3"]["overrides"] += ["model.embed_dim=5"]
                results = runner(cfg, os.path.join(tmp, name), DEVICE, quiet)
                self.assertEqual(set(results), set(cfg["suite"]))
                self.assertTrue(os.path.exists(os.path.join(tmp, name, f"{name}.md")))


def write_synthetic_pendigits(root: str, n_train: int = 60, n_test: int = 30, seed: int = 0) -> None:
    """Tiny files in the two UCI formats (UNIPEN text and 8-point CSV)."""
    rng = np.random.default_rng(seed)
    protos = []
    for digit in range(10):
        s = np.linspace(0, 1, 40)[:, None]
        protos.append(np.concatenate(
            [250 + 150 * np.cos(2 * np.pi * (digit + 1) * s / 4 + digit), 250 + 150 * np.sin(2 * np.pi * s * (1 + digit % 3))], axis=1))
    os.makedirs(root, exist_ok=True)
    for split, n in (("tra", n_train), ("tes", n_test)):
        orig, resampled = ["NAME synthetic", ".X_DIM 500"], []
        for i in range(n):
            digit = i % 10
            length = int(rng.integers(25, 41))
            path = np.rint(protos[digit][:length] + rng.normal(scale=4, size=(length, 2))).astype(int)
            orig += [f'.SEGMENT DIGIT ? ? "{digit}"', f".COMMENT {digit} 1", ".PEN_DOWN"]
            orig += [f" {x}  {y}" for x, y in path]
            orig += [".PEN_UP"]
            idx = np.linspace(0, length - 1, 8).round().astype(int)
            pts = path[idx].astype(float)
            pts = (pts - pts.min(0)) / max((pts.max(0) - pts.min(0)).max(), 1.0) * 100
            resampled.append(",".join(str(int(v)) for v in pts.flatten()) + f",{digit}")
        with open(os.path.join(root, f"pendigits-orig.{split}"), "w") as handle:
            handle.write("\n".join(orig) + "\n")
        with open(os.path.join(root, f"pendigits.{split}"), "w") as handle:
            handle.write("\n".join(resampled) + "\n")


class TestPenDigitPipeline(unittest.TestCase):
    def test_experiment_and_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_synthetic_pendigits(os.path.join(tmp, "data"))
            cfg = load_config(
                os.path.join(CONFIGS, "pendigits", "default.yaml"),
                [f"data.dir={tmp}/data", "data.download=false", "features.depths=[2,4]", "features.n_segments=[2,4]",
                 "train.epochs=1", "train.seeds=[0]", "train.batch_size=20", "baseline.seeds=[0]",
                 "model.hidden=16", "model.mlp_hidden=16", "eval.missing_rates=[0.0,0.2]", "eval.missing_repeats=1"],
            )
            results = run_pendigits(cfg, os.path.join(tmp, "out"), DEVICE, quiet)
            self.assertEqual(set(results["logsig"]), {"N2_M2", "N2_M4", "N4_M2", "N4_M4"})
            self.assertEqual(results["logsig"]["N4_M4"]["input_dim"], 8 + 2)  # logsig dim 8 + starting point
            self.assertEqual(set(results["baselines"]), {"rnn0", "rnn_d"})
            run = results["logsig"]["N4_M2"]["runs"][0]
            self.assertEqual(set(run["missing"]), {"0.2"})
            self.assertIn("downsampled_acc", run)
            for name in ("pendigits.md", "figure8_accuracy.png", "figure9_downsampled.png"):
                self.assertTrue(os.path.exists(os.path.join(tmp, "out", name)), msg=name)
            figs = run_figures(cfg, os.path.join(tmp, "figs"), quiet)
            for name in ("figure2_reparameterisation.png", "figure4_missing_points.png",
                         "figure5_relative_error.png", "figure6_boxplots.png"):
                self.assertTrue(os.path.exists(os.path.join(tmp, "figs", name)), msg=name)
            for check in figs["figure2"]["invariance"].values():  # Lemma 2.2
                self.assertLess(check["max_abs_diff_signature_deg4"], 1e-9)
                self.assertLess(check["max_abs_diff_logsignature_deg4"], 1e-9)

    def test_reparameterisation_keeps_the_trajectory(self):
        rng = np.random.default_rng(0)
        path = rng.normal(size=(12, 2)).cumsum(axis=0)
        warped = reparameterise(path, lambda t: t**2)
        self.assertGreater(len(warped), len(path))
        self.assertTrue(torch.allclose(signature(torch.as_tensor(path), 4), signature(torch.as_tensor(warped), 4), atol=1e-9))

    def test_fold_raw(self):
        padded = np.arange(2 * 10 * 2, dtype=np.float32).reshape(2, 10, 2)
        folded = fold_raw(padded, 4)
        self.assertEqual(folded.shape, (2, 4, 6))  # 20 // 4 + 1 = 6
        self.assertTrue(np.array_equal(folded.reshape(2, -1)[:, :20], padded.reshape(2, -1)))


if __name__ == "__main__":
    unittest.main()
