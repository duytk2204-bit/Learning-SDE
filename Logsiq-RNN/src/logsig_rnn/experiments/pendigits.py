"""Appendix D.1 -- UCI sequential pen-digit data: Figure 8, Table 6 and Figure 9.

* Figure 8: test accuracy of Logsig-RNN for degrees ``M = 2..6`` and ``N = 2, 4, 8`` segments,
  against the baseline ``RNN_0`` trained on the raw trajectories.
* Table 6: the trained models (``N = 4``) are evaluated on test sets from which a ratio ``r``
  of the points of each trajectory has been thrown away.
* Figure 9: the trained models are evaluated on the test set down-sampled to 8 points (the
  spatially re-sampled version distributed by UCI).
* Training time of Logsig-RNN relative to ``RNN_D`` (folded raw data) and ``RNN_0``.

The paper does not describe the network; the recurrent classifier of the authors' notebook
is used (see :class:`logsig_rnn.models.RNNClassifier`), trained for 60 epochs with Adam
(learning rate 1e-3) and batch size 200.
"""
from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from ..data import pendigits as pd_data
from ..data.segmentation import pad_segments_by_index, sequence_features
from ..engine.classification import evaluate_classifier, train_classifier
from ..models import RNNClassifier
from ..signature import signature
from ..utils.misc import save_json, seed_everything
from . import paper


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def load_data(cfg: Dict[str, Any], log: Callable[..., None]) -> Dict[str, Any]:
    root = cfg["data"]["dir"]
    needed = list(pd_data.ORIG_FILES.values()) + list(pd_data.RESAMPLED_FILES.values())
    if not all(os.path.exists(os.path.join(root, name)) for name in needed):
        if not cfg["data"].get("download", True):
            raise FileNotFoundError(f"pen-digit files not found in {root!r} (set data.download=true)")
        log(f"downloading the UCI pen-digit files from {cfg['data'].get('url', pd_data.UCI_BASE_URL)}")
        pd_data.download_pendigits(root, cfg["data"].get("url", pd_data.UCI_BASE_URL))
    train_paths, y_train = pd_data.load_original(root, "train")
    test_paths, y_test = pd_data.load_original(root, "test")
    test8, y_test8 = pd_data.load_resampled(root, "test")
    log(f"pen-digits: {len(train_paths)} training / {len(test_paths)} test trajectories, "
        f"length {min(map(len, train_paths))}..{max(map(len, train_paths))}; 8-point test set {test8.shape}")
    return dict(train_paths=train_paths, y_train=y_train, test_paths=test_paths, y_test=y_test,
                test8=[p for p in test8], y_test8=y_test8)


def sanity_checks(data: Dict[str, Any], log: Callable[..., None]) -> Dict[str, Any]:
    """Compare the loaded data with facts quoted in the paper / the authors' notebook."""
    checks: Dict[str, Any] = {
        "n_train": len(data["train_paths"]),
        "n_test": len(data["test_paths"]),
        "counts_match_uci": len(data["train_paths"]) == pd_data.N_SAMPLES["train"]
        and len(data["test_paths"]) == pd_data.N_SAMPLES["test"],
        "labels_of_8pt_test_match": bool(np.array_equal(data["y_test"], data["y_test8"])),
    }
    lengths = {i: len(data["train_paths"][i]) for i in paper.PENDIGIT_TRAIN_LENGTHS}
    checks["lengths"] = lengths
    checks["lengths_match_notebook"] = lengths == paper.PENDIGIT_TRAIN_LENGTHS
    sig = signature(torch.as_tensor(data["train_paths"][47]), 3).numpy()
    reference = np.array(paper.PENDIGIT_SIG3_SAMPLE47)
    checks["sig3_sample47_max_abs_diff_vs_notebook"] = float(np.abs(sig - reference).max())
    checks["sig3_sample47_matches_notebook"] = bool(np.allclose(sig, reference, atol=1e-6))
    for key, value in checks.items():
        log(f"  check {key}: {value}")
    return checks


def logsig_inputs(
    paths: Sequence[np.ndarray], depth: int, n_segments: int, add_start_point: bool, device: torch.device
) -> Tensor:
    """Log-signature sequence of every trajectory (+ starting points): ``(n, N, F)`` float32."""
    increments, starts = pad_segments_by_index(paths, n_segments)
    feats = sequence_features(increments, depth, kind="logsig", batch_size=2048, device=str(device))
    if add_start_point:
        feats = torch.cat([torch.as_tensor(starts), feats], dim=-1)
    return feats.float()


def fold_raw(padded: np.ndarray, n_segments: int) -> np.ndarray:
    """"Folded raw data" (``RNN_D``): the zero-padded stream cut into ``n_segments`` blocks.

    ``(n, L, 2) -> (n, n_segments, n_input)`` with ``n_input = 2L // n_segments + 1`` rounded
    up to an even number, as in the authors' notebook.
    """
    n = len(padded)
    flat = padded.reshape(n, -1)
    n_input = flat.shape[1] // n_segments + 1
    n_input += n_input % 2
    out = np.zeros((n, n_segments * n_input), dtype=np.float32)
    out[:, : flat.shape[1]] = flat
    return out.reshape(n, n_segments, n_input)


# --------------------------------------------------------------------------------------
# experiment
# --------------------------------------------------------------------------------------
def _fit(
    x_train: Tensor, y_train: Tensor, x_test: Tensor, y_test: Tensor, cfg: Dict[str, Any], seed: int,
    device: torch.device, log: Callable[..., None], lengths: Tuple[Tensor, Tensor] = None,
):
    seed_everything(seed)
    model_cfg = cfg["model"]
    model = RNNClassifier(
        x_train.shape[-1], 10, hidden=model_cfg["hidden"], rnn_type=model_cfg.get("rnn_type", "lstm"),
        bidirectional=model_cfg["bidirectional"], mlp_hidden=model_cfg["mlp_hidden"], dropout=model_cfg["dropout"],
    ).to(device)
    train = {"x": x_train.to(device), "y": y_train.to(device)}
    test = {"x": x_test.to(device), "y": y_test.to(device)}
    if lengths is not None:
        train["lengths"], test["lengths"] = lengths[0].to(device), lengths[1].to(device)
    tcfg = cfg["train"]
    result = train_classifier(
        model, train, test, epochs=tcfg["epochs"], batch_size=tcfg["batch_size"], lr=tcfg["lr"], device=device,
        eval_every=tcfg.get("eval_every", 10), seed=seed, log=log, log_every=tcfg.get("log_every", 20),
    )
    return model, result


def run_pendigits(cfg: Dict[str, Any], out_dir: str, device: torch.device, log: Callable[..., None]) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    data = load_data(cfg, log)
    results: Dict[str, Any] = {"config": cfg, "checks": sanity_checks(data, log), "logsig": {}, "baselines": {}}
    y_train = torch.as_tensor(data["y_train"])
    y_test = torch.as_tensor(data["y_test"])
    ecfg = cfg["eval"]
    rates = [r for r in ecfg["missing_rates"] if r > 0]
    seeds = cfg["train"]["seeds"]
    add_start = cfg["features"].get("add_start_point", True)

    def dropped_sets(repeat: int) -> Dict[float, List[np.ndarray]]:
        rng = np.random.default_rng(1000 + repeat)
        return {rate: pd_data.drop_random_points(data["test_paths"], rate, rng) for rate in rates}

    missing_sets = [dropped_sets(rep) for rep in range(ecfg.get("missing_repeats", 3))]

    # ---------------- Logsig-RNN for every (N, M)
    for n_segments in cfg["features"]["n_segments"]:
        for depth in cfg["features"]["depths"]:
            key = f"N{n_segments}_M{depth}"
            start = time.perf_counter()
            x_train = logsig_inputs(data["train_paths"], depth, n_segments, add_start, device)
            x_test = logsig_inputs(data["test_paths"], depth, n_segments, add_start, device)
            feature_time = time.perf_counter() - start
            x_missing = [
                {rate: logsig_inputs(paths, depth, n_segments, add_start, device) for rate, paths in sets.items()}
                for sets in missing_sets
            ]
            x_down = logsig_inputs(data["test8"], depth, n_segments, add_start, device)
            entry: Dict[str, Any] = {"n_segments": n_segments, "depth": depth, "input_dim": x_train.shape[-1],
                                     "feature_time_s": feature_time, "runs": []}
            for seed in seeds:
                log(f"Logsig-RNN  N={n_segments} M={depth}  (input dim {x_train.shape[-1]}), seed {seed}")
                model, fit = _fit(x_train, y_train, x_test, y_test, cfg, seed, device, log)
                run = {"seed": seed, "test_acc": fit["test_acc"], "train_time_s": fit["train_time_s"],
                       "final_train_acc": fit["final_train_acc"], "missing": {}}
                for rate in rates:
                    accs = [evaluate_classifier(model, {"x": xm[rate], "y": y_test}, device=device)["accuracy"] for xm in x_missing]
                    run["missing"][str(rate)] = float(np.mean(accs))
                run["downsampled_acc"] = evaluate_classifier(model, {"x": x_down, "y": torch.as_tensor(data["y_test8"])}, device=device)["accuracy"]
                entry["runs"].append(run)
                log(f"  -> test acc {run['test_acc'] * 100:.2f}%  missing {{{', '.join(f'{k}: {v * 100:.2f}' for k, v in run['missing'].items())}}}"
                    f"  down-sampled {run['downsampled_acc'] * 100:.2f}%  train time {run['train_time_s']:.1f}s")
            results["logsig"][key] = entry
            save_json(results, os.path.join(out_dir, "pendigits.json"))

    # ---------------- baselines on raw data: RNN_0 (raw stream) and RNN_D (folded raw stream)
    max_len = max(max(map(len, data["train_paths"])), max(map(len, data["test_paths"])))
    raw_train, len_train = pd_data.pad_paths(data["train_paths"], max_len)
    raw_test, len_test = pd_data.pad_paths(data["test_paths"], max_len)
    raw_down, len_down = pd_data.pad_paths(data["test8"], max_len)
    raw_missing = [{rate: pd_data.pad_paths(paths, max_len) for rate, paths in sets.items()} for sets in missing_sets]
    mask = cfg["baseline"].get("mask_padding", False)
    for name in cfg["baseline"]["models"]:
        if name == "rnn0":
            to_x = lambda arr: torch.as_tensor(arr)
        elif name == "rnn_d":
            n_fold = cfg["baseline"]["rnn_d_segments"]
            to_x = lambda arr: torch.as_tensor(fold_raw(arr, n_fold))
        else:
            raise ValueError(f"unknown baseline {name!r}")
        use_len = mask and name == "rnn0"
        entry = {"max_len": int(max_len), "runs": []}
        for seed in cfg["baseline"].get("seeds", seeds):
            log(f"{name} on raw data (input {tuple(to_x(raw_train[:1]).shape[1:])}), seed {seed}")
            lengths = (torch.as_tensor(len_train), torch.as_tensor(len_test)) if use_len else None
            model, fit = _fit(to_x(raw_train), y_train, to_x(raw_test), y_test, cfg, seed, device, log, lengths)
            run = {"seed": seed, "test_acc": fit["test_acc"], "train_time_s": fit["train_time_s"],
                   "final_train_acc": fit["final_train_acc"], "missing": {}}

            def acc(arr: np.ndarray, lens: np.ndarray, labels: Tensor = y_test) -> float:
                batch = {"x": to_x(arr), "y": labels}
                if use_len:
                    batch["lengths"] = torch.as_tensor(lens)
                return evaluate_classifier(model, batch, device=device)["accuracy"]

            for rate in rates:
                run["missing"][str(rate)] = float(np.mean([acc(*rm[rate]) for rm in raw_missing]))
            run["downsampled_acc"] = acc(raw_down, len_down, torch.as_tensor(data["y_test8"]))
            entry["runs"].append(run)
            log(f"  -> test acc {run['test_acc'] * 100:.2f}%  missing {{{', '.join(f'{k}: {v * 100:.2f}' for k, v in run['missing'].items())}}}"
                f"  down-sampled {run['downsampled_acc'] * 100:.2f}%  train time {run['train_time_s']:.1f}s")
        results["baselines"][name] = entry
        save_json(results, os.path.join(out_dir, "pendigits.json"))

    report = format_report(results)
    with open(os.path.join(out_dir, "pendigits.md"), "w", encoding="utf-8") as handle:
        handle.write(report)
    log("\n" + report)
    try:
        plot_figures(results, out_dir)
    except Exception as exc:  # plotting must never invalidate the numbers
        log(f"plotting failed: {exc}")
    return results


# --------------------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------------------
def _mean(entry: Dict[str, Any], field: str, sub: str = None) -> float:
    values = [run[field][sub] if sub is not None else run[field] for run in entry["runs"]]
    return float(np.mean(values))


def format_report(results: Dict[str, Any]) -> str:
    cfg = results["config"]
    depths, segments = cfg["features"]["depths"], cfg["features"]["n_segments"]
    rates = [r for r in cfg["eval"]["missing_rates"] if r > 0]
    base = results["baselines"]
    n_runs = len(next(iter(results["logsig"].values()))["runs"])
    out = [f"Accuracies in % (mean over {n_runs} seed(s)); paper values in brackets.", ""]

    out += ["**Figure 8 -- test accuracy of Logsig-RNN vs degree M and number of segments N**", "",
            "| # Seg (N) | " + " | ".join(f"M={m}" for m in depths) + " |", "|---|" + "---|" * len(depths)]
    for n in segments:
        cells = []
        for m in depths:
            ref = paper.FIG8_APPROX.get(n, {}).get(m)
            ref_txt = f" [{ref:.2f}]" if ref is not None else ""
            cells.append(f"{_mean(results['logsig'][f'N{n}_M{m}'], 'test_acc') * 100:.2f}{ref_txt}")
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    if "rnn0" in base:
        out.append(f"| RNN_0 | {_mean(base['rnn0'], 'test_acc') * 100:.2f} [{paper.TABLE6[0.0]['rnn0']:.2f}] |" + " |" * (len(depths) - 1))
    out.append("")

    n_ref = 4 if 4 in segments else segments[0]
    out += [f"**Table 6 -- accuracy on the test set with missing data, N = {n_ref}**", "",
            "| r | " + " | ".join(f"M={m}" for m in depths) + " | RNN_0 |", "|---|" + "---|" * (len(depths) + 1)]
    for rate in [0.0] + rates:
        cells = []
        for m in depths:
            entry = results["logsig"][f"N{n_ref}_M{m}"]
            value = _mean(entry, "test_acc") if rate == 0 else _mean(entry, "missing", str(rate))
            ref = paper.TABLE6.get(rate, {}).get(f"M{m}") if n_ref == 4 else None
            cells.append(f"{value * 100:.2f}" + (f" [{ref:.2f}]" if ref is not None else ""))
        if "rnn0" in base:
            value = _mean(base["rnn0"], "test_acc") if rate == 0 else _mean(base["rnn0"], "missing", str(rate))
            ref = paper.TABLE6.get(rate, {}).get("rnn0")
            cells.append(f"{value * 100:.2f}" + (f" [{ref:.2f}]" if ref is not None else ""))
        else:
            cells.append("-")
        out.append(f"| {rate:.0%} | " + " | ".join(cells) + " |")
    out.append("")

    out += ["**Figure 9 -- accuracy of the trained models on the test set down-sampled to 8 points**", "",
            "| # Seg (N) | " + " | ".join(f"M={m}" for m in depths) + " |", "|---|" + "---|" * len(depths)]
    for n in segments:
        cells = []
        for m in depths:
            ref = paper.FIG9_APPROX.get(n, {}).get(m)
            cells.append(f"{_mean(results['logsig'][f'N{n}_M{m}'], 'downsampled_acc') * 100:.2f}" + (f" [~{ref:.0f}]" if ref is not None else ""))
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    if "rnn0" in base:
        out.append(f"| RNN_0 | {_mean(base['rnn0'], 'downsampled_acc') * 100:.2f} [<13.5] |" + " |" * (len(depths) - 1))
    out.append("")

    key = f"N{n_ref}_M4" if f"N{n_ref}_M4" in results["logsig"] else next(iter(results["logsig"]))
    t_logsig = _mean(results["logsig"][key], "train_time_s")
    out += ["**Training time (60 epochs)**", "", "| Model | time (s) | Logsig-RNN time / model time | Paper |", "|---|---|---|---|",
            f"| Logsig-RNN ({key}) | {t_logsig:.1f} | 100% | |"]
    for name, ref in (("rnn_d", "30%"), ("rnn0", "3%")):
        if name in base:
            t = _mean(base[name], "train_time_s")
            out.append(f"| {name.upper()} | {t:.1f} | {t_logsig / t:.0%} | {ref} |")
    return "\n".join(out) + "\n"


def plot_figures(results: Dict[str, Any], out_dir: str) -> None:
    """Figure 8 and Figure 9 as PNG files."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = results["config"]
    depths, segments = cfg["features"]["depths"], cfg["features"]["n_segments"]
    styles = {2: ("tab:blue", "o"), 4: ("tab:red", "D"), 8: ("gold", "^")}
    for field, name, title in (
        ("test_acc", "figure8_accuracy.png", "Accuracy of Logsig-RNN on the testing set"),
        ("downsampled_acc", "figure9_downsampled.png", "Trained models on the down-sampled test set (8 points)"),
    ):
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for n in segments:
            color, marker = styles.get(n, (None, "s"))
            ax.plot(depths, [_mean(results["logsig"][f"N{n}_M{m}"], field) * 100 for m in depths],
                    marker=marker, color=color, label=f"# Seg={n}")
        if "rnn0" in results["baselines"]:
            ax.plot(depths, [_mean(results["baselines"]["rnn0"], field) * 100] * len(depths), color="tab:green", label="RNN_0")
        ax.set_xlabel("Degree of Log-signature (M)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xticks(depths)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, name), dpi=150)
        plt.close(fig)
