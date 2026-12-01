"""Evaluate a trained skeleton model, optionally with missing frames (Table 5 protocol).

    python scripts/evaluate.py --run-dir outputs/runs/chalearn2013/pt_logsig_rnn_ab12cd34/seed0
    python scripts/evaluate.py --run-dir ... --checkpoint best --missing-rates 0.1 0.2 0.3 0.5
"""
import argparse
import os

import _bootstrap  # noqa: F401
import numpy as np
import torch

from logsig_rnn.data.skeleton import zero_frames
from logsig_rnn.engine import evaluate_classifier
from logsig_rnn.experiments.skeleton import load_skeleton_data
from logsig_rnn.models import build_skeleton_model
from logsig_rnn.utils import Logger, get_device, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="directory written by scripts/train.py")
    parser.add_argument("--checkpoint", default="final", choices=["final", "best"],
                        help="final = end of training (reported numbers); best = best training accuracy")
    parser.add_argument("--missing-rates", nargs="*", type=float, default=[])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    log = Logger()
    cfg = load_config(os.path.join(args.run_dir, "config.yaml"))
    device = get_device(args.device)
    _, test, shape = load_skeleton_data(cfg["dataset"], log)
    model = build_skeleton_model(cfg["model"], *shape).to(device)
    name = "model_final.pt" if args.checkpoint == "final" else "model_best_train_acc.pt"
    model.load_state_dict(torch.load(os.path.join(args.run_dir, name), map_location=device))
    metrics = evaluate_classifier(model, test, device=device)
    log(f"test accuracy: {metrics['accuracy'] * 100:.2f}%  (loss {metrics['loss']:.4f})")
    for rate in args.missing_rates:
        accs = []
        for rep in range(args.repeats):
            generator = torch.Generator().manual_seed(10_000 * rep + int(rate * 1000))
            accs.append(evaluate_classifier(model, test, device=device, transform=lambda x: zero_frames(x, rate, generator))["accuracy"])
        log(f"  {rate:.0%} of the frames set to zero: {np.mean(accs) * 100:.2f}%")


if __name__ == "__main__":
    main()
