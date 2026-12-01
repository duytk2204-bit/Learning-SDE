"""Train one skeleton model (action / gesture recognition) from a YAML configuration.

    python scripts/train.py --config configs/chalearn2013/pt_logsig_rnn.yaml
    python scripts/train.py --config configs/ntu120/pt_logsig_lstm.yaml --set dataset.protocol=xset
    python scripts/train.py --config configs/smoke/synthetic_skeleton.yaml      # no data needed

Every seed listed in ``train.seeds`` is trained; checkpoints, the training history and
the metrics are written to ``outputs/runs/<dataset>/<model>_<hash>/seed<k>/``.
"""
import argparse

import _bootstrap  # noqa: F401

from logsig_rnn.experiments.skeleton import run_config
from logsig_rnn.utils import Logger, environment_info, get_device, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force", action="store_true", help="retrain even if a cached result exists")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    device = get_device(args.device)
    log = Logger()
    log(f"device {device} | {environment_info()}")
    summary = run_config(cfg, device, log, force=args.force)
    log(f"test accuracy: {summary['test_acc_mean'] * 100:.2f}% +- {summary['test_acc_std'] * 100:.2f} over {summary['n_runs']} run(s)")


if __name__ == "__main__":
    main()
