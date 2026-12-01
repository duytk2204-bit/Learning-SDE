"""Reproduce the tables and figures of the paper.

    python scripts/reproduce.py <target> [--config FILE] [--set key=value ...] [--device cuda]

Targets
-------
table2            Section 5.1   synthetic SDE data (RNN_0 / Sig-OLR / Sig-RNN / Logsig-RNN)
sde_grid          (extra)       Logsig-RNN error vs degree M and number of segments N
table3            Section 5.2   NTU RGB+D 120 (LSTM / PT + LSTM / PT + Logsig + LSTM)
table4            Section 5.3   Chalearn 2013 (RNN_0 and PT-Logsig-RNN, with / without augmentation)
table5            Section 5.3   Chalearn 2013 robustness to missing frames (M = 2, 3, 4 vs RNN_0)
pendigits         Appendix D.1  UCI pen-digits: Figure 8, Table 6, Figure 9
figures           Section 2.3 / Appendix A.3   Figures 2, 4, 5, 6 (properties of the log-signature)
table7            Appendix D.2  print the architecture of the action recognition model

Results are written to ``outputs/<target>/`` (JSON + Markdown).
"""
import argparse
import os

import _bootstrap  # noqa: F401

from logsig_rnn.utils import Logger, environment_info, get_device, load_config

DEFAULT_CONFIGS = {
    "table2": "configs/sde/table2.yaml",
    "sde_grid": "configs/sde/table2.yaml",
    "table3": "configs/ntu120/table3.yaml",
    "table4": "configs/chalearn2013/table4.yaml",
    "table5": "configs/chalearn2013/table5.yaml",
    "pendigits": "configs/pendigits/default.yaml",
    "figures": "configs/pendigits/default.yaml",
    "table7": "configs/ntu120/pt_logsig_lstm.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", choices=sorted(DEFAULT_CONFIGS))
    parser.add_argument("--config", default=None, help="YAML config (default depends on the target)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--out", default=None, help="output directory (default outputs/<target>)")
    parser.add_argument("--resume", action="store_true", help="table2: reuse the runs already in the output directory")
    args = parser.parse_args()

    config_path = args.config or DEFAULT_CONFIGS[args.target]
    cfg = load_config(config_path, args.set)
    cfg["_dir"] = os.path.dirname(os.path.abspath(config_path))  # suite files refer to sibling configs
    out_dir = args.out or os.path.join("outputs", args.target)
    device = get_device(args.device)
    log = Logger(os.path.join(out_dir, "log.txt"))
    log(f"target {args.target} | device {device} | {environment_info()}")

    if args.target == "table2":
        from logsig_rnn.experiments.sde import run_table2

        run_table2(cfg, out_dir, device, log, resume=args.resume)
    elif args.target == "sde_grid":
        from logsig_rnn.experiments.sde import run_grid

        run_grid(cfg, out_dir, device, log)
    elif args.target == "pendigits":
        from logsig_rnn.experiments.pendigits import run_pendigits

        run_pendigits(cfg, out_dir, device, log)
    elif args.target == "figures":
        from logsig_rnn.experiments.figures import run_figures

        run_figures(cfg, out_dir, log)
    elif args.target in ("table3", "table4", "table5"):
        from logsig_rnn.experiments import skeleton

        getattr(skeleton, f"run_{args.target}")(cfg, out_dir, device, log)
    elif args.target == "table7":
        from logsig_rnn.experiments.skeleton import print_architecture

        print_architecture(cfg, log)


if __name__ == "__main__":
    main()
