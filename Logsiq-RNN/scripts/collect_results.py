"""Copy the result tables / figures of finished experiments into ``results/``.

    python scripts/collect_results.py                 # from outputs/
    python scripts/collect_results.py --from outputs/colab

Only light-weight artefacts are copied (Markdown tables, JSON metrics, PNG figures, logs);
checkpoints and data stay in ``outputs/``.
"""
import argparse
import os
import shutil

import _bootstrap  # noqa: F401

TARGETS = [
    "table2", "table2_ito", "table2_T1", "sde_grid", "table3", "table3_body_frame",
    "table4", "table5", "table4_interleaved", "table5_interleaved", "table4_official", "table5_official", "table5_M4",
    "pendigits", "figures",
]
EXTENSIONS = (".md", ".json", ".png", ".txt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="source", default="outputs")
    parser.add_argument("--to", dest="target", default="results")
    args = parser.parse_args()
    copied = 0
    for name in TARGETS:
        folder = os.path.join(args.source, name)
        if not os.path.isdir(folder):
            continue
        os.makedirs(os.path.join(args.target, name), exist_ok=True)
        for file in sorted(os.listdir(folder)):
            if file.endswith(EXTENSIONS):
                shutil.copy2(os.path.join(folder, file), os.path.join(args.target, name, file))
                copied += 1
        print(f"{name}: copied to {os.path.join(args.target, name)}")
    print(f"{copied} files copied")


if __name__ == "__main__":
    main()
