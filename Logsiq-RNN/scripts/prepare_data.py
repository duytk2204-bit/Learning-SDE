"""Prepare the data sets used in the paper.

    python scripts/prepare_data.py sde            [--config configs/sde/table2.yaml]
    python scripts/prepare_data.py pendigits      [--dir data/pendigits]
    python scripts/prepare_data.py chalearn2013   --train-dir DIR (--val-dir DIR [--val-labels DIR] | --holdout-fraction F)
                                                  [--out FILE]
    python scripts/prepare_data.py ntu120         --raw-dir DIR [--raw-dir DIR ...] [--out DIR]

* ``sde``: simulates the synthetic data of Section 5.1 (also done on the fly by
  ``reproduce.py table2``).
* ``pendigits``: downloads the four UCI pen-digit files (about 3 MB) and decompresses them.
* ``chalearn2013``: reads the ``Sample*.zip`` archives (or extracted ``*_data.mat`` files) of
  the Chalearn 2013 multi-modal gesture challenge found under ``--train-dir`` / ``--val-dir``
  and writes the pre-processed 39-frame skeleton clips.  The archives have to be obtained
  from the challenge organisers (ChaLearn LAP / Kaggle "Multi-modal Gesture Recognition").
  The validation sessions carry no labels; ``--val-labels`` is the extracted ``labels.tar.gz``
  of the organisers (one ``SampleXXXXX.txt`` per session).
* ``ntu120``: converts the ``*.skeleton`` files of NTU RGB+D 120 (request them at
  https://rose1.ntu.edu.sg/dataset/actionRecognition) into arrays of shape (72, 25, 6).
"""
import argparse

import _bootstrap  # noqa: F401

from logsig_rnn.utils import Logger, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="dataset", required=True)

    p = sub.add_parser("sde")
    p.add_argument("--config", default="configs/sde/table2.yaml")
    p.add_argument("--set", nargs="*", default=[])

    p = sub.add_parser("pendigits")
    p.add_argument("--dir", default="data/pendigits")

    p = sub.add_parser("chalearn2013")
    p.add_argument("--train-dir", required=True)
    p.add_argument("--val-dir", default=None, help="validation sessions (the protocol of the paper)")
    p.add_argument("--val-labels", default=None,
                   help="folder with the label files SampleXXXXX.txt of the validation sessions "
                        "(they are distributed without labels; the organisers published labels.tar.gz)")
    p.add_argument("--holdout-fraction", type=float, default=None,
                   help="without labelled validation data: test on this fraction of the training sessions")
    p.add_argument("--holdout-mode", default="last", choices=["last", "interleaved"],
                   help="last: the last sessions (people not seen in training); "
                        "interleaved: every k-th session (other recordings of the same people)")
    p.add_argument("--out", default="data/chalearn2013/chalearn2013_39f.npz")
    p.add_argument("--frames", type=int, default=39)
    p.add_argument("--normalize", default="max_abs", choices=["max_abs", "none"])

    p = sub.add_parser("ntu120")
    p.add_argument("--raw-dir", action="append", required=True)
    p.add_argument("--out", default="data/ntu120")
    p.add_argument("--frames", type=int, default=72)
    p.add_argument("--normalize", nargs="+", default=["max_abs"], choices=["max_abs", "body_frame", "none"],
                   help="one name -> written to --out; several names -> one data set per name in <out>_<name>")
    p.add_argument("--ignore-file", default=None, help="list of samples with missing skeletons")
    p.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()
    log = Logger()
    if args.dataset == "sde":
        from logsig_rnn.experiments.sde import get_dataset

        get_dataset(load_config(args.config, args.set), log)
    elif args.dataset == "pendigits":
        from logsig_rnn.data import pendigits

        pendigits.download_pendigits(args.dir)
        for split in ("train", "test"):
            paths, labels = pendigits.load_original(args.dir, split)
            log(f"pendigits {split}: {len(paths)} trajectories (expected {pendigits.N_SAMPLES[split]})")
    elif args.dataset == "chalearn2013":
        from logsig_rnn.data.chalearn2013 import prepare_chalearn2013

        if (args.val_dir is None) == (args.holdout_fraction is None):
            parser.error("chalearn2013 needs exactly one of --val-dir and --holdout-fraction")
        if args.val_labels and args.val_dir is None:
            parser.error("--val-labels belongs to the sessions of --val-dir")
        prepare_chalearn2013(args.train_dir, args.val_dir, args.out, args.frames, args.normalize,
                             args.holdout_fraction, args.holdout_mode, args.val_labels)
    elif args.dataset == "ntu120":
        from logsig_rnn.data.ntu120 import prepare_ntu120

        normalize = args.normalize[0] if len(args.normalize) == 1 else args.normalize
        prepare_ntu120(args.raw_dir, args.out, args.frames, normalize, args.ignore_file, args.workers)


if __name__ == "__main__":
    main()
