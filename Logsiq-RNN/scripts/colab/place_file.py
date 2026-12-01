"""Copy a file inside the Colab VM, creating the folders of the destination.

    python scripts/colab/launch.py upload data/chalearn2013/chalearn2013_39f.npz /content/chalearn2013_39f.npz
    python scripts/colab/launch.py run -- scripts/colab/place_file.py /content/chalearn2013_39f.npz \
        data/chalearn2013/chalearn2013_39f.npz "&&" scripts/reproduce.py table4

``launch.py upload`` can only write into folders that already exist on the VM (``/content``
always does); this is the second half of bringing a data file to its place in the project.
"""
import argparse
import os
import shutil


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("destination", help="relative paths are taken from the project directory")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.destination)), exist_ok=True)
    shutil.copyfile(args.source, args.destination)
    print(f"{args.source} -> {args.destination} ({os.path.getsize(args.destination) / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
