"""Print the PDF outline (level <= 2) or render pages of a PDF to PNG files.

    python render_pages.py main.pdf toc
    python render_pages.py main.pdf 12 13 14 --out <dir> [--dpi 90]
"""
import argparse
import os

import fitz

parser = argparse.ArgumentParser()
parser.add_argument("pdf")
parser.add_argument("pages", nargs="+")
parser.add_argument("--out", default=".")
parser.add_argument("--dpi", type=int, default=90)
args = parser.parse_args()
doc = fitz.open(args.pdf)
if args.pages == ["toc"]:
    for level, title, page in doc.get_toc():
        if level <= 2:
            print(f"{page:4d} {'  ' * (level - 1)}{title[:80]}")
else:
    os.makedirs(args.out, exist_ok=True)
    for p in args.pages:
        pix = doc[int(p) - 1].get_pixmap(dpi=args.dpi)
        path = os.path.join(args.out, f"page_{int(p):03d}.png")
        pix.save(path)
        print(path)
