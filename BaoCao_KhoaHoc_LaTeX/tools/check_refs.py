"""List labels that are referenced but not defined (and unused citations keys) in the report."""
import glob
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = re.compile(r"\\(?:eq)?ref\{([^}]*)\}")
LABEL = re.compile(r"\\label\{([^}]*)\}")
CITE = re.compile(r"\\cite(?:\[[^\]]*\])?\{([^}]*)\}")
BIB = re.compile(r"\\bibitem\{([^}]*)\}")

refs, labels, cites, bib = set(), set(), set(), set()
for path in glob.glob(os.path.join(HERE, "sections", "*.tex")) + [os.path.join(HERE, "main.tex")]:
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    refs |= set(REF.findall(text))
    labels |= set(LABEL.findall(text))
    for group in CITE.findall(text):
        cites |= {c.strip() for c in group.split(",")}
    bib |= set(BIB.findall(text))
print("undefined labels:", sorted(refs - labels))
print("citations without bibitem:", sorted(cites - bib))
print("bibitems never cited:", sorted(bib - cites))
