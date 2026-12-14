"""Integrity and report regression tests without optional training libraries."""
import ast
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

out = Path(sys.argv[1])
tables = {f"{c}.{i}" for c,n in [(2,3),(3,63),(4,4)] for i in range(1,n+1)}
figures = {"2.1"} | {f"3.{i}" for i in range(1,17)}
for folder in ("src","scripts","tests"):
    for file in Path(folder).rglob("*.py"):
        ast.parse(file.read_text(encoding="utf8"), filename=str(file))
index = (out/"index.html").read_text(encoding="utf8")
assert index.count("<details ") == 87
for key in figures:
    path = out/"figures"/(key+".svg")
    root = ET.parse(path).getroot()
    assert root.tag.endswith("svg") and f'figure_{key}' in index
    if key not in ("2.1","3.1"):
        assert len(root.findall(".//{*}title")) >= 5
for key in tables:
    path = out/"tables"/(key+".csv")
    assert f'table_{key}' in index
    assert r"\toprule" in path.with_suffix(".tex").read_text(encoding="utf8")
    with path.open(encoding="utf-8-sig",newline="") as file:
        rows = list(csv.reader(file,delimiter=";"))
    assert len(rows)>=3 and not any("nan" in cell.lower().split() for row in rows for cell in row),key
    if key=="3.50":
        assert len(rows)==20 and all("--" not in r[2:8] for r in rows[1:19])
if out.name=="results-paper":
    for key, value in {"3.9":"11,03 ± 1,57","3.11":"76,89 ± 20,00","3.24":"232,31%",
                       "3.32":"9,48 / 9,48","3.50":"6.478,5","3.56":"0,913",
                       "4.2":"97,00;97,02;96,28;94,98","4.3":"98,23 ± 0,35"}.items():
        assert value in (out/"tables"/(key+".csv")).read_text(encoding="utf-8-sig"),key
print("OK · 70 bảng CSV/LaTeX · 17 hình SVG · index.html")
