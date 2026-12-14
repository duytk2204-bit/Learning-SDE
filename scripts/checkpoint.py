"""Run on the Colab VM to collect only completed results, excluding weights."""
from pathlib import Path
import os
import zipfile
import json
import csv, io

base = Path("/content/replication")
with zipfile.ZipFile("/content/sde-checkpoint.zip","w",zipfile.ZIP_DEFLATED) as z:
    for name in ("outputs","results-quick","results","results-paper"):
        for p in (base/name).rglob("*"):
            if not p.is_file() or (name=="outputs" and p.suffix not in {".json",".complete"}):
                continue
            content=p.read_bytes()
            if p.suffix==".json":
                try:
                    json.loads(content)
                except ValueError:
                    continue
            z.writestr(p.relative_to(base).as_posix(),content)
    part=base/"outputs/pen/bang6_N4.json.part"
    if part.is_file():
        try:
            saved=json.loads(part.read_text())
            z.writestr("partial-4.2.json", json.dumps(saved,indent=2))
            print("DEGREES",list(saved["bac"]))
        except ValueError:
            pass
    for name in ("train","long","author","follow"):
        f=Path("/content")/(name+".log")
        if f.exists():
            with f.open("rb") as stream:
                stream.seek(max(0,f.stat().st_size-4096))
                tail=stream.read()
            print(name,tail[-180:].decode(errors="replace"))
            z.writestr("logs/"+name+".txt",tail)
    t=base/"outputs/table2_T1/table2.json"
    if t.exists():
        new=json.loads(t.read_text())["regimes"]
        old=json.loads((base/"data/table2_T1/table2.json").read_text())["regimes"]
        output=io.StringIO()
        writer=csv.writer(output)
        writer.writerow(["regime","model","seed","reference_x1e6","rerun_x1e6","delta_x1e6"])
        for reg,models in new.items():
            for model,cell in models.items():
                for i,run in enumerate(cell.get("runs",[])):
                    x=old[reg][model]["runs"][i]["test_mse"]*1e6
                    y=run["test_mse"]*1e6
                    writer.writerow([reg,model,run.get("seed",i),x,y,y-x])
        z.writestr("partial-3.9.csv",output.getvalue())
        print("RUNS",len(output.getvalue().splitlines())-1)
    print("CHECKPOINT",len(z.namelist()))
    if (base/"results/verification.csv").exists():
        print("REPORT_READY")
