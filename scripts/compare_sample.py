"""Report actual differences without imposing a statistical threshold."""
import csv
import json
from pathlib import Path
from statistics import mean
import math
import torch
import numpy as np
import sys
import scipy

def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))

rows=[]
def add(table,key,old,new):
    assert math.isfinite(new)
    digits=1 if table=="3.50" else 2
    rows.append([table,key,old,new,new-old,digits,round(old,digits)==round(new,digits)])

base=Path("validation")
ref=read("data/seminar/summary/main.json")["clean"]
for model in ("sig_olr","sig_rnn","logsig_rnn","rnn0","lstm0"):
    file=base/"official/runs/main/clean"/model/"seed0.json"
    run=read(file)
    cell=ref[model]
    add("3.11",model+"/seed0",cell["values"][cell["seeds"].index(0)],run["test_mse"]*1e6)
path=Path("outputs/table2_T1/table2.json")
if path.exists():
    original=read("data/table2_T1/table2.json")["regimes"]
    for reg,models in read(path)["regimes"].items():
        for model,cell in models.items():
            for run in cell.get("runs",[]):
                seed=run["seed"]
                old=original[reg][model]["runs"][seed]["test_mse"]
                add("3.9",f"{reg}/{model}/{seed}",old*1e6,run["test_mse"]*1e6)
folder=Path("outputs/seminar/runs/ext_ou_pi/clean/rnn0_steps500")
if all((folder/f"seed{i}.json").exists() for i in range(3)):
    steps=read("data/seminar/summary/ext.json")["ou_pi"]["steps"]
    add("3.50","ou_pi/rnn0/K500",steps["rnn0"][steps["K"].index(500)]["mean"],
        mean(read(folder/f"seed{i}.json")["test_mse"] for i in range(3))*1e6)
path=Path("outputs/pen/bang6_N4.json")
if not path.exists():
    path=path.with_suffix(".json.part")
if path.exists():
    for key,cell in read(path)["bac"].items():
        orig=read("data/pen/bang6_N4.json")["bac"][key]
        for rate in (0,10,20,30):
            get=lambda c:100*(mean(c[f"acc_{rate}"]) if rate else c["acc_0"])
            add("4.2",f"degree{key}/drop{rate}",get(orig),get(cell))
with (base/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f)
    w.writerow(["table","case","archive","rerun","delta","decimals","same_rounded"])
    w.writerows(rows)
info={"python":sys.version.split()[0],"scipy":scipy.__version__,"gpu":torch.cuda.get_device_name(),"torch":torch.__version__,"numpy":np.__version__,
      "smoke_checks":len(read("results-quick/reduced.json")),"comparisons":len(rows),
      "same_rounded":sum(row[-1] for row in rows)}
(base/"summary.json").write_text(json.dumps(info,indent=2))
print(info)

# Compare only reproducible statistics with the same sample sizes and definitions.
with (base/'analytic.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['source','key','archive','rerun','difference','close_1e-7'])
    def compare(name,key,a,b):
        if isinstance(b,dict):
            for k,v in b.items():
                compare(name,key+'/'+k,a[k],v)
        elif isinstance(b,(int,float)) and isinstance(a,(int,float)):
            assert math.isfinite(b)
            w.writerow([name,key,a,b,b-a,math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-10)])
    for name,fields in {
        'baselines':['labels','constant','poly_wt'],
        'counterexample':['ablation'],
        'properties':['distortion'],
        'interpolation':['rms','theory'],
        'geometry':['dose','mechanism'],
        'truncation':['cells','rank'],
        'olr_floor':['convergence']
    }.items():
        prior=read('data/seminar/analytic/'+name+'.json')
        current=read('results-quick/analytic/'+name+'.json')
        for field in fields:
            compare(name,field,prior[field],current[field])
