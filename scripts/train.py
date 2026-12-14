"""Recompute SDE experiments and paired Pen-Digit runs. Resume from outputs/."""
import json
import os
import shutil
import statistics
from pathlib import Path

import _bootstrap
import torch
import numpy as np
import seminar
from logsig_rnn import pen
from logsig_rnn.experiments.sde import run_table2

OUT = Path("outputs")
PEN = Path("data/pen")


def train_pen():
    tr, y = pen.load_pendigits_orig(PEN / "pendigits-orig.tra")
    te, z = pen.load_pendigits_orig(PEN / "pendigits-orig.tes")
    assert (len(y), len(z)) == (7494, 3498)
    rates = (0., .1, .2, .3)
    folder = OUT / "pen"
    folder.mkdir(parents=True, exist_ok=True)
    result = {"c": {"n_tr": len(y), "n_te": len(z)}, "c_zero": {}}

    def chunks(fn, data, drop, *args):
        return [fn(data[i:i+500], drop, 777+i if data is te else 0, *args)
                for i in range(0, len(data), 500)]

    def fit(key, train, tests, raw=False):
        values = []
        for seed in range(3):
            path = folder / f"{key}-{seed}.json"
            if not path.exists():
                print("Pen-Digit", key, seed, flush=True)
                row = pen.pen_classifier_job(train,y,tests,z,seed=seed,raw=raw)
                path.write_text(json.dumps(row),encoding="utf8")
            values.append(json.loads(path.read_text())["acc"])
        for r, scores in zip(rates,zip(*values)):
            label = f"bỏ {round(100*r)}%"
            dest = result["c_zero" if key=="zero" else "c"]
            dest[label if key=="zero" else f"{key}, {label}"] = {
                "nhom":statistics.mean(scores), "nhom_sd":statistics.stdev(scores),
                "values":scores}

    datasets = [(tr,0.)]+[(te,r) for r in rates]
    sig = [np.concatenate(chunks(pen.pen_sig_job,d,r,4,6)) for d,r in datasets]
    for m in range(2,7):
        size = sum(3**i for i in range(1,m+1))
        features = [pen.sig_to_logsig_d(x[...,:size],3,m) for x in sig]
        fit(str(m),features[0],features[1:])
    del sig, features
    idx = [np.concatenate(chunks(pen.pen_logsig_job,d,r,4,4,False)) for d,r in datasets]
    fit("M4_chi_so",idx[0],idx[1:])
    paths = [sum(chunks(pen.pen_paths,d,r),[]) for d,r in datasets]
    fit("RNN0",paths[0],paths[1:],True)
    xy = [[p[:,1:] for p in group] for group in paths]
    fit("RNN0_xy",xy[0],xy[1:],True)
    fit("zero",xy[0],[sum(chunks(pen.pen_zero_fill,te,r),[]) for r in rates],True)
    (folder/"paired.json").write_text(json.dumps(result,indent=2),encoding="utf8")


def main():
    device = torch.device("cuda")
    assert "T4" in torch.cuda.get_device_name(), "T4 required"
    print(torch.cuda.get_device_name(), torch.__version__, np.__version__, flush=True)
    analytic = OUT/"seminar/analytic"
    analytic.mkdir(parents=True,exist_ok=True)
    config = json.loads(Path("configs/table2.json").read_text())
    run_table2(config,str(OUT/"table2_T1"),device,print,resume=True)
    for name, fn in seminar.ea.ANALYTIC.items():
        path = analytic/(name+".json")
        marker = path.with_suffix(".complete")
        if not marker.exists():
            print("Analytic",name,flush=True)
            fn(str(analytic),device)
        json.loads(path.read_text(encoding="utf8"))
        marker.touch()
    jobs = seminar._jobs(seminar.ALL_JOBS)
    result = seminar.run_jobs(jobs,workers=int(os.getenv("WORKERS","1")))
    if result["failures"] or any(seminar.pending_seeds(j,seminar.ROOT) for j in jobs):
        raise RuntimeError("Incomplete SDE runs. Inspect failures and resume with --train.")
    seminar.et.write_summaries(seminar.ROOT)
    seminar.ext.write_ext_summary(seminar.ROOT)
    seminar.eh.write_followup_summary(seminar.ROOT)
    seminar.eg.write_general_summary(seminar.ROOT)
    train_pen()
    shutil.copyfile("data/demo.json",OUT/"demo.json")


if __name__ == "__main__":
    main()
