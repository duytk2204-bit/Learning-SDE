"""Compact text dump of the seminar results, used while writing the analysis.

    python tools/print_summary.py --seminar <...>/results/seminar [--extra <dir>] [section ...]

Sections: clean imputation6 imputation9 dose rate mechanism steps denoise grid analytic extra
"""
import argparse
import json
import os
import sys

MODELS = ["rnn0", "lstm0", "sig_olr", "sig_rnn", "logsig_rnn"]
SHORT = {"rnn0": "RNN0", "lstm0": "LSTM0", "sig_olr": "OLR", "sig_rnn": "Sig", "logsig_rnn": "Logsig"}


def f(c, key="mean", d=2):
    if not c or not c.get("n"):
        return "--"
    v = c.get(key)
    return "--" if v is None else f"{v:.{d}f}"


def ms(c):
    if not c or not c.get("n"):
        return "--"
    return f"{c['mean']:.2f}" + (f"±{c['std']:.2f}" if c["n"] > 1 else "")


def star(c):
    p, ph = c.get("p"), c.get("p_holm")
    return "**" if ph is not None and ph == ph and ph < 0.05 else ("*" if p is not None and p == p and p < 0.05 else "")


def show_clean(main):
    print("== clean (mean±sd, n, steps, train mse, reached, time)")
    for k, c in main["clean"].items():
        print(f"  {k:20s} {ms(c):>16s} n={c.get('n')} steps={f(c, 'steps_mean', 0)} train={f(c, 'train_mse_mean')} "
              f"reached={c.get('reached')} t={f(c, 'train_time_mean', 0)}s min={f(c, 'min')} max={f(c, 'max')}")


def show_imputation(main, key):
    print(f"== {key}: ratio vs clean [p, p_holm]")
    tab = main[key]
    variants = sorted({v for m in MODELS for v in tab.get(m, {})})
    for v in variants:
        cells = []
        for m in MODELS:
            c = tab[m].get(v, {})
            cells.append(f"{SHORT[m]}={ms(c)}({c.get('ratio', float('nan')):.2f}{star(c)})" if c.get("n") else f"{SHORT[m]}=--")
        print(f"  {v:28s} " + " ".join(cells))


def show_dose(main):
    d = main["dose"]
    print("== dose: retrain mean / frozen mean")
    for i, s in enumerate(d["levels"]):
        print(f"  s={s:<5g} " + " ".join(f"{SHORT[m]}={f(d['retrain'][m][i])}/{f(d['frozen'][m][i])}" for m in MODELS))
    print("  threshold:", json.dumps(d["threshold"]))


def show_rate(main):
    r = main["rate"]
    print("== rate: a / b / frozen_a / frozen_b / c(endonly frozen)")
    for i, rate in enumerate(r["rates"]):
        print(f"  r={rate:<4g} info={json.dumps(r['info'].get(f'{rate:g}', {}))}")
        for m in MODELS:
            print(f"     {SHORT[m]:6s} a={f(r['a'][m][i])} b={f(r['b'][m][i])} fa={f(r['frozen_a'][m][i])} "
                  f"fb={f(r['frozen_b'][m][i])} c={f(r['c'][m][i])}")


def show_mechanism(main):
    print("== mechanism")
    for v, row in main["mechanism"].items():
        print(f"  {v:24s} " + " ".join(f"{SHORT[m]}={ms(row.get(m, {}))}{star(row.get(m, {}))}" for m in MODELS))


def show_steps(main):
    st = main["steps"]
    print("== steps K: mean±sd (train mse, time)")
    for i, k in enumerate(st["K"]):
        print(f"  K={k:<5d} " + " ".join(f"{SHORT[m]}={ms(st['clean'][m][i])} (tr {f(st['clean'][m][i], 'train_mse_mean')}, "
                                         f"{f(st['clean'][m][i], 'train_time_mean', 0)}s, steps {f(st['clean'][m][i], 'steps_mean', 0)})"
                                         for m in ("rnn0", "lstm0")))
    for m in ("rnn0", "lstm0"):
        for v, c in st["missing"][m].items():
            print(f"  {SHORT[m]} {v:30s} {ms(c)}")


def show_denoise(main):
    print("== denoise (info s, q)")
    for v, row in main["denoise"].items():
        info = row.get("sig_olr", {}).get("info", {})
        print(f"  {v:24s} s^={info.get('s')} q^={info.get('q')} " +
              " ".join(f"{SHORT[m]}={ms(row.get(m, {}))}" for m in ("sig_olr", "sig_rnn", "logsig_rnn")))


def show_grid(grid):
    print("== grid (mean over seeds)")
    for T in ("1", "10"):
        for model, mlist in (("logsig_rnn", range(1, 6)), ("sig_rnn", range(2, 6))):
            print(f"  T={T} {model}")
            for n in grid["N"]:
                cells = [grid["cells"].get(f"T{T}|{model}|N{n}|m{m}") for m in mlist]
                print(f"    N={n:<3d} " + " ".join(f"m{m}={c['mean']:.2f}(n{c['n']},tr{c.get('train_mse_mean', 0):.2f})" if c else f"m{m}=--"
                                             for m, c in zip(mlist, cells)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seminar", required=True)
    parser.add_argument("--extra", default=None)
    parser.add_argument("sections", nargs="*")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    want = set(args.sections) or {"clean", "imputation6", "imputation9", "dose", "rate", "mechanism", "steps", "denoise", "grid"}
    path = os.path.join(args.seminar, "summary", "main.json")
    if os.path.exists(path):
        main_s = json.load(open(path, encoding="utf-8"))
        for name, fn in (("clean", show_clean), ("dose", show_dose), ("rate", show_rate), ("mechanism", show_mechanism),
                         ("steps", show_steps), ("denoise", show_denoise)):
            if name in want:
                fn(main_s)
        for key in ("imputation6", "imputation9"):
            if key in want:
                show_imputation(main_s, key)
    path = os.path.join(args.seminar, "summary", "grid.json")
    if "grid" in want and os.path.exists(path):
        show_grid(json.load(open(path, encoding="utf-8")))


if __name__ == "__main__":
    main()
