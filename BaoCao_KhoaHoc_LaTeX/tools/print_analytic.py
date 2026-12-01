"""Compact dump of the analytic results (properties, baselines, counterexample, interpolation, truncation, olr_floor)."""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
root = sys.argv[1]
want = set(sys.argv[2:])


def load(name):
    path = os.path.join(root, f"{name}.json")
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


b = load("baselines")
if b and (not want or "baselines" in want):
    print("== baselines")
    print("  labels", json.dumps(b["labels"]["strat"]), json.dumps(b["labels"]["ito"]))
    print("  constant", b["constant"], "poly_wt", b["poly_wt"], "sim", b["simulator_check"], "params", b["parameters"])
p = load("properties")
if p and (not want or "properties" in want):
    print("== properties")
    for k in ("invariance_max_abs_diff", "tree_like_max_abs_diff", "perturbed_excursion_diff", "shuffle_12", "shuffle_22"):
        print(f"  {k} = {p[k]:.3e}")
    print("  universality", json.dumps(p["universality"]))
    print("  drop_vs_linear", json.dumps(p["drop_vs_linear"]))
    for k, d in p["distortion"].items():
        print(f"  {k:16s} rms={d['rms_error']:.4f} spike={d['spike_ratio']:.2f} qv={d['qv_ratio']:.2f} levyN4={d['levy_rel_dev']:.4f} rho={d['rho_a12']:.4f}")
    for kind, e in p["polynomial"].items():
        if kind == "counts_depth4":
            print("  counts", e)
            continue
        for k, v in e.items():
            print(f"  {kind:14s} |w|={k} n={v['n_coords']} fd={v['finite_difference_rel']:.1e} slope_s={v['slope_small']:.2f} "
                  f"slope_l={v['slope_large']:.2f} dev0.1={v['rel_dev_s0.1']:.4f} dev2={v['rel_dev_s2']:.3f}")
c = load("counterexample")
if c and (not want or "counterexample" in want):
    print("== counterexample")
    for k, v in c["ablation"].items():
        print(f"  {k:30s} late={v['late']:.5f} early={v['early']:.5f} diff={v['diff']:.5f}")
    print("  heun", c["heun_check"], "levy", c["levy_area"])
    for k, v in c["ramp_family"]["regression"].items():
        print(f"  ramp {k:10s} {v}")
    for k, v in c["boundary"].items():
        print(f"  boundary {k:18s} {json.dumps(v)}")
    ce = c["closed_excursions"]
    print("  closed spread", ce["spread_by_level"], "S112 slope", ce["S112_slope"], ce["S112_intercept"], "seg", ce["segmented_N2_m2_spread"])
    y = c["ramp_family"]["y"]
    print("  ramp Y range", min(y), max(y))
i = load("interpolation")
if i and (not want or "interpolation" in want):
    print("== interpolation")
    sig = ["brownian", "fbm_h025", "fbm_h075", "ou", "smooth"]
    for meth in ["mean", "locf", "nearest", "linear", "poly2", "poly3", "pchip", "spline"]:
        print(f"  {meth:8s} " + " ".join(f"{s}={i['rms'][f'0.2|{s}|{meth}']:.3f}" for s in sig) +
              f"  raw5/20/50={i['rms'][f'0.05|brownian|{meth}|raw']:.4f}/{i['rms'][f'0.2|brownian|{meth}|raw']:.4f}/{i['rms'][f'0.5|brownian|{meth}|raw']:.4f}"
              f"  t={i['time_ms'][f'brownian|{meth}']:.0f}ms")
    print("  theory", json.dumps(i["theory"]))
    for s in sig:
        w = i["weights"][s]
        print(f"  weights {s:9s} rms2={w['2']['rms']:.4f} rms4={w['4']['rms']:.4f} rms6={w['6']['rms']:.4f} w4={[round(x, 3) for x in w['4']['weights']]}")
    print("  selfval", json.dumps(i["self_validation"]))
    print("  inputs", json.dumps(i["inputs"]))
t = load("truncation")
if t and (not want or "truncation" in want):
    print("== truncation")
    for m in range(1, 11):
        rk = t["rank"].get(f"m{m}|n1600", {})
        cells = " ".join(f"n{n}={t['cells'].get(f'm{m}|n{n}', {}).get('test_mse', float('nan')):.2f}" for n in (100, 200, 400, 800, 1600, 8000))
        print(f"  m={m:2d} cols={rk.get('columns')} rank={rk.get('rank')} rank8000={t['rank'].get(f'm{m}|n8000', {}).get('rank')} "
              f"train1600={t['cells'].get(f'm{m}|n1600', {}).get('train_mse', float('nan')):.3f} {cells}")
    print("  ridge", json.dumps(t["ridge"]))
f = load("olr_floor")
if f and (not want or "olr_floor" in want):
    print("== olr_floor")
    print("  labels", json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("n", "corr", "mean_sq_diff")} for k, v in f["labels"].items()}))
    for k, v in f["floor"].items():
        print(f"  floor {k}: {json.dumps(v)}")
    for k, v in f["convergence"].items():
        print(f"  conv {k}: {json.dumps(v)}")
    for k, v in f["distribution"].items():
        print(f"  dist {k}: " + json.dumps({kk: round(vv, 3) for kk, vv in v.items() if kk != "values"}))
