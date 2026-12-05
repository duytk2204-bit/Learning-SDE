"""Tables and figure of the generality tests (extension, section sec:ext-general), called by build_assets.py.

Inputs: ``summary/general.json`` (training experiments of the path-dependent labels and of the fractional
equations), ``analytic/gen_floor.json`` (information floors, including the commuting two-noise control),
``analytic/gen_kriging.json`` (reconstruction of missing values under fractional noise) and, for the
reference rows, the extension results of the paper's equation and of the non-commuting system.
"""
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from build_assets import FIGURES, NAME, MODELS, hdr, ms, num, numg, pct, stars, tabular, write

TRAINED = ["paper_mean", "paper_max", "fbm_03", "fbm_07"]
LABEL = {"paper_pi": r"Gốc, $Y_1$", "mat": r"Hai nhiễu, $[A,B]\ne0$", "matc": r"Hai nhiễu, $[A,I]=0$",
         "paper_mean": r"Gốc, trung bình", "paper_max": r"Gốc, cực đại",
         "fbm_03": r"Phân thứ, $H=0{,}3$", "fbm_07": r"Phân thứ, $H=0{,}7$"}
PLAIN = {"paper_pi": "Gốc, Y_1", "mat": "Hai nhiễu, [A,B]≠0", "matc": "Hai nhiễu, [A,I]=0", "paper_mean": "Gốc, trung bình",
         "paper_max": "Gốc, cực đại", "fbm_03": "Phân thứ, H=0,3", "fbm_07": "Phân thứ, H=0,7"}
FORMULA = {
    "matc": r"$dY=(-\pi Y+c\sin(\pi t)e_1)\,dt+\tfrac12(AY\circ dW^1+Y\circ dW^2)$, nhãn $Y_1^{(1)}$",
    "paper_mean": r"$dY=(-\pi Y+c\sin\pi t)\,dt+Y\circ dW$, nhãn $\int_0^1Y_t\,dt$",
    "paper_max": r"$dY=(-\pi Y+c\sin\pi t)\,dt+Y\circ dW$, nhãn $\max_{t\le1}Y_t$",
    "fbm_03": r"$dY=(-\pi Y+c\sin\pi t)\,dt+Y\circ dB^{H}$, $H=0{,}3$, nhãn $Y_1$",
    "fbm_07": r"$dY=(-\pi Y+c\sin\pi t)\,dt+Y\circ dB^{H}$, $H=0{,}7$, nhãn $Y_1$",
}
TESTS = {"matc": "đối chứng của hệ hai nhiễu", "paper_mean": "nhãn phụ thuộc cả quỹ đạo", "paper_max": "nhãn phụ thuộc cả quỹ đạo",
         "fbm_03": "số gia tương quan âm", "fbm_07": "số gia tương quan dương"}
SCALE = {"matc": 2.6762, "paper_mean": 2.8662, "paper_max": 0.837, "fbm_03": 0.7833, "fbm_07": 1.1815}
HURST = {"fbm_03": 0.3, "fbm_07": 0.7}
PREDICTED_SLOPE = {"mat": "$-1$", "matc": "$-2$", "paper_pi": "$-2$", "paper_mean": "$-2$", "paper_max": "$-1$",
                   "fbm_03": "$-1{,}6$", "fbm_07": "$-2{,}4$"}
FILLS = ["zero_tw", "zero_w", "mean", "median", "locf", "linear"]
FILL_SHORT = {"zero_tw": r"Gán 0 $(t,W)$", "zero_w": r"Gán 0 ($W$)", "mean": "Trung bình", "median": "Trung vị",
              "locf": "LOCF", "linear": "Tuyến tính", "krig30": "Kriging", "krig70": "Kriging"}
MECH = [("mcar20_keep_linear", "MCAR"), ("mar20_keep_linear", "MAR"), ("block20_keep_linear", "Khối 20"),
        ("mnar20_keep_linear", "MNAR")]
KS = [10, 25, 50, 100]
GRID_N, GRID_M = [1, 4, 16, 32], [2, 3, 4]


def _ok(c):
    return bool(c) and bool(c.get("n"))


def _ratio(cell, base):
    if _ok(cell) and _ok(base):
        return cell["mean"] / base["mean"]
    return None


def _ratio_cell(c, base):
    r = c.get("ratio") if c.get("ratio") is not None else _ratio(c, base)
    if r is None or (isinstance(r, float) and math.isnan(r)):
        return "--"
    return num(r) + "$\\times$" + stars(c)


def fbm_end_variance(hurst, gs, n=1000):
    """``v_H(g) = Var(B_1 | B at the grid points 1 .. n - g)`` (exact Gaussian conditioning)."""
    t = np.linspace(0.0, 1.0, n + 1)
    h2 = 2.0 * hurst
    out = {}
    for g in gs:
        o = t[1:n + 1 - g]
        s_oo = 0.5 * (o[:, None] ** h2 + o[None, :] ** h2 - np.abs(o[:, None] - o[None, :]) ** h2)
        s_to = 0.5 * (1.0 + o ** h2 - np.abs(1.0 - o) ** h2)
        out[g] = float(1.0 - s_to @ np.linalg.solve(s_oo, s_to))
    return out


def kappa_closed(hurst):
    """Prediction coefficient of a fractional Brownian motion given its whole past: ``Var = kappa h^{2H}``."""
    return math.gamma(1.5 - hurst) / (math.gamma(hurst + 0.5) * math.gamma(2.0 - 2.0 * hurst))


def endpoint_formula(key, meta, rate, v_cache):
    """First-order cost of a possibly lost end point under MCAR (x 1e-6)."""
    if key == "paper_pi":
        return meta["sigma_T2"] * 1e-3 * rate / (1 - rate) * 1e6
    if key in HURST:
        v = v_cache[key]
        return meta["mean_y2"] * sum((1 - rate) * rate ** g * v[g] for g in v) * 1e6
    if key == "paper_mean":
        return 0.0
    return None


def t_gen(general, floors, kriging, ref_eqs, bayes_ext, tail_floor):
    eqs = dict(general or {})
    if ref_eqs and "paper_pi" in ref_eqs:
        eqs["paper_pi"] = ref_eqs["paper_pi"]
    fl = dict((floors or {}).get("equations", {}))
    ext_b = (bayes_ext or {}).get("equations", {})
    order_trained = ["paper_pi"] + [k for k in TRAINED if k in eqs]

    # 1. the equations
    rows = []
    for k in ["matc"] + TRAINED:
        var = (eqs.get(k, {}).get("meta", {}).get("var_y") or fl.get(k, {}).get("var_y") or float("nan")) * 1e6
        rows.append(f"{LABEL[k]} & {FORMULA[k]} & {TESTS[k]} & {numg(SCALE[k], 4)} & {num(var, 0)}")
    write("gen_equations", tabular("lllrr", "Ký hiệu & Phương trình và nhãn & Thử điều gì & " + " & ".join([
        hdr(r"Hệ số", r"$c$"), hdr(r"$\Var$ nhãn", r"($10^{-6}$)")]), rows))

    # 2. information floors: K law, interior missing
    rows = []
    for k in ["mat", "matc", "paper_pi", "paper_mean", "paper_max", "fbm_03", "fbm_07"]:
        b = fl.get(k) or ext_b.get(k)
        if not b:
            continue
        rk = {int(kk): v["risk"] for kk, v in b["K"].items()}
        s1 = math.log(rk[100] / rk[10]) / math.log(10) if rk.get(10) and rk.get(100) else None
        s2 = math.log(rk[1000] / rk[100]) / math.log(10) if rk.get(100) and rk.get(1000) else None
        full = rk.get(1000, 0.0)
        miss = [b["missing"].get(f"{r:g}", {}).get("risk") for r in (0.2, 0.5)]
        rows.append(f"{LABEL[k]} & " + " & ".join(numg(rk.get(kk), 3) for kk in (10, 100, 1000)) +
                    f" & {num(s1, 2) if s1 is not None else '--'} & {num(s2, 2) if s2 is not None else '--'} & {PREDICTED_SLOPE[k]} & " +
                    " & ".join(numg(x - full, 2) if x is not None else "--" for x in miss))
    write("gen_bayes", tabular("l" + "r" * 8, "Phương trình & " + " & ".join([
        hdr(r"$R(10)$", ""), hdr(r"$R(100)$", ""), hdr(r"$R(1.000)$", ""), hdr("Độ dốc", r"$10\to100$"),
        hdr("Độ dốc", r"$100\to1.000$"), hdr("Độ dốc", "dự báo"), hdr(r"Khuyết", r"$20\%$"), hdr("Khuyết", r"$50\%$")]),
        rows, rule_after=(1, 4)))

    # 3. missing tail of g steps: floor against the first-order law of each label
    gs = [1, 5, 20, 50, 100, 250]
    ref_tail = (tail_floor or {}).get("tail", {})
    rows = []
    for g in gs:
        h = g / 1000
        cells = [num(g, 0), num(h, 3)]
        r0 = ref_tail.get(str(g))
        cells.append(f"{numg(r0['risk'], 3)} ({numg(r0['first_order'], 3)})" if r0 else "--")
        for k in ("paper_mean", "paper_max", "fbm_03", "fbm_07"):
            c = fl.get(k, {}).get("tail", {}).get(str(g))
            if not c:
                cells.append("--")
            elif c.get("formula") is not None:
                cells.append(f"{numg(c['risk'], 3)} ({numg(c['formula'], 3)})")
            else:
                cells.append(numg(c["risk"], 3))
        rows.append(" & ".join(cells))
    write("gen_tail", tabular("rr" + "r" * 5, r"$g$ & $h$ & " + " & ".join([
        hdr(r"Gốc, $Y_1$", r"($\E[Y_1^2]h$)"), hdr("Gốc, trung bình", r"($\E[Y_1^2]h^3/3$)"), hdr("Gốc, cực đại", ""),
        hdr(r"$H=0{,}3$", r"($\E[Y_1^2]v_H(h)$)"), hdr(r"$H=0{,}7$", r"($\E[Y_1^2]v_H(h)$)")]), rows))

    # 3b. prediction coefficient of the fractional noise
    rows = []
    for k, hh in HURST.items():
        v = fbm_end_variance(hh, [1, 5, 50])
        rows.append(f"{num(hh, 1)} & " + " & ".join(num(v[g] / (g / 1000) ** (2 * hh), 3) for g in (1, 5, 50)) +
                    f" & {num(kappa_closed(hh), 3)} & {numg(kappa_closed(hh) * (1e-3) ** (2 * hh - 1), 2)}")
    write("gen_kappa", tabular("rrrrrr", r"$H$ & " + " & ".join([
        hdr(r"$v_H(h)/h^{2H}$", r"$g=1$"), hdr(r"$v_H(h)/h^{2H}$", r"$g=5$"), hdr(r"$v_H(h)/h^{2H}$", r"$g=50$"),
        hdr(r"$\kappa_H$", "(quá khứ vô hạn)"), hdr(r"$\kappa_H\delta^{2H-1}$", "(so với Brown)")]), rows))

    # 4. clean data
    rows = [f"{LABEL[k]} & " + " & ".join(ms(eqs[k]["clean"].get(m), 1) for m in MODELS) for k in order_trained]
    write("gen_clean", tabular("l" + "r" * 5, "Phương trình & " + " & ".join(NAME[m] for m in MODELS), rows, rule_after=(0,)))

    # 5. end point under MCAR
    v_cache = {k: fbm_end_variance(h, list(range(1, 41))) for k, h in HURST.items()}
    rows = []
    for k in order_trained:
        meta = eqs[k].get("meta", {})
        for r in (0.2, 0.5):
            rr = eqs[k]["rate"].get(f"{r:g}")
            if not rr:
                continue
            diffs = []
            for m in ("sig_olr", "sig_rnn", "logsig_rnn"):
                a, b = rr["a"].get(m, {}), rr["b"].get(m, {})
                diffs.append(num(b["mean"] - a["mean"], 1) if _ok(a) and _ok(b) else "--")
            c, fb, c0 = rr["c"].get("sig_olr", {}), rr["frozen_b"].get("sig_olr", {}), eqs[k]["clean"].get("sig_olr", {})
            share = None
            if _ok(c) and _ok(fb) and _ok(c0) and fb["mean"] - c0["mean"] > 0:
                share = (c["mean"] - c0["mean"]) / (fb["mean"] - c0["mean"])
            formula = endpoint_formula(k, meta, r, v_cache)
            rows.append(f"{LABEL[k] if r == 0.2 else ''} & {pct(r, 0)} & {num(rr['a'].get('sig_olr', {}).get('mean'), 1)} & "
                        f"{num(rr['b'].get('sig_olr', {}).get('mean'), 1)} & " + " & ".join(diffs) +
                        f" & {num(formula, 1) if formula is not None else '--'} & {pct(share, 0) if share is not None else '--'}")
    write("gen_rate", tabular("llrrrrrrr", r"Phương trình & $r$ & " + " & ".join([
        hdr(r"\sigolr{}", "(a)"), hdr(r"\sigolr{}", "(b)"), hdr(r"(b)$-$(a)", r"\sigolr{}"), hdr(r"(b)$-$(a)", r"\sigrnn{}"),
        hdr(r"(b)$-$(a)", r"\logsigrnn{}"), hdr("Công thức", "bậc nhất"), hdr("Phần do", "điểm cuối")]),
        rows, rule_after=tuple(range(1, 2 * len(order_trained) - 1, 2))))

    # 6. mechanisms (ratio to clean)
    rows, breaks = [], []
    for k in order_trained:
        for v, lab in MECH:
            cells = [_ratio_cell(eqs[k]["mechanism"].get(v, {}).get(m, {}), eqs[k]["clean"].get(m)) for m in MODELS]
            rows.append(f"{LABEL[k] if v == MECH[0][0] else ''} & {lab} & " + " & ".join(cells))
        breaks.append(len(rows) - 1)
    write("gen_mechanism", tabular("ll" + "r" * 5, r"Phương trình & Cơ chế ($r=20\%$) & " + " & ".join(NAME[m] for m in MODELS),
                                   rows, rule_after=tuple(breaks[:-1])))

    # 7. fills under fractional noise, with the conditional-mean (kriging) fill
    rows, breaks = [], []
    for k in [e for e in ("fbm_03", "fbm_07") if e in eqs and eqs[e].get("fills")]:
        fills = list(eqs[k]["fills"][MODELS[0]].keys())
        for f in fills:
            cells = [_ratio_cell(eqs[k]["fills"][m].get(f, {}), eqs[k]["clean"].get(m)) for m in MODELS]
            rows.append(f"{LABEL[k] if f == fills[0] else ''} & {FILL_SHORT.get(f, f)} & " + " & ".join(cells))
        breaks.append(len(rows) - 1)
    if rows:
        write("gen_fills", tabular("ll" + "r" * 5, r"Phương trình & Cách điền & " + " & ".join(NAME[m] for m in MODELS),
                                   rows, rule_after=tuple(breaks[:-1])))

    # 8. raw models by number of steps, Logsig-RNN on the (N, m) grid
    rows = []
    for k in order_trained:
        st = eqs[k]["steps"]
        for m in ("lstm0", "rnn0"):
            vals = {kk: c.get("mean") for kk, c in zip(st["K"], st[m]) if _ok(c)}
            best = min(vals, key=vals.get) if vals else None
            rows.append(f"{LABEL[k] if m == 'lstm0' else ''} & {NAME[m]} & " +
                        " & ".join(num(vals[kk], 1) if kk in vals else "--" for kk in KS) + f" & {best if best is not None else '--'}")
    write("gen_steps", tabular("ll" + "r" * len(KS) + "r", "Phương trình & Mô hình & " + " & ".join(f"$K={kk}$" for kk in KS) +
                               r" & $K^*$", rows, rule_after=tuple(range(1, 2 * len(order_trained) - 1, 2))))
    rows = []
    for k in order_trained:
        g = eqs[k]["grid"]
        for m in GRID_M:
            cells = [num(g.get(f"N{n}|m{m}", {}).get("mean"), 1) if _ok(g.get(f"N{n}|m{m}", {})) else "--" for n in GRID_N]
            rows.append(f"{LABEL[k] if m == GRID_M[0] else ''} & {m} & " + " & ".join(cells))
    write("gen_grid", tabular("lc" + "r" * len(GRID_N), r"Phương trình & $m$ & " + " & ".join(f"$N={n}$" for n in GRID_N), rows,
                              rule_after=tuple(range(2, 3 * len(order_trained) - 1, 3))))

    # 9. reconstruction of missing values under fractional noise
    if kriging:
        rows = []
        for key, lab in (("paper_mean", r"Brown ($H=0{,}5$)"), ("fbm_03", r"$H=0{,}3$"), ("fbm_07", r"$H=0{,}7$")):
            r = kriging.get(key)
            if not r:
                continue
            cells = []
            for v in ("mcar20", "block20"):
                c = r[v]
                cells += [numg(c["linear"], 4), numg(c["neighbours"], 4), numg(c["kriging"], 4),
                          pct(1 - c["kriging"] / c["linear"], 1)]
            rows.append(f"{lab} & " + " & ".join(cells))
        write("gen_kriging", tabular("l" + "r" * 8, " & " + " & ".join([
            hdr("MCAR $20\\%$", "tuyến tính"), hdr("", "hai lân cận"), hdr("", "kriging"), hdr("", "lợi"),
            hdr("Khối $20$", "tuyến tính"), hdr("", "hai lân cận"), hdr("", "kriging"), hdr("", "lợi")]), rows))
    return eqs


def gen_figures(floors, bayes_ext):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})
    os.makedirs(FIGURES, exist_ok=True)
    fl = dict((floors or {}).get("equations", {}))
    ext_b = (bayes_ext or {}).get("equations", {})
    styles = {"mat": ("tab:red", "--"), "matc": ("tab:red", "-"), "paper_pi": ("0.3", "-"), "paper_mean": ("tab:blue", "-"),
              "paper_max": ("tab:blue", "--"), "fbm_03": ("tab:green", "-"), "fbm_07": ("tab:green", "--")}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    groups = (["mat", "matc", "paper_pi", "paper_mean", "paper_max"], ["paper_pi", "fbm_03", "fbm_07"])
    for ax, group in zip(axes, groups):
        for k in group:
            b = fl.get(k) or ext_b.get(k)
            if not b:
                continue
            ks = sorted(int(x) for x in b["K"])
            color, ls = styles[k]
            ax.loglog(ks, [b["K"][str(x)]["risk"] for x in ks], marker="o", ms=3, color=color, ls=ls, label=PLAIN[k])
        ax.set_xlabel("số bước quan sát K")
        ax.legend(fontsize=6)
    xs = np.array([10, 1000.0])
    for ax, slopes in zip(axes, ((-1.0, -2.0), (-1.6, -2.4))):
        for s, y0 in zip(slopes, (3e3, 3e3)):
            ax.loglog(xs, y0 * (xs / 10) ** s, color="0.6", lw=0.7, ls=":")
            ax.text(1000, y0 * 100 ** s, f"{s:g}".replace(".", ","), fontsize=6, color="0.4", ha="right", va="bottom")
    axes[0].set_ylabel("sàn thông tin R(K) (×1e-6)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "gen_bayes.pdf"))
    plt.close(fig)
