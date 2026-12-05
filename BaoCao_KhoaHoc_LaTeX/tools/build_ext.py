"""Tables and figures of the extension chapter (other equations), called by build_assets.py.

Inputs: ``summary/ext.json`` (training experiments of the other equations), ``analytic/ext_bayes.json``
(information floors) and, for the paper's equation used as the reference row, the summaries of the
main study.
"""
import math
import os

import numpy as np

from build_assets import FIGURES, NAME, MODELS, hdr, ms, num, numg, pct, stars, tabular, write

ORDER = ["paper_pi", "paper_1", "paper_10", "paper_30", "ou_1", "ou_pi", "ou_10", "dw", "mat"]
FULL = ["paper_pi", "ou_pi", "dw", "mat"]
LABEL = {"paper_pi": r"Gốc, $\lambda=\pi$", "paper_1": r"Gốc, $\lambda=1$", "paper_10": r"Gốc, $\lambda=10$",
         "paper_30": r"Gốc, $\lambda=30$", "ou_1": r"OU, $\lambda=1$", "ou_pi": r"OU, $\lambda=\pi$",
         "ou_10": r"OU, $\lambda=10$", "dw": "Giếng đôi", "mat": "Hai nhiễu"}
PLAIN = {"paper_pi": "Gốc, λ=π", "paper_1": "Gốc, λ=1", "paper_10": "Gốc, λ=10", "paper_30": "Gốc, λ=30",
         "ou_1": "OU, λ=1", "ou_pi": "OU, λ=π", "ou_10": "OU, λ=10", "dw": "Giếng đôi", "mat": "Hai nhiễu"}
RATE = {"paper_pi": math.pi, "paper_1": 1.0, "paper_10": 10.0, "paper_30": 30.0, "ou_1": 1.0, "ou_pi": math.pi,
        "ou_10": 10.0, "dw": None, "mat": math.pi}
FORMULA = {
    "paper_pi": r"$dY=(-\pi Y+\sin\pi t)\,dt+Y\circ dW$",
    "paper_1": r"$dY=(-Y+c\sin\pi t)\,dt+Y\circ dW$",
    "paper_10": r"$dY=(-10Y+c\sin\pi t)\,dt+Y\circ dW$",
    "paper_30": r"$dY=(-30Y+c\sin\pi t)\,dt+Y\circ dW$",
    "ou_1": r"$dY=-Y\,dt+c\,dW$",
    "ou_pi": r"$dY=-\pi Y\,dt+c\,dW$",
    "ou_10": r"$dY=-10Y\,dt+c\,dW$",
    "dw": r"$dY=(Y-Y^3/c^2)\,dt+0{,}5\,c\,dW$",
    "mat": r"$dY=(-\pi Y+c\sin(\pi t)e_1)\,dt+\tfrac12(AY\circ dW^1+BY\circ dW^2)$",
}
SCALE = {"paper_pi": 1.0, "paper_1": 0.3432, "paper_10": 9.9847, "paper_30": 151.7081, "ou_1": 0.1725, "ou_pi": 0.2837,
         "ou_10": 0.5067, "dw": 0.1794, "mat": 2.6771}
FILLS = ["zero_tw", "zero_w", "mean", "median", "locf", "linear"]
FILL_SHORT = {"zero_tw": r"Gán 0 $(t,W)$", "zero_w": r"Gán 0 ($W$)", "mean": "Trung bình", "median": "Trung vị",
              "locf": "LOCF", "linear": "Tuyến tính"}
MECH = [("mcar20_keep_linear", "MCAR"), ("mar20_keep_linear", "MAR"), ("block20_keep_linear", "Khối 20"),
        ("mnar20_keep_linear", "MNAR")]
MAIN_RATES = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90]
MAIN_K = [10, 20, 25, 30, 40, 50, 75, 100, 200, 500, 1000]
KS = [10, 25, 50, 100, 200, 500]
GRID_N, GRID_M = [1, 4, 16, 32], [2, 3, 4]


def _ratio(cell, base):
    if cell and cell.get("n") and base and base.get("n"):
        return cell["mean"] / base["mean"]
    return None


def reference(main_s, grid, labels):
    """The paper's equation in the format of an ext summary (from the main study; moments of D_main)."""
    ref = {"meta": {}, "clean": main_s["clean"], "fills": {}, "mechanism": {}, "rate": {}, "steps": {}, "grid": {}}
    ref["meta"] = {"var_y": labels["var"] * 1e-6, "mean_y2": labels["mean_y2"], "sigma_T2": labels["mean_y2"]}
    for m in MODELS:
        ref["fills"][m] = {f: main_s["imputation6"][m].get(f"mcar20_keep_{f}", {}) for f in FILLS}
    ref["mechanism"] = main_s["mechanism"]
    for r in (0.2, 0.5):
        i = MAIN_RATES.index(r)
        rate = main_s["rate"]
        ref["rate"][f"{r:g}"] = {k: {m: rate[k][m][i] for m in MODELS} for k in ("a", "b", "c", "frozen_a", "frozen_b")}
        ref["rate"][f"{r:g}"]["info_b"] = rate["info"].get(f"{r:g}", {})
    ref["steps"] = {"K": KS, **{m: [main_s["steps"]["clean"][m][MAIN_K.index(k)] for k in KS] for m in ("rnn0", "lstm0")}}
    ref["grid"] = {f"N{n}|m{m}": grid["cells"].get(f"T1|logsig_rnn|N{n}|m{m}", {"n": 0}) for n in GRID_N for m in GRID_M}
    return ref


def t_ext(ext, bayes_ext, main_s, grid, labels):
    eqs = dict(ext)
    eqs["paper_pi"] = reference(main_s, grid, labels)
    order = [k for k in ORDER if k in eqs]
    bayes = (bayes_ext or {}).get("equations", {})

    # 1. the equations
    rows = []
    for k in order:
        meta = eqs[k].get("meta", {})
        lam = RATE[k]
        rows.append(f"{LABEL[k]} & {FORMULA[k]} & {2 if k == 'mat' else 1} & "
                    f"{('$\\pi$' if k in ('paper_pi', 'ou_pi', 'mat') else num(lam, 0)) if lam else '--'} & {numg(SCALE[k], 4)} & "
                    f"{num((meta.get('var_y') or float('nan')) * 1e6, 0)} & {numg((meta.get('sigma_T2') or float('nan')), 3)}")
    write("ext_equations", tabular("llrrrrr", "Ký hiệu & Phương trình & " + " & ".join([
        hdr("Số", "nhiễu"), hdr(r"$\lambda$", ""), hdr(r"Hệ số", r"$c$"), hdr(r"$\Var Y_1$", r"($10^{-6}$)"),
        hdr(r"$\E\,\sigma(1,Y_1)^2$", "")]), rows))

    # 2. clean data
    rows = []
    for k in order:
        rows.append(f"{LABEL[k]} & " + " & ".join(ms(eqs[k]["clean"].get(m), 1) for m in MODELS))
    write("ext_clean", tabular("l" + "r" * 5, "Phương trình & " + " & ".join(NAME[m] for m in MODELS), rows,
                               rule_after=(3, 6)))

    # 3. six imputations at 20 % (ratio to clean)
    rows, breaks = [], []
    for k in [e for e in FULL if e in eqs]:
        for f in FILLS:
            cells = []
            for m in MODELS:
                c = eqs[k]["fills"][m].get(f, {})
                r = c.get("ratio") if c.get("ratio") is not None else _ratio(c, eqs[k]["clean"].get(m))
                cells.append(num(r) + "$\\times$" + stars(c) if r is not None and not (isinstance(r, float) and math.isnan(r)) else "--")
            rows.append(f"{LABEL[k] if f == FILLS[0] else ''} & {FILL_SHORT[f]} & " + " & ".join(cells))
        breaks.append(len(rows) - 1)
    write("ext_fills", tabular("ll" + "r" * 5, "Phương trình & Cách điền & " + " & ".join(NAME[m] for m in MODELS), rows,
                               rule_after=tuple(breaks[:-1])))

    # 4. mechanisms (ratio to clean)
    rows, breaks = [], []
    for k in [e for e in FULL if e in eqs]:
        for v, lab in MECH:
            cells = []
            for m in MODELS:
                c = eqs[k]["mechanism"].get(v, {}).get(m, {})
                r = c.get("ratio") if c.get("ratio") is not None else _ratio(c, eqs[k]["clean"].get(m))
                cells.append(num(r) + "$\\times$" + stars(c) if r is not None and not (isinstance(r, float) and math.isnan(r)) else "--")
            rows.append(f"{LABEL[k] if v == MECH[0][0] else ''} & {lab} & " + " & ".join(cells))
        breaks.append(len(rows) - 1)
    write("ext_mechanism", tabular("ll" + "r" * 5, r"Phương trình & Cơ chế ($r=20\%$) & " + " & ".join(NAME[m] for m in MODELS),
                                   rows, rule_after=tuple(breaks[:-1])))

    # 5. end point: (b) - (a) against E[sigma^2] delta r/(1-r); share explained by the end point alone (frozen)
    rows = []
    for k in order:
        meta = eqs[k].get("meta", {})
        s2 = meta.get("sigma_T2")
        for r in (0.2, 0.5):
            rr = eqs[k]["rate"].get(f"{r:g}")
            if not rr:
                continue
            diffs = []
            for m in ("sig_olr", "sig_rnn", "logsig_rnn"):
                a, b = rr["a"].get(m, {}), rr["b"].get(m, {})
                diffs.append(num(b["mean"] - a["mean"], 1) if a.get("n") and b.get("n") else "--")
            c, fb, c0 = rr["c"].get("sig_olr", {}), rr["frozen_b"].get("sig_olr", {}), eqs[k]["clean"].get("sig_olr", {})
            share = None
            if c.get("n") and fb.get("n") and c0.get("n") and fb["mean"] - c0["mean"] > 0:
                share = (c["mean"] - c0["mean"]) / (fb["mean"] - c0["mean"])
            formula = s2 * 1e-3 * r / (1 - r) * 1e6 if s2 else None
            rows.append(f"{LABEL[k] if r == 0.2 else ''} & {pct(r, 0)} & {num(rr['a'].get('sig_olr', {}).get('mean'), 1)} & "
                        f"{num(rr['b'].get('sig_olr', {}).get('mean'), 1)} & " + " & ".join(diffs) +
                        f" & {num(formula, 1)} & {pct(share, 0)}")
    write("ext_rate", tabular("llrrrrrrr", r"Phương trình & $r$ & " + " & ".join([
        hdr(r"\sigolr{}", "(a)"), hdr(r"\sigolr{}", "(b)"), hdr(r"(b)$-$(a)", r"\sigolr{}"), hdr(r"(b)$-$(a)", r"\sigrnn{}"),
        hdr(r"(b)$-$(a)", r"\logsigrnn{}"), hdr(r"$\E\sigma^2\,\delta\frac{r}{1-r}$", ""), hdr("Phần do", "điểm cuối")]),
        rows, rule_after=tuple(range(1, 2 * len(order) - 1, 2))))

    # 6. number of steps of the raw models
    rows = []
    for k in order:
        st = eqs[k]["steps"]
        ks = st["K"]
        for m in ("lstm0", "rnn0"):
            vals = {kk: c.get("mean") for kk, c in zip(ks, st[m]) if c.get("n")}
            best = min(vals, key=vals.get) if vals else None
            lam = RATE[k]
            cells = [num(vals[kk], 1) if kk in vals else "--" for kk in KS]
            rows.append(f"{LABEL[k] if m == 'lstm0' else ''} & {NAME[m]} & " + " & ".join(cells) +
                        f" & {best if best is not None else '--'} & {num(16 * lam, 0) if (lam and m == 'lstm0') else ''}")
    write("ext_steps", tabular("ll" + "r" * len(KS) + "rr", "Phương trình & Mô hình & " + " & ".join(f"$K={kk}$" for kk in KS) +
                               r" & $K^*$ & $16\lambda T$", rows, rule_after=tuple(range(1, 2 * len(order) - 1, 2))))

    # 7. (N, m) grid of Logsig-RNN
    rows = []
    for k in order:
        g = eqs[k]["grid"]
        lam = RATE[k]
        for m in GRID_M:
            cells = [num(g.get(f"N{n}|m{m}", {}).get("mean"), 1) if g.get(f"N{n}|m{m}", {}).get("n") else "--" for n in GRID_N]
            rows.append(f"{LABEL[k] if m == GRID_M[0] else ''} & {m} & " + " & ".join(cells))
    write("ext_grid", tabular("lc" + "r" * len(GRID_N), r"Phương trình & $m$ & " + " & ".join(f"$N={n}$" for n in GRID_N), rows,
                              rule_after=tuple(range(2, 3 * len(order) - 1, 3))))

    # 8. information floors
    rows = []
    for k in order:
        b = bayes.get(k)
        if not b:
            continue
        rk = {int(kk): v["risk"] for kk, v in b["K"].items()}
        slope = math.log(rk[1000] / rk[100]) / math.log(10) if rk.get(100) and rk.get(1000) else None
        slope2 = math.log(rk[100] / rk[25]) / math.log(4) if rk.get(25) and rk.get(100) else None
        full = rk.get(1000, 0.0)
        miss = [b["missing"].get(f"{r:g}", {}).get("risk") for r in (0.2, 0.5)]
        end = b["end"].get("1", {})
        rows.append(f"{LABEL[k]} & " + " & ".join(numg(rk.get(kk), 3) for kk in (10, 50, 100, 1000)) +
                    f" & {num(slope2, 2) if slope2 is not None else '--'} & {num(slope, 2) if slope is not None else '--'} & " +
                    " & ".join(numg(x - full, 2) if x is not None else "--" for x in miss) +
                    f" & {numg(end.get('risk'), 3)} ({numg(end.get('formula'), 3)})")
    write("ext_bayes", tabular("l" + "r" * 10, "Phương trình & " + " & ".join([
        hdr(r"$R(10)$", ""), hdr(r"$R(50)$", ""), hdr(r"$R(100)$", ""), hdr(r"$R(1.000)$", ""), hdr("Độ dốc", r"$25\to100$"),
        hdr("Độ dốc", r"$100\to1.000$"), hdr(r"Khuyết", r"$20\%$"), hdr("Khuyết", r"$50\%$"), hdr(r"Mất $1$ bước cuối", "(công thức)")]),
        rows))
    return eqs, order


def ext_figures(eqs, order, bayes_ext):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})
    os.makedirs(FIGURES, exist_ok=True)
    colors = dict(zip(ORDER, plt.cm.tab10(np.linspace(0, 1, 10))))

    bayes = (bayes_ext or {}).get("equations", {})
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for k in order:
        if k not in bayes:
            continue
        ks = sorted(int(x) for x in bayes[k]["K"])
        ax.loglog(ks, [bayes[k]["K"][str(x)]["risk"] for x in ks], marker="o", ms=3, color=colors[k],
                  ls="--" if k == "mat" else "-", label=PLAIN[k])
    xs = np.array([10, 1000.0])
    ax.loglog(xs, 2e3 * xs ** -1.0, color="0.5", lw=0.8, ls=":")
    ax.loglog(xs, 2e4 * xs ** -2.0, color="0.5", lw=0.8, ls="-.")
    ax.text(700, 2e3 / 700 * 1.4, "độ dốc −1", fontsize=7, color="0.4")
    ax.text(300, 2e4 / 300 ** 2 * 0.35, "độ dốc −2", fontsize=7, color="0.4")
    ax.set_xlabel("số bước quan sát K")
    ax.set_ylabel("sàn thông tin R(K) (×1e-6)")
    ax.legend(fontsize=6, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "ext_bayes.pdf"))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    for ax, fam in zip(axes, (["paper_1", "paper_pi", "paper_10", "paper_30"], ["ou_1", "ou_pi", "ou_10", "dw", "mat"])):
        for k in fam:
            if k not in eqs:
                continue
            st = eqs[k]["steps"]
            pts = [(kk, c["mean"]) for kk, c in zip(st["K"], st["lstm0"]) if c.get("n")]
            if pts:
                ax.loglog(*zip(*pts), marker="o", ms=3, color=colors[k], label=PLAIN[k])
        ax.set_xlabel("số bước đọc K của LSTM0")
        ax.legend(fontsize=6)
    axes[0].set_ylabel("MSE kiểm tra (×1e-6)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "ext_steps.pdf"))
    plt.close(fig)


def t_followup(followup, tail_floor, var_exact=None):
    """Tables of the two follow-up questions: missing tail of the path, horizon T of the fixed (4, 4).

    The share of the label variance uses the exact ``Var Y_1`` (``var_exact``) when given: the nested Monte
    Carlo estimates of ``R(h)`` are unbiased for the true conditional variance, while the variance of the
    1.000 outer labels is itself a noisy estimate (about 8% high here).
    """
    if tail_floor:
        var = (var_exact if var_exact else tail_floor["var_y"]) * 1e6
        tr = (followup or {}).get("tail", {})
        rows = []
        for g, r in tail_floor["tail"].items():
            h = int(g) / 1000
            cells = tr.get(g, {})
            rows.append(f"{num(int(g), 0)} & {num(h, 3)} & {num(math.pi * h, 2)} & {numg(r['risk'], 3)} $\\pm$ {numg(r['se'], 2)} & {pct(r['risk'] / var, 0)} & "
                        f"{numg(r['first_order'], 3)} & {ms(cells.get('sig_olr'), 0) if cells.get('sig_olr', {}).get('n') else '--'} & "
                        f"{ms(cells.get('logsig_rnn'), 0) if cells.get('logsig_rnn', {}).get('n') else '--'}")
        write("ext_tail", tabular("rrrrrrrr", r"$g$ & $h$ & $\pi h$ & " + " & ".join([
            hdr("Sàn thông tin", r"$R(h)$"), hdr("Phần", "phương sai"), hdr(r"Bậc nhất", r"$\E[Y_1^2]h$"),
            hdr(r"\sigolr{}", "huấn luyện lại"), hdr(r"\logsigrnn{}", "huấn luyện lại")]), rows))
    hz = (followup or {}).get("horizon")
    if hz:
        rows = []
        for t, r in hz.items():
            tt = float(t)
            rows.append(f"{num(tt, 1)} & {num(math.pi * tt / 4, 2)} & {ms(r['sig_olr'], 1) if r['sig_olr'].get('n') else '--'} & "
                        f"{ms(r['logsig_n4'], 1) if r['logsig_n4'].get('n') else '--'} & {r['n_scaled']} & "
                        f"{num(math.pi * tt / r['n_scaled'], 2)} & "
                        f"{ms(r['logsig_scaled'], 1) if (r['n_scaled'] != 4 and r['logsig_scaled'].get('n')) else ('như cột (4,4)' if r['n_scaled'] == 4 else '--')}")
        write("ext_horizon", tabular("rrrrrrr", r"$T$ & " + " & ".join([
            hdr(r"$\pi\Delta u$", r"($N=4$)"), hdr(r"\sigolr{}", "(bậc 5)"), hdr(r"\logsigrnn{}", r"$(N,m)=(4,4)$"),
            hdr(r"$N$ tăng", r"theo $T$"), hdr(r"$\pi\Delta u$", r"($N$ tăng)"), hdr(r"\logsigrnn{}", r"($N$ tăng, $m=4$)")]), rows))
