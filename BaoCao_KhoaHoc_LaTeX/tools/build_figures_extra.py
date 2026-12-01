"""Build the seven additional figures of the report from the result files of the repo.

    python tools/build_figures_extra.py --seminar <...>/Logsiq-RNN/results/seminar --base <...>/Logsiq-RNN/results
                                        [--out <figures dir>] [--tables <tables dir>] [--png]

Same inputs as ``build_assets.py``: ``--seminar`` holds ``summary/main.json`` and ``analytic/*.json``, ``--base`` holds
``table2_T1/table2.json``.  Figures go to ``--out`` (default ``figures/`` next to ``tools/``):

    sample_paths.pdf      illustration (simulated, fixed seed): Brownian paths and the solutions of the SDE
    table2_t1.pdf         five models on clean data and the Table 2 reproduction at T = 1, next to the published numbers
    imputation_demo.pdf   illustration (simulated, fixed seed): four imputations of one path and their increments
    imputation_ratio.pdf  MSE ratio imputed / clean for nine imputations, five models, three missing rates
    endpoint.pdf          error increase when the endpoint is lost, measured against Proposition prop:endpoint
    mechanism.pdf         five models under the missingness mechanisms
    denoise.pdf           MSE against the noise level before and after Kalman-RTS smoothing

Every data figure plots only values read from the JSON files, aggregated exactly as the corresponding table of
``build_assets.py`` (the only constants are the numbers published in Table 2 of the paper and the grid step
``delta = 1e-3``, both hard-coded in ``build_assets.py`` as well).  With ``--tables`` the plotted values are compared,
after formatting, with the cells of ``tables/*.tex``; any mismatch makes the script fail.  Numbers use the Vietnamese
convention (decimal comma, dot as thousands separator).
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = ["rnn0", "lstm0", "sig_olr", "sig_rnn", "logsig_rnn"]
SIG_MODELS = ["sig_olr", "sig_rnn", "logsig_rnn"]
# labels and colours of build_assets.py; the marker shapes are added so that the models can be told apart without colour
LABEL = {"rnn0": "RNN0", "lstm0": "LSTM0", "sig_olr": "Sig-OLR", "sig_rnn": "Sig-RNN", "logsig_rnn": "Logsig-RNN"}
COLOR = {"rnn0": "tab:orange", "lstm0": "tab:red", "sig_olr": "k", "sig_rnn": "tab:green", "logsig_rnn": "tab:purple"}
MARKER = {"rnn0": "o", "lstm0": "s", "sig_olr": "D", "sig_rnn": "^", "logsig_rnn": "v"}
EXTRA = "tab:blue"      # colour of everything that is not one of the five models (paper, formula, illustration)
GREY = "0.45"
MSE_LABEL = "MSE kiểm tra (×1e-6)"
SEED_PATHS, SEED_IMPUTE = 7, 11   # seeds of the two illustrative figures

# numbers published in Table 2 of Liao et al. (2019), x 1e-6 (same dictionary as build_assets.t_baselines)
PAPER = {"downsampling": {"rnn0": 7.79, "sig_olr": 3.69, "sig_rnn": 2.55, "logsig_rnn": 2.16},
         "missing_data": {"rnn0": 16.40, "sig_olr": 3.75, "sig_rnn": 3.05, "logsig_rnn": 2.91},
         "high_frequency": {"sig_olr": 2.25, "sig_rnn": 2.40, "logsig_rnn": 2.14}}
DELTA = 1e-3            # step of the 1k grid at T = 1 (as in build_assets.t_rate / t_endpoint)


# --------------------------------------------------------------------------------------
# number formatting (as build_assets.py)
# --------------------------------------------------------------------------------------
def num(x, d=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "--"
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def numg(x, sig=3):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "--"
    if x == 0:
        return "0"
    d = max(0, sig - 1 - int(math.floor(math.log10(abs(x)))))
    return num(x, min(d, 6))


def tick(v, _=None):
    """Tick label with a decimal comma and as few decimals as needed."""
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1 and abs(a - round(a)) < 1e-9:
        return num(v, 0)
    return num(v, 1) if abs(a * 10 - round(a * 10)) < 1e-9 else num(v, 2)


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------------------
# cross-check of the plotted values against the cells of tables/*.tex
# --------------------------------------------------------------------------------------
class Check:
    """Collects (table, row, column, formatted value) for every plotted number and compares them with the tables."""

    def __init__(self, tables):
        self.tables, self.items, self.cache = tables, [], {}

    def add(self, figure, table, row, col, text, what):
        self.items.append((figure, table, row, col, text, what))

    def rows(self, table):
        if table not in self.cache:
            with open(os.path.join(self.tables, table + ".tex"), encoding="utf-8") as handle:
                body = handle.read().split("\\midrule", 1)[1].split("\\bottomrule")[0]
            self.cache[table] = [[c.strip() for c in line.rstrip().rstrip("\\").split("&")]
                                 for line in body.splitlines() if "&" in line]
        return self.cache[table]

    def report(self):
        if not self.tables:
            return True
        ok_all = True
        for figure in dict.fromkeys(i[0] for i in self.items):
            items = [i for i in self.items if i[0] == figure]
            bad, shown = [], []
            for _, table, row, col, text, what in items:
                cell = self.rows(table)[row][col]
                found = re.findall(r"-?\d[\d\.]*(?:,\d+)?", cell.replace("$", " "))
                (shown if text in found else bad).append(f"{what}: hình {text} | {table}.tex[{row},{col}] = '{cell}'")
            print(f"[check] {figure}: {len(items) - len(bad)}/{len(items)} giá trị vẽ khớp ô bảng "
                  f"({', '.join(dict.fromkeys(i[1] for i in items))})")
            step = max(1, len(shown) // 6)
            for line in shown[::step][:6]:
                print("        ok  " + line)
            for line in bad:
                print("        SAI " + line)
            ok_all = ok_all and not bad
        return ok_all


# --------------------------------------------------------------------------------------
# style
# --------------------------------------------------------------------------------------
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcdefaults()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7, "legend.framealpha": 0.9,
        "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True, "lines.linewidth": 1.3,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200})
    return plt


class Out:
    def __init__(self, folder, png):
        self.folder, self.png = folder, png
        os.makedirs(folder, exist_ok=True)

    def save(self, fig, name):
        import matplotlib.pyplot as plt
        fig.savefig(os.path.join(self.folder, name + ".pdf"), metadata={"CreationDate": None})
        if self.png:
            fig.savefig(os.path.join(self.folder, name + ".png"))
        plt.close(fig)


def log_axis(axis, ticks):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(tick))
    axis.set_minor_formatter(NullFormatter())


def model_handles(models, ms=4.5, line=False):
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=COLOR[m], marker=MARKER[m], ms=ms, ls="-" if line else "none", label=LABEL[m])
            for m in models]


# --------------------------------------------------------------------------------------
# 1. illustration: Brownian paths and solutions of the SDE
# --------------------------------------------------------------------------------------
def solve_closed_form(t, w):
    """Y_t = exp(-pi t + W_t) int_0^t exp(pi s - W_s) sin(pi s) ds (closed form of the Stratonovich equation),
    with the trapezoidal rule on the grid ``t``."""
    g = np.exp(np.pi * t - w) * np.sin(np.pi * t)
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(t))])
    return np.exp(-np.pi * t + w) * integral


def fig_sample_paths(out, plt):
    rng = np.random.default_rng(SEED_PATHS)
    n, paths = 1000, 5
    t = np.linspace(0.0, 1.0, n + 1)
    colors = plt.get_cmap("viridis")(np.linspace(0.0, 0.88, paths))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    for c in colors:
        w = np.concatenate([[0.0], np.cumsum(rng.normal(0.0, math.sqrt(1.0 / n), n))])
        y = solve_closed_form(t, w)
        axes[0].plot(t, w, color=c, lw=0.8)
        axes[1].plot(t, y, color=c, lw=1.1)
        axes[1].plot(t[-1], y[-1], marker="o", ms=4.5, color=c, mec="k", mew=0.6, clip_on=False, zorder=5)
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Line2D([], [], marker="o", ms=4.5, color="0.6", mec="k", mew=0.6, ls="none",
                                   label="giá trị cuối $Y_T$ (nhãn cần dự báo)")], loc="upper left")
    axes[0].set_title("đầu vào: quỹ đạo Brown $W$ (mô phỏng)")
    axes[1].set_title("nghiệm $Y$ tương ứng")
    axes[0].set_ylabel("$W_t$")
    axes[1].set_ylabel("$Y_t$")
    for ax in axes:
        ax.set_xlabel("thời gian $t$")
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(tick))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(tick))
    fig.tight_layout()
    out.save(fig, "sample_paths")


# --------------------------------------------------------------------------------------
# 2. Table 2 at T = 1: seeds, mean, published numbers
# --------------------------------------------------------------------------------------
def fig_table2(out, plt, main, table2, check):
    from matplotlib.lines import Line2D
    rows_top = []
    for i, m in enumerate(MODELS):
        c = main["clean"][m]
        rows_top.append({"y": i, "label": LABEL[m] + (" ($K=50$)" if m in ("rnn0", "lstm0") else ""), "model": m,
                         "values": list(c["values"]), "mean": c["mean"], "paper": PAPER["downsampling"].get(m) if m in SIG_MODELS else None})
        seed0 = c["values"][c["seeds"].index(0)]
        check.add("table2_t1", "five_clean", i, 1, num(seed0), f"{m} sạch, seed 0")
        check.add("table2_t1", "five_clean", i, 2, num(c["mean"]), f"{m} sạch, trung bình")
        check.add("table2_t1", "five_clean", i, 3, num(min(c["values"])), f"{m} sạch, điểm nhỏ nhất")
        check.add("table2_t1", "five_clean", i, 3, num(max(c["values"])), f"{m} sạch, điểm lớn nhất")
    names = {"high_frequency": "tần số cao\n(50k bước)", "downsampling": "lưới 1k", "missing_data": "bỏ 5% điểm\ncủa lưới 1k"}
    rows_bot, groups, y, k = [], [], 0.0, 0
    for reg in ("high_frequency", "downsampling", "missing_data"):
        first = y
        for m in ("rnn0", "sig_olr", "sig_rnn", "logsig_rnn"):
            e = table2["regimes"][reg].get(m, {})
            if "skipped" in e or not e.get("runs"):
                continue
            vals = np.array([r["test_mse"] for r in e["runs"]]) * 1e6
            rows_bot.append({"y": y, "label": "RNN0 (LSTM đọc $W$)" if m == "rnn0" else LABEL[m], "model": m,
                             "values": list(vals), "mean": float(vals.mean()), "paper": PAPER[reg].get(m)})
            check.add("table2_t1", "table2_t1", k, 2, num(vals[0]), f"{reg}/{m}, seed 0")
            check.add("table2_t1", "table2_t1", k, 3, num(vals.mean()), f"{reg}/{m}, trung bình")
            check.add("table2_t1", "table2_t1", k, 4, num(PAPER[reg].get(m)), f"{reg}/{m}, bài báo")
            y += 1
            k += 1
        groups.append((first, y - 1, names[reg]))
        y += 0.7
    span_top, span_bot = len(rows_top), rows_bot[-1]["y"] + 1
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 4.6), sharex=True,
                             gridspec_kw={"height_ratios": [span_top, span_bot], "hspace": 0.2})
    for ax, rows in zip(axes, (rows_top, rows_bot)):
        for r in rows:
            c = COLOR[r["model"]]
            ax.plot(r["values"], [r["y"]] * len(r["values"]), ls="none", marker="o", ms=4, color=c, alpha=0.75, mec="none")
            ax.plot([r["mean"]], [r["y"]], ls="none", marker="|", ms=13, mew=1.8, color=c)
            if r["paper"] is not None:
                ax.plot([r["paper"]], [r["y"]], ls="none", marker="D", ms=5, mfc="white", mec=EXTRA, mew=1.2)
        ax.set_yticks([r["y"] for r in rows])
        ax.set_yticklabels([r["label"] for r in rows])
        ax.set_ylim(rows[-1]["y"] + 0.6, -0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xscale("log")
    axes[0].set_title("năm mô hình của báo cáo, dữ liệu sạch trên lưới 1k (5 seed)", loc="left")
    axes[1].set_title("bản tái lập Bảng 2 tại $T=1$ (3 seed)", loc="left")
    for lo, hi, label in groups:
        axes[1].text(1.02, 0.5 * (lo + hi), label, transform=axes[1].get_yaxis_transform(), ha="left", va="center", fontsize=8)
    for lo, hi, _ in groups[:-1]:
        axes[1].axhline(hi + 0.85, color="0.7", lw=0.6)
    axes[1].set_xlim(1.7, 130)
    log_axis(axes[1].xaxis, [2, 5, 10, 20, 50, 100])
    axes[1].set_xlabel(MSE_LABEL + ", thang log")
    handles = [Line2D([], [], ls="none", marker="o", ms=4, color=GREY, label="một seed"),
               Line2D([], [], ls="none", marker="|", ms=11, mew=1.8, color=GREY, label="trung bình các seed"),
               Line2D([], [], ls="none", marker="D", ms=5, mfc="white", mec=EXTRA, mew=1.2, label="bài báo gốc (Bảng 2)")]
    axes[0].legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, handletextpad=0.3,
                   borderaxespad=0.0)
    fig.subplots_adjust(left=0.235, right=0.74, top=0.94, bottom=0.11)
    out.save(fig, "table2_t1")


# --------------------------------------------------------------------------------------
# 3. illustration: four imputations of one path
# --------------------------------------------------------------------------------------
def fig_imputation_demo(out, plt):
    from matplotlib.lines import Line2D
    rng = np.random.default_rng(SEED_IMPUTE)
    n, n_missing = 50, 10
    t = np.linspace(0.0, 1.0, n + 1)
    w = np.concatenate([[0.0], np.cumsum(rng.normal(0.0, math.sqrt(1.0 / n), n))])
    missing = np.zeros(n + 1, dtype=bool)
    missing[rng.choice(np.arange(1, n), size=n_missing, replace=False)] = True      # both endpoints are kept
    obs = ~missing
    last = np.maximum.accumulate(np.where(obs, np.arange(n + 1), 0))
    fills = [("gán 0 (chỉ $W$)", np.where(obs, w, 0.0)),
             ("trung bình quỹ đạo", np.where(obs, w, w[obs].mean())),
             ("LOCF", w[last]),
             ("tuyến tính", np.interp(t, t[obs], w[obs]))]
    fig, axes = plt.subplots(2, 4, figsize=(6.4, 3.5), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1.15, 1.0], "wspace": 0.07, "hspace": 0.12})
    for j, (name, filled) in enumerate(fills):
        top, bot = axes[0, j], axes[1, j]
        top.plot(t, w, color="0.6", lw=0.9)
        top.plot(t, filled, color=EXTRA, lw=0.9)
        top.plot(t[obs], w[obs], ls="none", marker="o", ms=1.8, color="k")
        top.plot(t[missing], filled[missing], ls="none", marker="o", ms=3.6, mfc="white", mec=EXTRA, mew=0.9)
        top.set_title(name)
        bot.axhline(0.0, color="0.6", lw=0.6)
        bot.vlines(t[1:], 0.0, np.diff(filled), color=EXTRA, lw=1.1)
        bot.plot(t[1:], np.diff(w), ls="none", marker="o", ms=1.8, color="0.35")
        bot.set_xlabel("thời gian $t$")
        bot.set_xlim(-0.03, 1.03)
        bot.set_xticks([0, 0.5, 1])
        bot.xaxis.set_major_formatter(plt.FuncFormatter(tick))
    axes[0, 0].set_ylabel("$W_t$")
    axes[1, 0].set_ylabel("số gia $\\Delta W$")
    for ax in axes[:, 0]:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(tick))
    handles = [Line2D([], [], color="0.6", lw=0.9, label="quỹ đạo đầy đủ"),
               Line2D([], [], ls="none", marker="o", ms=2.2, color="k", label="điểm quan sát được"),
               Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec=EXTRA, mew=0.9, label="giá trị điền"),
               Line2D([], [], color=EXTRA, lw=0.9, label="chuỗi sau khi điền"),
               Line2D([], [], ls="none", marker="o", ms=2.2, color="0.35", label="số gia của quỹ đạo đầy đủ"),
               Line2D([], [], ls="none", marker="|", ms=8, mew=1.1, color=EXTRA, label="số gia của chuỗi sau khi điền")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, columnspacing=1.5, handletextpad=0.5)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.93, bottom=0.235)
    out.save(fig, "imputation_demo")


# --------------------------------------------------------------------------------------
# 4. MSE ratio imputed / clean
# --------------------------------------------------------------------------------------
def fig_imputation_ratio(out, plt, main, check):
    from matplotlib.lines import Line2D
    fills = ["zero_w", "mean", "locf", "nearest", "linear", "poly2", "poly3", "pchip", "spline"]
    names = {"zero_w": "Gán 0 (chỉ $W$)", "mean": "Trung bình quỹ đạo", "locf": "LOCF", "nearest": "Điểm gần nhất",
             "linear": "Tuyến tính (bậc 1)", "poly2": "Đa thức bậc 2", "poly3": "Đa thức bậc 3", "pchip": "PCHIP",
             "spline": "Spline bậc 3"}
    rates = (0.05, 0.20, 0.50)
    tab = main["imputation9"]
    offsets = np.linspace(-0.3, 0.3, len(MODELS))
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 3.7), sharex=True, sharey=True, gridspec_kw={"wspace": 0.06})
    for i, (ax, r) in enumerate(zip(axes, rates)):
        for j in range(0, len(fills), 2):
            ax.axhspan(j - 0.5, j + 0.5, color="0.93", zorder=0)
        ax.axvline(1.0, color=GREY, lw=0.9, zorder=1)
        for j, f in enumerate(fills):
            v = f"mcar{int(round(r * 100)):02d}_keep_{f}"
            for m, off in zip(MODELS, offsets):
                cell = tab[m].get(v, {})
                if not cell.get("n"):
                    continue
                ax.plot([cell["ratio"]], [j + off], ls="none", marker=MARKER[m], ms=4.2, color=COLOR[m], mec="none", zorder=3)
                check.add("imputation_ratio", "imputation9_ratio", i * len(fills) + j, 2 + MODELS.index(m),
                          num(cell["ratio"]), f"r={r:g}, {f}, {m}")
        ax.set_title(f"$r = {int(round(r * 100))}\\%$")
        ax.set_xscale("log")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(fills)))
    axes[0].set_yticklabels([names[f] for f in fills])
    axes[0].set_ylim(len(fills) - 0.5, -0.5)
    axes[0].set_xlim(0.7, 60)
    log_axis(axes[0].xaxis, [1, 3, 10, 30])
    axes[1].set_xlabel("tỷ số MSE kiểm tra: dữ liệu đã điền / dữ liệu sạch (thang log)")
    handles = model_handles(MODELS) + [Line2D([], [], color=GREY, lw=0.9, label="tỷ số 1 (bằng dữ liệu sạch)")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, columnspacing=1.0, handletextpad=0.3)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.93, bottom=0.205)
    out.save(fig, "imputation_ratio")


# --------------------------------------------------------------------------------------
# 5. loss of the endpoint: measured against the formula of prop:endpoint
# --------------------------------------------------------------------------------------
def fig_endpoint(out, plt, main, base, bayes, check):
    from matplotlib.lines import Line2D
    rate, clean = main["rate"], main["clean"]
    rates = rate["rates"]
    ey2 = base["labels"]["strat"]["mean_y2"]
    formula_r = lambda r: ey2 * DELTA * r / (1 - r) * 1e6
    gaps = [rate["info"].get(f"{r:g}", {}).get("mean_trailing_gap") for r in rates]
    formula_g = [ey2 * DELTA * g * 1e6 for g in gaps]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    # left: (b) - (a) against the missing rate
    ax = axes[0]
    rr = np.linspace(0.03, 0.92, 200)
    ax.plot(rr, formula_r(rr), color=EXTRA, lw=1.6, zorder=2)
    ax.plot(rates, formula_g, ls="none", marker="x", ms=5.5, mew=1.3, color=EXTRA, zorder=3)
    for m in SIG_MODELS:
        diffs = [b["mean"] - a["mean"] for a, b in zip(rate["a"][m], rate["b"][m])]
        ax.plot(rates, diffs, color=COLOR[m], marker=MARKER[m], ms=4, lw=0.9, zorder=4)
        for i, d in enumerate(diffs):
            check.add("endpoint", "rate_delta", i, 4 + SIG_MODELS.index(m), num(d), f"(b)-(a), {m}, r={rates[i]:g}")
    for i, r in enumerate(rates):
        check.add("endpoint", "rate_delta", i, 8, num(formula_r(r)), f"công thức r/(1-r), r={r:g}")
        check.add("endpoint", "rate_delta", i, 9, num(formula_g[i]), f"công thức g, r={r:g}")
    ax.set_yscale("log")
    ax.set_xlim(0, 0.95)
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(tick))
    log_axis(ax.yaxis, [1, 10, 100, 1000])
    ax.set_xlabel("tỷ lệ khuyết $r$")
    ax.set_ylabel("mức tăng MSE (×1e-6)")
    ax.set_title("hiệu giữa chế độ (b) và (a)")
    ax.legend(handles=model_handles(SIG_MODELS, ms=4, line=True) + [
        Line2D([], [], color=EXTRA, lw=1.6, label="$\\mathrm{E}[Y_T^2]\\,\\delta\\,r/(1-r)$"),
        Line2D([], [], ls="none", marker="x", ms=5.5, mew=1.3, color=EXTRA, label="$\\mathrm{E}[Y_T^2]\\,\\delta\\,\\overline{g}$")],
        loc="upper left")
    # right: measured against predicted
    ax = axes[1]
    lim = (1.2, 900)
    ax.plot(lim, lim, color=GREY, lw=0.9, zorder=1)
    for m in MODELS:
        ys = [c["mean"] - clean[m]["mean"] for c in rate["c"][m]]
        ax.plot(formula_g, ys, ls="none", marker=MARKER[m], ms=4.5, mfc="none", mec=COLOR[m], mew=1.0, zorder=3)
        for i, d in enumerate(ys):
            check.add("endpoint", "endpoint", i, 3 + MODELS.index(m), num(d), f"(c)-sạch, {m}, r={rates[i]:g}")
    for i in range(len(rates)):
        check.add("endpoint", "endpoint", i, 2, num(formula_g[i]), f"công thức g, r={rates[i]:g}")
    check.add("endpoint", "rate_delta", 0, 7, num(rate["c"]["sig_olr"][0]["mean"] - clean["sig_olr"]["mean"]), "(c)-sạch, sig_olr, r=0.05")
    if bayes is not None:
        b1 = bayes["T1"]
        floor = b1["K"]["1000"]["risk"]
        xs = [e["formula"] for e in b1["end"].values()]
        ys = [e["risk"] - floor for e in b1["end"].values()]
        ax.errorbar(xs, ys, yerr=[e["se"] for e in b1["end"].values()], ls="none", marker="*", ms=8, color=EXTRA,
                    mec="k", mew=0.4, ecolor=EXTRA, elinewidth=1.0, capsize=2, zorder=4)
        for i, e in enumerate(b1["end"].values()):
            check.add("endpoint", "bayes_end", i, 2, numg(ys[i]), f"rủi ro Bayes tăng thêm, g={list(b1['end'])[i]}")
            check.add("endpoint", "bayes_end", i, 3, numg(xs[i]), f"công thức, g={list(b1['end'])[i]}")
            check.add("endpoint", "bayes_end", i, 1, numg(e["se"], 2), f"sai số chuẩn, g={list(b1['end'])[i]}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim[0], lim[1] * 25)
    log_axis(ax.xaxis, [1, 10, 100])
    log_axis(ax.yaxis, [1, 10, 100, 1000])
    ax.set_xlabel("mức tăng theo công thức (×1e-6)")
    ax.set_ylabel("mức tăng đo được (×1e-6)")
    ax.set_title("riêng tác động của điểm cuối")
    handles = model_handles(MODELS)
    for h in handles:
        h.set_markerfacecolor("none")
        h.set_markeredgewidth(1.0)
    handles = ([Line2D([], [], ls="none", marker="none", label="mô hình sạch, biến thể (c):")] + handles +
               ([Line2D([], [], ls="none", marker="*", ms=8, color=EXTRA, mec="k", mew=0.4, label="rủi ro Bayes")]
                if bayes is not None else []) +
               [Line2D([], [], color=GREY, lw=0.9, label="đường chéo")])
    ax.legend(handles=handles, loc="upper left", ncol=2, fontsize=6, framealpha=0.95, columnspacing=0.8, handletextpad=0.3)
    fig.tight_layout()
    out.save(fig, "endpoint")


# --------------------------------------------------------------------------------------
# 6. missingness mechanisms
# --------------------------------------------------------------------------------------
def fig_mechanism(out, plt, main, check):
    from matplotlib.lines import Line2D
    mech = main["mechanism"]
    order = [(None, "đầy đủ"), ("mcar20_keep_linear", "MCAR"), ("mar20_keep_linear", "MAR"),
             ("block20_keep_linear", "khối 20 điểm"), ("mnar20_keep_linear", "MNAR bão hòa")]
    offsets = np.linspace(-0.32, 0.32, len(MODELS))
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for i, (key, _) in enumerate(order):
        if i % 2 == 0:
            ax.axvspan(i - 0.5, i + 0.5, color="0.93", zorder=0)
        for m, off in zip(MODELS, offsets):
            cell = main["clean"][m] if key is None else mech[key][m]
            if not cell.get("n"):
                continue
            ax.plot([i + off] * len(cell["values"]), cell["values"], ls="none", marker=MARKER[m], ms=3.6, color=COLOR[m],
                    alpha=0.7, mec="none", zorder=3)
            ax.plot([i + off - 0.07, i + off + 0.07], [cell["mean"]] * 2, color=COLOR[m], lw=1.8, solid_capstyle="butt", zorder=4)
            check.add("mechanism", "mechanism", i, 2 + MODELS.index(m), num(cell["mean"]), f"{order[i][1]}, {m}, trung bình")
    ax.set_yscale("log")
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([label for _, label in order], fontsize=9)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    log_axis(ax.yaxis, [5, 10, 20, 50, 100, 200, 500])
    ax.set_ylabel(MSE_LABEL)
    ax.set_xlabel("cơ chế khuyết ($r = 20\\%$, điền tuyến tính)")
    handles = model_handles(MODELS) + [Line2D([], [], color=GREY, lw=1.8, label="trung bình các seed")]
    ax.legend(handles=handles, loc="upper left", ncol=3, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    out.save(fig, "mechanism")


# --------------------------------------------------------------------------------------
# 7. Kalman-RTS smoothing
# --------------------------------------------------------------------------------------
def fig_denoise(out, plt, main, check):
    from matplotlib.lines import Line2D
    den = main["denoise"]
    procs_a = [("none", 0, "không lọc"), ("kalman", 2, "Kalman–RTS")]
    procs_b = [("none", 0, "không lọc"), ("kalman", 1, "Kalman–RTS"), ("kalman_end10", 2, "Kalman–RTS, đo lặp $W_T$ 10 lần")]
    look = {"none": dict(ls="-", mfc=None), "kalman": dict(ls="--", mfc="white"), "kalman_end10": dict(ls=":", mfc="white")}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    for ax, tag, levels, procs, per_level, col0 in ((axes[0], "denA", ("0.03", "0.1", "0.3", "1"), procs_a, 5, 3),
                                                    (axes[1], "denB", ("0.01", "0.03", "0.1"), procs_b, 3, 4)):
        table = "denoise_a" if tag == "denA" else "denoise_b"
        for m in SIG_MODELS:
            for p, row, _ in procs:
                xs, ys = [], []
                for i, s in enumerate(levels):
                    cell = den.get(f"{tag}_s{s}_{p}", {}).get(m, {})
                    if not cell.get("n"):
                        continue
                    xs.append(float(s))
                    ys.append(cell["mean"])
                    check.add("denoise", table, i * per_level + row, col0 + SIG_MODELS.index(m), num(cell["mean"]),
                              f"{tag}, s={s}, {p}, {m}")
                kw = look[p]
                ax.plot(xs, ys, color=COLOR[m], ls=kw["ls"], marker=MARKER[m], ms=4.2, mew=1.0,
                        mfc=COLOR[m] if kw["mfc"] is None else kw["mfc"], mec=COLOR[m], lw=1.1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_axis(ax.xaxis, [float(s) for s in levels])
        ax.set_xlabel("độ lệch chuẩn nhiễu $s$")
        handles = [Line2D([], [], color=GREY, ls=look[p]["ls"], marker="o", ms=4.2, mew=1.0, mec=GREY, lw=1.1,
                          mfc=GREY if look[p]["mfc"] is None else "white", label=label) for p, _, label in procs]
        if tag == "denA":
            handles = model_handles(SIG_MODELS, ms=4.2) + handles
        ax.legend(handles=handles, loc="upper left", handlelength=2.6)
    axes[0].set_title("kịch bản A: sai số điền tại 20% điểm")
    axes[1].set_title("kịch bản B: nhiễu đo tại mọi điểm")
    axes[0].set_ylabel(MSE_LABEL)
    log_axis(axes[0].yaxis, [5, 10, 20, 50])
    axes[0].set_ylim(5, 110)
    log_axis(axes[1].yaxis, [10, 100, 1000])
    axes[1].set_ylim(5, 6000)
    fig.tight_layout()
    out.save(fig, "denoise")


# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seminar", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", default=os.path.join(HERE, "figures"), help="output folder of the PDF files")
    parser.add_argument("--extra", default=None, help="folder with bayes.json if not under --seminar/analytic")
    parser.add_argument("--tables", default=None, help="folder of tables/*.tex to compare the plotted values with")
    parser.add_argument("--png", action="store_true", help="also write PNG previews")
    args = parser.parse_args()
    sem = lambda *p: os.path.join(args.seminar, *p)
    main_s = load(sem("summary", "main.json"))
    base = load(sem("analytic", "baselines.json"))
    table2_t1 = load(os.path.join(args.base, "table2_T1", "table2.json"))
    candidates = [sem("analytic", "bayes.json")] + ([os.path.join(args.extra, "bayes.json")] if args.extra else [])
    bayes = next((load(c) for c in candidates if os.path.exists(c)), None)
    plt = style()
    out, check = Out(args.out, args.png), Check(args.tables)
    fig_sample_paths(out, plt)
    fig_table2(out, plt, main_s, table2_t1, check)
    fig_imputation_demo(out, plt)
    fig_imputation_ratio(out, plt, main_s, check)
    fig_endpoint(out, plt, main_s, base, bayes, check)
    fig_mechanism(out, plt, main_s, check)
    fig_denoise(out, plt, main_s, check)
    print(f"figures written to {args.out}")
    if not check.report():
        sys.exit("some plotted values do not match the tables")


if __name__ == "__main__":
    main()
