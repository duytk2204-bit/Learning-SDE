"""Build the LaTeX tables and figures of the report from the result files of the repo.

    python tools/build_assets.py --seminar <...>/Logsiq-RNN/results/seminar --base <...>/Logsiq-RNN/results

``--seminar`` holds ``summary/main.json``, ``summary/grid.json`` and ``analytic/*.json`` written by
``scripts/seminar.py``; ``--base`` holds the Table 2 runs of the reproduction (``table2_T1``,
``table2``, ``table2_ito``).  Tables go to ``tables/*.tex`` (tabular bodies, captions are in the
sections), figures to ``figures/*.pdf``.  Numbers use the Vietnamese convention: decimal comma,
dot as thousands separator.
"""
import argparse
import datetime
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = os.path.join(HERE, "tables")
FIGURES = os.path.join(HERE, "figures")

MODELS = ["rnn0", "lstm0", "sig_olr", "sig_rnn", "logsig_rnn"]
NAME = {"rnn0": r"\rnnz{}", "lstm0": r"\lstmz{}", "sig_olr": r"\sigolr{}", "sig_rnn": r"\sigrnn{}",
        "logsig_rnn": r"\logsigrnn{}"}
FILL_NAME = {"zero_tw": "Gán 0 (cả $t$ và $W$)", "zero_w": "Gán 0 (chỉ $W$)", "mean": "Trung bình quỹ đạo",
             "median": "Trung vị quỹ đạo", "locf": "LOCF", "nearest": "Điểm gần nhất", "linear": "Tuyến tính (bậc 1)",
             "poly2": "Đa thức bậc 2", "poly3": "Đa thức bậc 3", "pchip": "PCHIP", "spline": "Spline bậc 3"}


# --------------------------------------------------------------------------------------
# number formatting
# --------------------------------------------------------------------------------------
def num(x, d=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "--"
    s = f"{x:,.{d}f}"
    if s.startswith("-") and not s.strip("-0.,"):
        s = s[1:]  # a value that rounds to zero is printed without a sign
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def numg(x, sig=3):
    """Number with about ``sig`` significant digits (small values keep their digits)."""
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "--"
    if x == 0:
        return "0"
    d = max(0, sig - 1 - int(math.floor(math.log10(abs(x)))))
    return num(x, min(d, 6))


def sci(x, d=1):
    if x is None or x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    return f"${num(m, d)}\\times10^{{{e}}}$"


def ms(cell, d=2, show_n=False):
    if not cell or not cell.get("n"):
        return "--"
    if cell["n"] == 1:
        return num(cell["mean"], d)
    s = f"{num(cell['mean'], d)} $\\pm$ {num(cell['std'], d)}"
    return s + (f" ({cell['n']})" if show_n else "")


def seed0(cell):
    """Value of seed 0 of a cell (the single value of a deterministic model)."""
    if not cell or not cell.get("n"):
        return None
    if cell.get("seeds") and 0 in cell["seeds"]:
        return cell["values"][cell["seeds"].index(0)]
    return cell["mean"] if cell["n"] == 1 else None


def pct(x, d=1):
    return "--" if x is None else num(100 * x, d) + "\\%"


def stars(cell):
    p, ph = cell.get("p"), cell.get("p_holm")
    if ph is not None and not (isinstance(ph, float) and math.isnan(ph)) and ph < 0.05:
        return "$^{**}$"
    if p is not None and not (isinstance(p, float) and math.isnan(p)) and p < 0.05:
        return "$^{*}$"
    return ""


def write(name, text):
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, name + ".tex"), "w", encoding="utf-8") as handle:
        handle.write(text.strip() + "\n")


def hdr(top, bottom):
    """A two-line column header (one line when ``bottom`` is empty)."""
    return r"\begin{tabular}[b]{@{}c@{}}" + top + ((r"\\ " + bottom) if bottom else "") + r"\end{tabular}"


def tabular(cols, header, rows, rule_after=(), max_width="\\linewidth"):
    """A booktabs table, shrunk to ``max_width`` only when it would not fit."""
    lines = [f"\\begin{{adjustbox}}{{max width={max_width}}}", f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
             header + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        lines.append(r + " \\\\")
        if i in rule_after:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    return "\n".join(lines)


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------
def t_dims(prop):
    dims = prop["dims"]
    rows = []
    for m in range(1, 7):
        cells = []
        for d in ("2", "3", "5", "31"):
            e = dims[d].get(str(m))
            cells += [num(e["sig"], 0), num(e["logsig"], 0)] if e else ["--", "--"]
        rows.append(f"{m} & " + " & ".join(cells))
    header = (r"$M$ & \multicolumn{2}{c}{$d=2$} & \multicolumn{2}{c}{$d=3$} & \multicolumn{2}{c}{$d=5$} & "
              r"\multicolumn{2}{c}{$d=31$} \\ & Sig & Logsig & Sig & Logsig & Sig & Logsig & Sig & Logsig")
    write("dims", tabular("c" + "rr" * 4, header, rows))


def t_params(base):
    p = base["parameters"]
    for key, name in (("sig_olr", "param_sigolr"), ("sig_rnn", "param_sigrnn"), ("logsig_rnn", "param_logsigrnn"),
                      ("rnn0", "param_rnn0"), ("lstm0", "param_lstm0")):
        write(name, num(p[key], 0))


def t_labels(base, floor):
    rows = []
    lab = base["labels"]
    for conv, name in (("strat", "(S)"), ("ito", "(I)")):
        th = lab["theory"][conv]
        rows.append(f"$D_{{\\text{{main}}}}$, $T=1$ & {name} & 2.000 & {num(lab[conv]['mean'], 4)} & {num(th['mean'], 4)} & "
                    f"{num(lab[conv]['var'], 0)} & {num(th['variance'] * 1e6, 0)}")
    for T in ("1", "10"):
        f = floor["labels"][T]
        for conv, name in (("strat", "(S)"), ("ito", "(I)")):
            c = f[conv]
            rows.append(f"Mẫu lớn, $T={T}$ & {name} & {num(f['n'], 0)} & {num(c['mean'], 4)} & {num(c['theory']['mean'], 4)} & "
                        f"{num(c['var'], 0)} & {num(c['theory']['variance'] * 1e6, 0)}")
    header = r"Bộ dữ liệu & Nhãn & Số đường & $\overline{Y_T}$ & $\E Y_T$ & $\widehat{\Var}\,(10^{-6})$ & $\Var Y_T\,(10^{-6})$"
    write("labels", tabular("llrrrrr", header, rows, rule_after=(1,)))
    corr = [f"$T={T}$: hệ số tương quan {num(floor['labels'][T]['corr'], 4)}, bình phương trung bình độ lệch "
            f"{num(floor['labels'][T]['mean_sq_diff'], 0)}" for T in ("1", "10")]
    write("labels_note", "; ".join(corr) + ".")


def t_baselines(base, main, table2_t1):
    rows = [f"Dự báo hằng số (trung bình mẫu huấn luyện) & {num(base['constant'], 0)}"]
    for deg in ("1", "3", "5"):
        rows.append(f"Hồi quy đa thức bậc {deg} theo riêng $W_T$ & {num(base['poly_wt'][deg], 0)}")
    write("baselines", tabular("lr", r"Bộ dự báo đơn giản & MSE kiểm tra", rows))
    sc = base["simulator_check"]
    write("simcheck", f"Milstein (S) so với nghiệm đóng: {sci(sc['mse_strat_vs_closed_form'])}; Milstein (I) so với nghiệm "
                      f"đóng của phương trình Itô: {sci(sc['mse_ito_vs_closed_form'])}; nhãn (S) so với nhãn (I): "
                      f"{num(sc['mse_strat_vs_ito'] * 1e6, 0)}\\,($\\times10^{{-6}}$)")
    # Table 2 at T = 1 of the reproduction (3 seeds) next to the five models of the seminar (5 seeds)
    regimes = table2_t1["regimes"]
    rows = []
    paper = {"downsampling": {"rnn0": 7.79, "sig_olr": 3.69, "sig_rnn": 2.55, "logsig_rnn": 2.16},
             "missing_data": {"rnn0": 16.40, "sig_olr": 3.75, "sig_rnn": 3.05, "logsig_rnn": 2.91},
             "high_frequency": {"sig_olr": 2.25, "sig_rnn": 2.40, "logsig_rnn": 2.14}}
    names = {"high_frequency": "Tần số cao (50k)", "downsampling": "Lưới 1k", "missing_data": "Bỏ 5\\% điểm của 1k"}
    for reg in ("high_frequency", "downsampling", "missing_data"):
        for m in ("rnn0", "sig_olr", "sig_rnn", "logsig_rnn"):
            e = regimes[reg].get(m, {})
            if "skipped" in e or not e.get("runs"):
                continue
            vals = np.array([r["test_mse"] for r in e["runs"]]) * 1e6
            first = vals[0]
            mean_std = num(vals.mean()) + (f" $\\pm$ {num(vals.std(ddof=1))}" if len(vals) > 1 else "")
            label = {"rnn0": r"\rnnz{} (LSTM, $W$)"}.get(m, NAME[m])
            rows.append(f"{names[reg]} & {label} & {num(first)} & {mean_std} & {num(paper[reg].get(m))}")
    write("table2_t1", tabular("llrrr", r"Dữ liệu & Mô hình & 1 seed (seed 0) & 3 seed & Bài báo", rows, rule_after=(2, 6)))
    rows = []
    for key, label in [(m, NAME[m]) for m in MODELS] + [(f"{m}_steps1000", NAME[m] + " đọc $1.000$ bước") for m in ("rnn0", "lstm0")]:
        c = main["clean"].get(key, {})
        rows.append(f"{label} & {num(seed0(c))} & {ms(c)} & {num(c.get('min'))} -- {num(c.get('max'))} & "
                    f"{num(c.get('train_mse_mean'))} & {num(c.get('steps_mean'), 0)} & {num(c.get('train_time_mean'), 1)}")
    write("five_clean", tabular("lrrrrrr", r"Mô hình & Seed 0 & 5 seed & Nhỏ nhất -- lớn nhất & MSE huấn luyện & Số bước & "
                                           r"Thời gian (s)", rows, rule_after=(4,)))


def t_properties(prop):
    rows = [
        f"Bất biến tái tham số hóa (20 đa giác, chèn điểm trên cạnh) & {sci(prop['invariance_max_abs_diff'])}",
        f"Thêm nhánh đi ra rồi quay lại đúng đường cũ & {sci(prop['tree_like_max_abs_diff'])}",
        f"Lệch điểm quay về $0{{,}}05$ & {num(prop['perturbed_excursion_diff'], 3)}",
        f"Xáo trộn $S^1S^2-S^{{12}}-S^{{21}}$ trên $D_{{\\text{{main}}}}$ & {sci(prop['shuffle_12'])}",
        f"Xáo trộn $(S^2)^2-2S^{{22}}$ trên $D_{{\\text{{main}}}}$ & {sci(prop['shuffle_22'])}",
    ]
    write("table1_checks", tabular("lr", r"Kiểm tra (Signature bậc 5) & Sai khác lớn nhất", rows))
    rows = []
    for m in ("3", "4", "5"):
        u = prop["universality"][m]
        rows.append(f"{m} & {u['sig_dim']} & {num(u['sig_olr'])} & {u['logsig_dim']} & {num(u['logsig_olr'])}")
    write("universality", tabular("crrrr", r"Bậc & Số chiều Sig & Hồi quy trên Sig & Số chiều Logsig & Hồi quy trên Logsig", rows))
    eq = prop["drop_vs_linear"]
    write("equivalence", tabular("crr", r"Tỷ lệ khuyết & Sai khác tuyệt đối lớn nhất & Sai khác tương đối lớn nhất",
                                 [f"{pct(float(r), 0)} & {sci(v['max_abs'])} & {sci(v['max_rel'])}" for r, v in eq.items()]))
    dist = prop["distortion"]
    rows = []
    for rate in ("0.05", "0.2"):
        for meth in ("zero_tw", "zero_w", "mean", "median", "locf", "linear"):
            d = dist[f"{rate}|{meth}"]
            rows.append(f"{pct(float(rate), 0)} & {FILL_NAME[meth]} & {num(d['rms_error'], 4)} & {num(d['spike_ratio'])} & "
                        f"{num(d['qv_ratio'])} & {pct(d['levy_rel_dev'], 2)} & {pct(d['rho_a12'], 2)}")
    write("distortion", tabular("llrrrrr", r"$r$ & Cách điền & RMS$(e)$ & Tỷ số xung nhọn & Tỷ số biến phân bậc 2 & "
                                           r"Lệch $A_{12}$ ($N=4$) & $\rho(A_{12})$ toàn cục", rows, rule_after=(5,)))
    rows = []
    for rate in ("0.05", "0.2", "0.5"):
        for meth in ("zero_w", "mean", "locf", "nearest", "linear", "poly2", "poly3", "pchip", "spline"):
            d = dist[f"{rate}|{meth}"]
            rows.append(f"{pct(float(rate), 0)} & {FILL_NAME[meth]} & {num(d['rms_error'], 4)} & {num(d['spike_ratio'])} & "
                        f"{pct(d['levy_rel_dev'], 2)}")
    write("distortion9", tabular("llrrr", r"$r$ & Cách điền & RMS$(e)$ & Tỷ số xung nhọn & Lệch $A_{12}$ ($N=4$)", rows,
                                 rule_after=(8, 17)))
    poly = prop["polynomial"]
    rows = []
    names = {"sig_global": "Signature toàn cục, bậc 5", "logsig_global": "Log-signature toàn cục, bậc 5",
             "sig_seg": "Signature 4 đoạn, bậc 4", "logsig_seg": "Log-signature 4 đoạn, bậc 4"}
    for kind, label in names.items():
        first = True
        for k, e in sorted(poly[kind].items(), key=lambda kv: int(kv[0])):
            if e["rel_dev_s2"] == 0:
                continue
            rows.append(f"{label if first else ''} & {k} & {e['n_coords']} & {sci(e['finite_difference_rel'])} & "
                        f"{num(e['slope_small'])} & {num(e['slope_large'])} & {pct(e['rel_dev_s0.1'], 2)} & {pct(e['rel_dev_s2'], 1)}")
            first = False
    write("polynomial", tabular("lcrrrrrr", r"Bộ đặc trưng & $|w|_W$ & Số tọa độ & Sai phân cấp $k{+}1$ & Độ dốc ($s\le0{,}05$) & "
                                            r"Độ dốc ($s\ge1$) & Lệch ở $s=0{,}1$ & Lệch ở $s=2$", rows))
    c = poly["counts_depth4"]
    write("wcounts", tabular("lrrrrrr", r"Vector bậc $M=4$ & $|w|_W=0$ & 1 & 2 & 3 & 4 & Tỷ lệ tọa độ tuyến tính đúng",
                             [f"Signature (30 tọa độ) & " + " & ".join(map(str, c["sig"])) + f" & {c['sig'][1]}/{sum(c['sig'][1:])} = {pct(c['sig'][1] / sum(c['sig'][1:]))}",
                              f"Log-signature (8 tọa độ) & " + " & ".join(map(str, c["logsig"])) + f" & {c['logsig'][1]}/{sum(c['logsig'][1:])} = {pct(c['logsig'][1] / sum(c['logsig'][1:]))}"]))


def t_imputation(main, key, fills, rates, name, ratio_name):
    tab = main[key]
    rows, rows_r = [], []
    clean = main["clean"]
    rows.append("0\\% & Đầy đủ & " + " & ".join(ms(clean[m]) for m in MODELS))
    for r in rates:
        for f in fills:
            v = f"mcar{int(round(r * 100)):02d}_keep_{f}"
            rows.append(f"{pct(r, 0)} & {FILL_NAME[f]} & " + " & ".join(ms(tab[m].get(v)) for m in MODELS))
            rows_r.append(f"{pct(r, 0)} & {FILL_NAME[f]} & " + " & ".join(
                (num(tab[m][v]["ratio"]) + "$\\times$" + stars(tab[m][v])) if tab[m].get(v, {}).get("n") else "--" for m in MODELS))
    header = "$r$ & Cách điền & " + " & ".join(NAME[m] for m in MODELS)
    breaks = tuple(len(fills) * (i + 1) for i in range(len(rates) - 1))
    write(name, tabular("ll" + "r" * 5, header, rows, rule_after=(0,) + breaks))
    write(ratio_name, tabular("ll" + "r" * 5, header, rows_r, rule_after=tuple(b - 1 for b in breaks)))


def t_dose(main, prop):
    dose = main["dose"]
    levels = dose["levels"]
    rows = []
    for i, s in enumerate(levels):
        cells = []
        for m in MODELS:
            c = dose["retrain"][m][i]
            base = dose["retrain"][m][0]
            ratio = c["mean"] / base["mean"] if c.get("n") and base.get("n") else None
            cells.append(f"{ms(c)} ({num(ratio)}$\\times$)" if ratio else ms(c))
        rows.append(f"{num(s, 2)} & " + " & ".join(cells))
    write("dose_retrain", tabular("l" + "r" * 5, "$s$ & " + " & ".join(NAME[m] for m in MODELS), rows))
    rows = []
    for i, s in enumerate(levels):
        rows.append(f"{num(s, 2)} & " + " & ".join(
            f"{num(dose['frozen'][m][i].get('mean'))}" for m in MODELS))
    write("dose_frozen", tabular("l" + "r" * 5, "$s$ & " + " & ".join(NAME[m] for m in MODELS), rows))
    rows = []
    for m in MODELS:
        th = dose["threshold"].get(m, {})
        rows.append(f"{NAME[m]} & {num(th.get('retrain'), 2) if th.get('retrain') is not None else 'không vượt'} & "
                    f"{num(th.get('frozen'), 2) if th.get('frozen') is not None else 'không vượt'}")
    write("dose_threshold", tabular("lrr", r"Mô hình & $s^*$ khi huấn luyện lại & $s^*$ khi đóng băng", rows))
    # threshold rule of the frozen models: Delta MSE ~ c_f r s^2 fitted on s <= 0.2, s* = sqrt(0.1 MSE0 / (c_f r))
    r_dose = 0.05
    rows = []
    for m in MODELS:
        fr = dose["frozen"][m]
        if not all(c.get("n") for c in fr):
            continue
        base = fr[0]["mean"]
        small = [(s, c["mean"] - base) for s, c in zip(levels, fr) if 0 < s <= 0.2]
        c_f = sum(d * s ** 2 for s, d in small) / (r_dose * sum(s ** 4 for s, _ in small))
        s_pred = math.sqrt(0.1 * base / (c_f * r_dose)) if c_f > 0 else None
        cross = None
        for (s0, c0), (s1, c1) in zip(zip(levels, fr), zip(levels[1:], fr[1:])):
            if c1["mean"] > 1.1 * base:
                lo = max(c0["mean"], base)
                cross = s0 + (s1 - s0) * (1.1 * base - lo) / (c1["mean"] - lo) if c1["mean"] > lo else s1
                break
        th = dose["threshold"].get(m, {}).get("frozen")
        rows.append(f"{NAME[m]} & {num(base)} & {numg(c_f, 3)} & {num(s_pred, 2) if s_pred else '--'} & "
                    f"{num(cross, 2) if cross is not None else '--'} & {num(th, 2) if th is not None else 'không vượt'}")
    write("dose_cf", tabular("lrrrrr", r"Mô hình & MSE sạch & $c_f$ ($\times10^{-6}$) & $s^*$ dự báo & $s$ vượt $10\%$ (nội suy) & "
                                       r"$s^*$ (vượt $10\%$ và $2$ SE)", rows))


def t_rate(main, base):
    rate = main["rate"]
    rates = rate["rates"]
    rows = []
    for i, r in enumerate(rates):
        rows.append(f"{pct(r, 0)} & " + " & ".join(num(rate["a"][m][i].get("mean")) for m in MODELS) + " & " +
                    " & ".join(num(rate["b"][m][i].get("mean")) for m in MODELS))
    clean = main["clean"]
    rows.insert(0, "0\\% & " + " & ".join(num(clean[m].get("mean")) for m in MODELS) * 1 + " & " +
                " & ".join(num(clean[m].get("mean")) for m in MODELS))
    short = {"rnn0": "RNN\\textsubscript{0}", "lstm0": "LSTM\\textsubscript{0}", "sig_olr": "OLR", "sig_rnn": "Sig",
             "logsig_rnn": "Logsig"}
    header = (r"& \multicolumn{5}{c}{(a) Điểm cuối luôn có} & \multicolumn{5}{c}{(b) Điểm cuối có thể mất} \\ "
              r"\cmidrule(lr){2-6}\cmidrule(lr){7-11} $r$ & " + " & ".join(short[m] for m in MODELS) * 1 + " & " +
              " & ".join(short[m] for m in MODELS))
    write("rate_ab", tabular("l" + "r" * 10, header, rows, rule_after=(0,)))
    # Delta MSE (b) - (a) vs the formula
    ey2 = base["labels"]["strat"]["mean_y2"]
    delta = 1e-3
    rows = []
    for i, r in enumerate(rates):
        info = rate["info"].get(f"{r:g}", {})
        eg = info.get("mean_trailing_gap")
        diffs = []
        for m in ("sig_olr", "sig_rnn", "logsig_rnn"):
            a, b = rate["a"][m][i], rate["b"][m][i]
            diffs.append(num(b["mean"] - a["mean"]) if a.get("n") and b.get("n") else "--")
        c_olr = rate["c"]["sig_olr"][i].get("mean")
        clean_olr = clean["sig_olr"].get("mean")
        rows.append(f"{pct(r, 0)} & {pct(info.get('end_lost_fraction'), 1)} & {num(eg, 2)} & {num(r / (1 - r), 2)} & "
                    + " & ".join(diffs) + f" & {num(c_olr - clean_olr if c_olr is not None else None)} & "
                    f"{num(ey2 * delta * r / (1 - r) * 1e6)} & {num(ey2 * delta * eg * 1e6) if eg is not None else '--'}")
    header = (r"$r$ & Mất $W_T$ & $\overline{g}$ & $\frac{r}{1-r}$ & \multicolumn{3}{c}{(b)$-$(a): OLR / Sig / Logsig} & "
              r"(c)$-$sạch, OLR & $\E[Y_T^2]\delta\frac{r}{1-r}$ & $\E[Y_T^2]\delta\,\overline{g}$")
    write("rate_delta", tabular("lrrr" + "rrr" + "rrr", header, rows))
    rows = []
    for i, r in enumerate(rates):
        rows.append(f"{pct(r, 0)} & " + " & ".join(f"{num(rate['frozen_a'][m][i].get('mean'))} / {num(rate['a'][m][i].get('mean'))}"
                                                  for m in ("sig_olr", "sig_rnn", "logsig_rnn", "lstm0")))
    write("rate_frozen", tabular("lrrrr", r"$r$ & \sigolr{} & \sigrnn{} & \logsigrnn{} & \lstmz{}", rows))


def t_mechanism(main, mech_dev):
    mech = main["mechanism"]
    order = [("mcar20_keep_linear", "MCAR"), ("mar20_keep_linear", "MAR"), ("block20_keep_linear", "Khối 20 điểm"),
             ("mnar20_keep_linear", "MNAR bão hòa ($|W|>c$)")]
    rows = ["Đầy đủ & -- & " + " & ".join(ms(main["clean"][m]) for m in MODELS)]
    for key, label in order:
        info = mech[key]["sig_olr"].get("info", {})
        rows.append(f"{label} & {pct(info.get('missing_fraction'), 1)} & " + " & ".join(
            ms(mech[key][m]) + stars(mech[key][m]) for m in MODELS))
    write("mechanism", tabular("ll" + "r" * 5, r"Cơ chế ($r=20\%$) & Tỷ lệ thực & " + " & ".join(NAME[m] for m in MODELS),
                               rows, rule_after=(0,)))


def t_floor(floor):
    rows = []
    for key, label in (("1|strat", "$T=1$, nhãn (S)"), ("1|ito", "$T=1$, nhãn (I)"), ("10|strat", "$T=10$, nhãn (S)"),
                       ("10|ito", "$T=10$, nhãn (I)")):
        f = floor["floor"][key]
        conv = floor["convergence"][key]
        rows.append(f"{label} & {num(f['n_train'], 0)}/{num(f['n_test'], 0)} & {num(f['train_mse'])} & {num(f['test_mse'])} & "
                    f"{num(f['test_mse'] / 3.69, 1)} & {num(conv.get('1600'))} & {pct(f['share_top1pct'], 0)}")
    write("floor", tabular("lrrrrrr", r"Thiết lập & Huấn luyện/kiểm tra & Train MSE & Test MSE & Test/3,69 & Test MSE ($n=1.600$) & "
                                      r"1\% mẫu lớn nhất", rows))
    rows = []
    for key in ("1|strat", "1|ito", "10|strat", "10|ito"):
        conv = floor["convergence"][key]
        rows.append(key.replace("|strat", ", (S)").replace("|ito", ", (I)").replace("1,", "$T=1$,").replace("10,", "$T=10$,") + " & " +
                    " & ".join(num(conv.get(n)) for n in ("400", "1600", "4000", "8000", "16000")))
    write("floor_conv", tabular("lrrrrr", r"Thiết lập & $n=400$ & $1.600$ & $4.000$ & $8.000$ & $16.000$", rows))
    rows = []
    for key, label in (("strat|1k|2000/200", "(S), lưới 1k, 2.000/200"), ("ito|1k|2000/200", "(I), lưới 1k, 2.000/200"),
                       ("strat|50k|2000/200", "(S), lưới 50k, 2.000/200"), ("ito|50k|2000/200", "(I), lưới 50k, 2.000/200"),
                       ("strat|1k|1600/400", "(S), lưới 1k, 1.600/400"), ("ito|1k|1600/400", "(I), lưới 1k, 1.600/400")):
        d = floor["distribution"].get(key)
        if not d:
            continue
        rows.append(f"{label} & {num(d['median'])} & [{num(d['q025'])}; {num(d['q975'])}] & {num(d['min'])} & {num(d['max'])} & "
                    f"{num(d['mean'])} & {pct(d['p_le_3.69'])} & {pct(d['p_le_2.25'])}")
    write("olr400", tabular("lrrrrrrr", r"Nhãn, lưới, chia & Trung vị & Khoảng 95\% & Nhỏ nhất & Lớn nhất & Trung bình & "
                                        r"$\Pr(\le3{,}69)$ & $\Pr(\le2{,}25)$", rows))
    write("olr400_n", str(floor["n_datasets"]))
    write("numbers", r"\newcommand{\olrN}{" + num(floor["n_datasets"], 0) + "}")


def t_truncation(trunc):
    rows = []
    for m in range(1, 11):
        rk = trunc["rank"].get(f"m{m}|n1600", {})
        cells = [num(trunc["cells"].get(f"m{m}|n{n}", {}).get("test_mse"), 2 if m >= 5 else 0)
                 for n in (100, 200, 400, 800, 1600, 8000)]
        tr = trunc["cells"].get(f"m{m}|n1600", {}).get("train_mse")
        rows.append(f"{m} & {rk.get('columns', '--')} & {rk.get('rank', '--')} & {num(tr, 3 if m >= 6 else 1)} & " + " & ".join(cells))
    write("truncation", tabular("rrrr" + "r" * 6, r"$m$ & Số cột & Hạng & Train ($n=1.600$) & $n=100$ & $200$ & $400$ & $800$ & "
                                                   r"$1.600$ & $8.000$", rows))
    rows = [f"$m={k.split('|')[0][1:]}$, $n={k.split('|')[1][1:]}$ & {num(trunc['cells'][k]['test_mse'])} & {num(v['test_mse'])} & "
            f"{sci(v['lambda'], 0)}" for k, v in trunc["ridge"].items()]
    write("ridge", tabular("lrrr", r"Cấu hình & Bình phương tối thiểu & Ridge (CV 5 phần) & $\lambda$", rows))


def t_grid(grid):
    cells = grid["cells"]
    for T in ("1", "10"):
        for model, mlist in (("logsig_rnn", range(1, 6)), ("sig_rnn", range(2, 6))):
            rows = []
            for n in grid["N"]:
                du = (1.0 if T == "1" else 10.0) / n
                vals = []
                for m in mlist:
                    c = cells.get(f"T{T}|{model}|N{n}|m{m}")
                    vals.append(num(c["mean"], 2 if (c and c["mean"] < 100) else 0) if c else "--")
                rows.append(f"{n} & {num(du, 3)} & " + " & ".join(vals))
            write(f"grid_{model}_T{T}", tabular("rr" + "r" * len(mlist), "$N$ & $\\Delta u$ & " +
                                                " & ".join(f"$m={m}$" for m in mlist), rows,
                                                max_width="0.49\\linewidth" if model == "sig_rnn" else "\\linewidth"))
    seeds = sorted({len(c.get("seeds", [])) for c in cells.values()})
    write("grid_seeds", ", ".join(map(str, seeds)))


def t_counter(ce):
    ab = ce["ablation"]
    names = {"full": "Phương trình đầy đủ~\\eqref{eq:sde}", "no_noise": "Bỏ nhiễu điều khiển ($w\\equiv0$)",
             "no_forcing_y0_1": "Bỏ nguồn $f$, $Y_0=1$", "no_mean_reversion": "Bỏ lực kéo hồi phục ($a=0$)",
             "no_forcing_no_reversion_y0_1": "Bỏ nguồn và lực kéo, $Y_0=1$", "constant_forcing": "Nguồn hằng $f\\equiv1$"}
    rows = [f"{names[k]} & {num(v['late'], 5)} & {num(v['early'], 5)} & {num(v['diff'], 5)}" for k, v in ab.items()]
    write("ablation", tabular("lrrr", r"Biến thể phương trình & $Y_{10}(w_A)$ (muộn) & $Y_{10}(w_B)$ (sớm) & Hiệu", rows))
    reg = ce["ramp_family"]["regression"]
    rows = []
    for k, label in (("global|m1", "toàn cục, $m=1$"), ("global|m2", "toàn cục, $m=2$"), ("global|m3", "toàn cục, $m=3$"),
                     ("global|m4", "toàn cục, $m=4$"), ("global|m5", "toàn cục, $m=5$"), ("N10|m1", "$N=10$, $m=1$"),
                     ("N10|m2", "$N=10$, $m=2$"), ("N10|m3", "$N=10$, $m=3$")):
        r = reg[k]
        rows.append(f"{label} & {r['n_varying']}/{r['n_coords']} & {num(r['r2'], 4)} & {num(r['r2_cv'], 4)}")
    write("ramp_regression", tabular("lrrr", r"Đặc trưng & Tọa độ đổi theo $\tau$ & $R^2$ (trong mẫu) & $R^2$ (CV 5 phần)", rows))
    rows = []
    names = {"c=1,dur=0.1,T=10": "Gốc ($c=1$, tăng trong $0{,}1$, $T=10$)", "c=-1": "Đảo dấu biên ($c=-1$)",
             "c=2": "Nhân đôi biên ($c=2$)", "dur=2.5": "Thời gian tăng $2{,}5$", "T=1": "$T=1$ (tăng trong $0{,}01$)",
             "closed,T=10": "Khứ hồi ($c=0$), $T=10$", "closed,T=1": "Khứ hồi ($c=0$), $T=1$"}
    for k, v in ce["boundary"].items():
        rows.append(f"{names[k]} & {num(v['y_early'], 4)} & {num(v['y_late'], 4)} & {num(v['diff'], 4)} & "
                    f"{num(v['a12_early'], 3)} & {num(v['a12_late'], 3)} & {v['min_degree']}")
    write("boundary", tabular("lrrrrrc", r"Thiết lập & $Y_T$ sớm & $Y_T$ muộn & Hiệu & $A_{12}$ sớm & $A_{12}$ muộn & Bậc tối thiểu", rows))
    cl = ce["closed_excursions"]
    write("closed_spread", tabular("lrrrr", r"Độ lệch chuẩn theo $\tau$ & Bậc 1 & Bậc 2 & Bậc 3 & Bậc 4",
                                   ["Signature toàn cục & " + " & ".join(sci(cl['spread_by_level'][f'level{k}'], 1)
                                                                         if cl['spread_by_level'][f'level{k}'] > 1e-12 else "0"
                                                                         for k in range(1, 5))]))
    b = cl["S112_intercept"]
    write("closed_s112", f"$S^{{112}}\\approx{num(cl['S112_slope'], 3)}\\,\\tau{'-' if b < 0 else '+'}{num(abs(b), 3)}$")


def t_interp(interp):
    sig_names = {"brownian": "Brown", "fbm_h025": "fBM $H{=}0{,}25$", "fbm_h075": "fBM $H{=}0{,}75$", "ou": "OU",
                 "smooth": "Trơn"}
    methods = ["mean", "locf", "nearest", "linear", "poly2", "poly3", "pchip", "spline"]
    npts = {"mean": "mọi điểm", "locf": "1", "nearest": "1", "linear": "2", "poly2": "3", "poly3": "4", "pchip": "4",
            "spline": "mọi điểm"}
    rows = []
    for meth in methods:
        vals = [interp["rms"][f"0.2|{s}|{meth}"] for s in sig_names]
        rows.append(f"{FILL_NAME[meth]} & {npts[meth]} & {num(interp['time_ms'][f'brownian|{meth}'], 0)} & " +
                    " & ".join(num(v, 3) for v in vals))
    write("interp_rms", tabular("llr" + "r" * 5, r"Cách điền & Số điểm dùng & Thời gian (ms) & " + " & ".join(sig_names.values()), rows))
    rows = []
    for meth in ("mean", "locf", "nearest", "linear", "poly2", "poly3", "pchip", "spline"):
        rows.append(f"{FILL_NAME[meth]} & " + " & ".join(num(interp['rms'][f'{r}|brownian|{meth}|raw'], 4) for r in ("0.05", "0.2", "0.5")))
    for key, label in (("linear", "Lý thuyết cầu Brown, tuyến tính"), ("locf", "Lý thuyết, LOCF"), ("nearest", "Lý thuyết, điểm gần nhất")):
        rows.append(f"{label} & " + " & ".join(num(interp['theory'][r][key], 4) for r in ("0.05", "0.2", "0.5")))
    write("interp_theory", tabular("lrrr", r"Cách điền (Brown, đơn vị gốc) & $r=5\%$ & $r=20\%$ & $r=50\%$", rows, rule_after=(7,)))
    rows = []
    for s, label in sig_names.items():
        w = interp["weights"][s]
        rows.append(f"{label} & {num(w['2']['rms'], 4)} & {num(w['4']['rms'], 4)} & {num(w['6']['rms'], 4)} & "
                    f"({'; '.join(num(x, 3) for x in w['4']['weights'])})")
    write("interp_weights", tabular("lrrrl", r"Tín hiệu & 2 điểm & 4 điểm & 6 điểm & Trọng số học được (4 điểm)", rows))
    rows = []
    for s, label in sig_names.items():
        cells = []
        for r in ("0.05", "0.2", "0.5"):
            sv = interp["self_validation"][f"{r}|{s}"]
            cells.append(f"{FILL_NAME[sv['chosen']].split(' (')[0]} / {FILL_NAME[sv['best']].split(' (')[0]}")
        rows.append(f"{label} & " + " & ".join(cells))
    write("interp_selfval", tabular("llll", r"Tín hiệu & $r=5\%$ & $r=20\%$ & $r=50\%$", rows))
    i = interp["inputs"]
    write("inputs_check", tabular("lr", r"Kiểm tra đầu vào $D_{\text{main}}$ & Giá trị", [
        f"Trung bình số gia & {sci(i['mean_increment'])}",
        f"Phương sai số gia $/\\,\\delta$ & {num(i['var_increment_over_dt'], 4)}",
        f"Tự tương quan trễ 1 của số gia & {num(i['lag1_autocorr'], 4)}",
        f"Biến phân bậc hai trung bình (lý thuyết $T=1$) & {num(i['quadratic_variation_mean'], 4)}",
        f"Độ nhọn của số gia chuẩn hóa (chuẩn: 3) & {num(i['kurtosis'], 3)}",
        f"Giá trị $p$ kiểm định Kolmogorov--Smirnov với $\\mathcal N(0,1)$ & {num(i['ks_pvalue'], 3)}",
        f"Tương quan trung bình giữa $W_t$ và $\\sin(\\pi t)$ & {num(i['corr_w_sin'], 3)}",
    ]))


def t_steps(main):
    st = main["steps"]
    rows = []
    for i, k in enumerate(st["K"]):
        cells = []
        for m in ("rnn0", "lstm0"):
            c = st["clean"][m][i]
            cells += [ms(c), num(c.get("train_mse_mean")), num(c.get("train_time_mean"), 0)]
        rows.append(f"{num(k, 0)} & {numg(math.pi / k, 2)} & " + " & ".join(cells))
    header = (r"& & \multicolumn{3}{c}{\rnnz{}} & \multicolumn{3}{c}{\lstmz{}} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8} "
              r"$K$ & $\Delta t\cdot\pi$ & Test MSE & Train MSE & Thời gian (s) & Test MSE & Train MSE & Thời gian (s)")
    write("steps_clean", tabular("rr" + "rrr" * 2, header, rows))
    rows = []
    variants = [("clean", "Đầy đủ"), ("mcar05_keep_zero_tw", "5\\%, gán 0"), ("mcar05_keep_linear", "5\\%, tuyến tính"),
                ("mcar20_keep_zero_tw", "20\\%, gán 0"), ("mcar20_keep_linear", "20\\%, tuyến tính")]
    k_index = {k: i for i, k in enumerate(st["K"])}
    for v, label in variants:
        cells = []
        for m in ("rnn0", "lstm0"):
            for k in (50, 1000):
                if v == "clean":
                    c = st["clean"][m][k_index[k]]
                else:
                    c = st["missing"][m].get(f"K{k}_{v}", {})
                cells.append(ms(c))
        rows.append(f"{label} & " + " & ".join(cells))
    header = (r"& \multicolumn{2}{c}{\rnnz{}} & \multicolumn{2}{c}{\lstmz{}} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5} "
              r"Dữ liệu & 50 bước & 1.000 bước & 50 bước & 1.000 bước")
    write("steps_missing", tabular("lrrrr", header, rows))


def t_ratios(main):
    clean = main["clean"]
    st = main["steps"]
    k_index = {k: i for i, k in enumerate(st["K"])}
    best = {}
    for m in ("rnn0", "lstm0"):
        means = [c.get("mean", float("inf")) for c in st["clean"][m]]
        best[m] = st["K"][int(np.argmin(means))]
    rows = []
    for m, label in (("rnn0", r"\rnnz{} (50 bước)"), ("lstm0", r"\lstmz{} (50 bước)")):
        rows.append(f"{label} & {num(clean[m]['mean'])} & " + " & ".join(num(clean[m]['mean'] / clean[s]['mean'], 1)
                                                                        for s in ("sig_olr", "sig_rnn", "logsig_rnn")))
    for m, label in (("rnn0", r"\rnnz{} (1.000 bước)"), ("lstm0", r"\lstmz{} (1.000 bước)")):
        c = st["clean"][m][k_index[1000]]
        rows.append(f"{label} & {num(c['mean'])} & " + " & ".join(num(c['mean'] / clean[s]['mean'], 1)
                                                                for s in ("sig_olr", "sig_rnn", "logsig_rnn")))
    for m in ("rnn0", "lstm0"):
        c = st["clean"][m][k_index[best[m]]]
        rows.append(f"{NAME[m]} ($K^*={best[m]}$) & {num(c['mean'])} & " + " & ".join(num(c['mean'] / clean[s]['mean'], 1)
                                                                                 for s in ("sig_olr", "sig_rnn", "logsig_rnn")))
    write("ratios", tabular("lrrrr", r"Mô hình chuỗi thô & MSE & chia \sigolr{} & chia \sigrnn{} & chia \logsigrnn{}", rows))
    write("best_k", f"{best['rnn0']} (\\rnnz{{}}) và {best['lstm0']} (\\lstmz{{}})")


def t_denoise(main):
    den = main["denoise"]
    procs = [("none", "Không lọc"), ("relinear", "Bỏ giá trị điền, nối thẳng lại"), ("kalman", "Kalman--RTS ($\\hat s$ ước lượng)"),
             ("hampel", "Hampel (tự dò vị trí)"), ("movavg5", "Trung bình trượt 5 điểm")]
    rows = []
    for s in ("0.03", "0.1", "0.3", "1"):
        for p, label in procs:
            v = den.get(f"denA_s{s}_{p}", {})
            info = next((v[m]["info"] for m in ("sig_olr", "sig_rnn", "logsig_rnn") if v.get(m, {}).get("info")), {})
            rows.append(f"{num(float(s), 2)} & {label} & {num(info.get('s'), 4) if info.get('s') is not None else '--'} & " +
                        " & ".join(ms(v.get(m)) for m in ("sig_olr", "sig_rnn", "logsig_rnn")))
    write("denoise_a", tabular("llr" + "rrr", r"$s$ & Cách xử lý & $\hat s$ & \sigolr{} & \sigrnn{} & \logsigrnn{}", rows,
                               rule_after=(4, 9, 14)))
    rows = []
    for s in ("0.01", "0.03", "0.1"):
        for p, label in (("none", "Không lọc"), ("kalman", "Kalman--RTS"), ("kalman_end10", "Kalman--RTS, đo lặp $W_T$ 10 lần")):
            v = den.get(f"denB_s{s}_{p}", {})
            info = next((v[m]["info"] for m in ("sig_olr", "sig_rnn", "logsig_rnn") if v.get(m, {}).get("info")), {})
            rows.append(f"{num(float(s), 2)} & {label} & {num(info.get('s'), 4) if info.get('s') is not None else '--'} & "
                        f"{num(info.get('q', float('nan')) / 1e-3, 3) if info.get('q') is not None else '--'} & " +
                        " & ".join(ms(v.get(m)) for m in ("sig_olr", "sig_rnn", "logsig_rnn")))
    write("denoise_b", tabular("llrr" + "rrr", r"$s$ & Cách xử lý & $\hat s$ & $\hat q/\delta$ & \sigolr{} & \sigrnn{} & \logsigrnn{}",
                               rows, rule_after=(2, 5)))


def t_endpoint(main, base):
    rate, clean = main["rate"], main["clean"]
    ey2 = base["labels"]["strat"]["mean_y2"]
    rows = []
    for i, r in enumerate(rate["rates"]):
        info = rate["info"].get(f"{r:g}", {})
        eg = info.get("mean_trailing_gap")
        cells = []
        for m in MODELS:
            c, fb, c0 = rate["c"][m][i], rate["frozen_b"][m][i], clean[m]
            if c.get("n") and c0.get("n"):
                d = c["mean"] - c0["mean"]
                share = d / (fb["mean"] - c0["mean"]) if fb.get("n") and fb["mean"] - c0["mean"] > 0 else None
                cells.append(num(d) + (f" ({pct(share, 0)})" if share is not None else ""))
            else:
                cells.append("--")
        rows.append(f"{pct(r, 0)} & {num(eg, 2)} & {num(ey2 * 1e-3 * eg * 1e6) if eg is not None else '--'} & " + " & ".join(cells))
    write("endpoint", tabular("lrr" + "r" * 5, r"$r$ & $\overline g$ & $\E[Y_T^2]\delta\overline g$ & " +
                              " & ".join(NAME[m] for m in MODELS), rows))


def t_geometry(geom):
    if geom is None:
        for name in ("dose_geometry", "mechanism_geometry"):
            write(name, r"\textit{(chưa có số liệu)}")
        return
    rows = []
    for s_, d in geom["dose"].items():
        rows.append(f"{num(float(s_), 2)} & {num(d['rms_error'], 3)} & {num(d['spike_ratio'])} & {num(d['qv_ratio'])} ({num(d['qv_theory'])}) & "
                    f"{pct(d['levy_rel_dev'], 2)} & {num(d['rho_a12'], 4)} ({num(d['rho_theory'], 4)})")
    write("dose_geometry", tabular("rrrrrr", "$s$ & RMS$(e)$ & " + " & ".join([
        hdr("Tỷ số", "xung nhọn"), hdr("Tỷ số biến phân", "bậc 2 (lý thuyết)"), hdr(r"Lệch $A_{12}$", r"đoạn ($N=4$)"),
        hdr(r"$\rho(A_{12})$", "(lý thuyết)")]), rows))
    names = {"mcar20_keep_linear": "MCAR", "mar20_keep_linear": "MAR", "block20_keep_linear": "Khối 20 điểm",
             "mnar20_keep_linear": "MNAR bão hòa"}
    rows = []
    for k, label in names.items():
        d = geom["mechanism"].get(k)
        if not d:
            continue
        rows.append(f"{label} & {pct(d['missing_fraction'], 1)} & {num(d['gaps_per_path'], 1)} & {num(d['missing_per_gap'], 2)} & "
                    f"{d['max_gap'] - 1} & {numg(d['levy_rms_pred'] * 1e3, 3)} & {numg(d['levy_rms_meas'] * 1e3, 3)} & {pct(d['levy_rel_dev'], 1)} & "
                    f"{num(d['abs_bias'], 4)} & {num(d['mean_time_missing'], 2)}")
    write("mechanism_geometry", tabular("lrrrrrrrrr", "Cơ chế & " + " & ".join([
        hdr("Tỷ lệ", "thực"), hdr("Khoảng trống", "mỗi quỹ đạo"), hdr("Điểm", "mỗi khoảng"), hdr("Khoảng", "dài nhất"),
        hdr(r"Lệch $A_{12}$, lý", r"thuyết ($10^{-3}$)"), hdr(r"Lệch $A_{12}$, đo", r"được ($10^{-3}$)"),
        hdr(r"Lệch $A_{12}$", r"đoạn ($N=4$)"), hdr(r"$\overline{|\widehat W|-|W|}$", ""), hdr(r"$\bar t$ điểm", "khuyết")]), rows))


def t_bayes(bayes, main):
    if bayes is None:
        for name in ("bayes_k", "bayes_missing", "bayes_end", "bayes_t10"):
            write(name, r"\textit{(chưa có số liệu)}")
        return
    b1 = bayes["T1"]
    st = main.get("steps", {})
    k_index = {k: i for i, k in enumerate(st.get("K", []))}
    rows = []
    for k, e in b1["K"].items():
        raw = []
        for m in ("rnn0", "lstm0"):
            i = k_index.get(int(k))
            c = st["clean"][m][i] if i is not None else {}
            raw.append(num(c.get("mean")) if c.get("n") else "--")
        rows.append(f"{num(int(k), 0)} & {numg(e['risk'])} $\\pm$ {numg(e['se'], 2)} & " + " & ".join(raw))
    write("bayes_k", tabular("rrrr", r"$K$ & Rủi ro Bayes (sàn thông tin) & \rnnz{} & \lstmz{}", rows))
    base = b1["K"]["1000"]["risk"]
    rows = [f"0\\% (lưới 1k đầy đủ) & {numg(base)} & --"]
    for r, e in b1["missing"].items():
        rows.append(f"{pct(float(r), 0)} & {numg(e['risk'])} $\\pm$ {numg(e['se'], 2)} & {numg(e['risk'] - base)}")
    write("bayes_missing", tabular("lrr", r"Khuyết MCAR (giữ điểm cuối) & Rủi ro Bayes & Tăng so với lưới đầy đủ", rows))
    rows = []
    for g, e in b1["end"].items():
        rows.append(f"{g} & {numg(e['risk'])} $\\pm$ {numg(e['se'], 2)} & {numg(e['risk'] - base)} & {numg(e['formula'])}")
    write("bayes_end", tabular("rrrr", r"Số bước cuối bị mất $g$ & Rủi ro Bayes & Tăng thêm & $\E[Y_T^2]\,g\,\delta$", rows))
    t10 = bayes.get("T10", {})
    rows = [f"$T={T}$, $K={k}$ & {numg(e['risk'])} $\\pm$ {numg(e['se'], 2)}" for T, d in (("1", b1), ("10", t10))
            for k, e in d.get("K", {}).items() if k in ("50", "1000")]
    write("bayes_t10", tabular("lr", r"Quan sát & Rủi ro Bayes ($\times10^{-6}$)", rows))

# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
LABEL = {"rnn0": "RNN0", "lstm0": "LSTM0", "sig_olr": "Sig-OLR", "sig_rnn": "Sig-RNN", "logsig_rnn": "Logsig-RNN"}
COLOR = {"rnn0": "tab:orange", "lstm0": "tab:red", "sig_olr": "k", "sig_rnn": "tab:green", "logsig_rnn": "tab:purple"}


def _xy(xs, cells, key="mean"):
    """Pairs (x, value) of the cells that hold a value."""
    out = [(x, c.get(key)) for x, c in zip(xs, cells) if c and c.get(key) is not None]
    return [p[0] for p in out], [p[1] for p in out]


def figures(main, grid, floor, trunc, interp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    vn = FuncFormatter(lambda v, _: num(v, 0) if v >= 1 else num(v, 2))
    os.makedirs(FIGURES, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES, name))
        plt.close(fig)

    # Sig-OLR over many data sets
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    vals = [np.array(floor["distribution"][k]["values"]) for k in ("strat|1k|2000/200", "ito|1k|2000/200")
            if k in floor["distribution"]]
    lo, hi = min(v.min() for v in vals), max(v.max() for v in vals)
    bins = np.logspace(np.log10(lo) - 0.02, np.log10(hi) + 0.02, 41)
    for v, label in zip(vals, ("nhãn (S)", "nhãn (I)")):
        ax.hist(v, bins=bins, alpha=0.55, label=label)
    ax.set_xscale("log")
    for x, l in ((3.69, "3,69"), (2.25, "2,25")):
        ax.axvline(x, color="k", ls="--", lw=0.8)
        ax.text(x, ax.get_ylim()[1] * 0.92, l + " ", ha="right", fontsize=8)
    ax.xaxis.set_major_formatter(vn)
    ax.set_xlabel("MSE kiểm tra (×1e-6) của một lần chạy, chia 2.000/200")
    ax.set_ylabel("số bộ dữ liệu")
    ax.legend()
    save(fig, "olr400.pdf")

    # truncation U curves
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for n in (100, 200, 400, 800, 1600, 8000):
        ms_, ys = _xy(range(1, 11), [trunc["cells"].get(f"m{m}|n{n}", {}) for m in range(1, 11)], "test_mse")
        ax.semilogy(ms_, ys, marker="o", ms=3, label=f"n = {num(n, 0)}")
    ax.set_xlabel("bậc cắt m")
    ax.set_ylabel("MSE kiểm tra (×1e-6)")
    ax.yaxis.set_major_formatter(vn)
    ax.legend(ncol=3, fontsize=7)
    save(fig, "truncation.pdf")

    # number of steps K
    st = main["steps"]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for m in ("rnn0", "lstm0"):
        ks, means = _xy(st["K"], st["clean"][m])
        _, stds = _xy(st["K"], st["clean"][m], "std")
        if len(stds) != len(means):
            stds = None
        ax.errorbar(ks, means, yerr=stds, marker="o", ms=3, capsize=2, color=COLOR[m], label=LABEL[m])
    for s in ("sig_olr", "sig_rnn", "logsig_rnn"):
        if main["clean"][s].get("mean") is not None:
            ax.axhline(main["clean"][s]["mean"], ls=":", lw=1.0, color=COLOR[s], label=LABEL[s])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(vn)
    ax.yaxis.set_major_formatter(vn)
    ax.set_xlabel("số bước đọc K")
    ax.set_ylabel("MSE kiểm tra (×1e-6)")
    ax.legend(ncol=3, fontsize=7)
    save(fig, "steps.pdf")

    # dose response
    dose = main["dose"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    for mode, ax, title in (("retrain", axes[0], "huấn luyện lại trên dữ liệu đã điền"),
                            ("frozen", axes[1], "mô hình sạch, đóng băng")):
        for m in MODELS:
            xs, ys = _xy([max(s, 0.01) for s in dose["levels"]], dose[mode][m])
            ax.loglog(xs, ys, marker="o", ms=3, color=COLOR[m], label=LABEL[m])
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("biên độ s (s = 0 vẽ tại 0,01)")
        ax.xaxis.set_major_formatter(vn)
        ax.yaxis.set_major_formatter(vn)
    axes[0].set_ylabel("MSE kiểm tra (×1e-6)")
    axes[1].legend(fontsize=6)
    save(fig, "dose.pdf")

    # missing rate (a) vs (b)
    rate = main["rate"]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for m in ("sig_olr", "sig_rnn", "logsig_rnn"):
        xs, a = _xy(rate["rates"], rate["a"][m])
        ax.semilogy(xs, a, color=COLOR[m], marker="o", ms=3, label=f"{LABEL[m]}, (a)")
        xs, b = _xy(rate["rates"], rate["b"][m])
        ax.semilogy(xs, b, color=COLOR[m], ls="--", marker="s", ms=3, label=f"{LABEL[m]}, (b)")
    ax.set_xlabel("tỷ lệ khuyết r")
    ax.set_ylabel("MSE kiểm tra (×1e-6)")
    ax.yaxis.set_major_formatter(vn)
    ax.legend(ncol=3, fontsize=6)
    save(fig, "rate.pdf")

    # grid N x m at T = 10 (Logsig-RNN)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    for ax, T in zip(axes, ("1", "10")):
        for mm in range(1, 6):
            ns, ys = _xy(grid["N"], [grid["cells"].get(f"T{T}|logsig_rnn|N{n}|m{mm}", {}) for n in grid["N"]])
            if ns:
                ax.loglog(ns, ys, marker="o", ms=3, label=f"m = {mm}")
        ax.set_title(f"Logsig-RNN, T = {T}", fontsize=8)
        ax.set_xlabel("số đoạn N")
        ax.xaxis.set_major_formatter(vn)
        ax.yaxis.set_major_formatter(vn)
    axes[0].set_ylabel("MSE kiểm tra (×1e-6)")
    axes[1].legend(fontsize=6, ncol=2)
    save(fig, "grid.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seminar", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--extra", default=None, help="folder with geometry.json / bayes.json if not under --seminar")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    sem = lambda *p: os.path.join(args.seminar, *p)
    main_s = load(sem("summary", "main.json"))
    grid = load(sem("summary", "grid.json"))
    an = {name: load(sem("analytic", f"{name}.json")) for name in
          ("baselines", "properties", "counterexample", "interpolation", "olr_floor", "truncation")}
    table2_t1 = load(os.path.join(args.base, "table2_T1", "table2.json"))
    optional = {}
    for name in ("geometry", "bayes"):
        candidates = [sem("analytic", f"{name}.json")] + ([os.path.join(args.extra, f"{name}.json")] if args.extra else [])
        optional[name] = next((load(c) for c in candidates if os.path.exists(c)), None)
    write("report_date", datetime.date.today().strftime("Ngày %d tháng %m năm %Y").replace("tháng 0", "tháng "))
    t_dims(an["properties"])
    t_params(an["baselines"])
    t_labels(an["baselines"], an["olr_floor"])
    t_baselines(an["baselines"], main_s, table2_t1)
    t_properties(an["properties"])
    t_imputation(main_s, "imputation6", ["zero_tw", "zero_w", "mean", "median", "locf", "linear"], (0.05, 0.20),
                 "imputation6", "imputation6_ratio")
    t_imputation(main_s, "imputation9", ["zero_w", "mean", "locf", "nearest", "linear", "poly2", "poly3", "pchip", "spline"],
                 (0.05, 0.20, 0.50), "imputation9", "imputation9_ratio")
    t_dose(main_s, an["properties"])
    t_rate(main_s, an["baselines"])
    t_mechanism(main_s, None)
    t_floor(an["olr_floor"])
    t_truncation(an["truncation"])
    t_grid(grid)
    t_counter(an["counterexample"])
    t_interp(an["interpolation"])
    t_steps(main_s)
    t_ratios(main_s)
    t_denoise(main_s)
    t_endpoint(main_s, an["baselines"])
    t_geometry(optional["geometry"])
    t_bayes(optional["bayes"], main_s)
    if not args.no_figures:
        figures(main_s, grid, an["olr_floor"], an["truncation"], an["interpolation"])
    # extension chapter: the same experiments on other equations
    ext_path = sem("summary", "ext.json")
    if os.path.exists(ext_path):
        import build_ext
        eb = next((c for c in [sem("analytic", "ext_bayes.json")] + ([os.path.join(args.extra, "ext_bayes.json")] if args.extra else [])
                   if os.path.exists(c)), None)
        eqs, order = build_ext.t_ext(load(ext_path), load(eb) if eb else None, main_s, grid, an["baselines"]["labels"]["strat"])
        if not args.no_figures:
            build_ext.ext_figures(eqs, order, load(eb) if eb else None)
    follow = sem("summary", "followup.json")
    tails = [c for c in [sem("analytic", "tail_floor.json")] + ([os.path.join(args.extra, "tail_floor.json")] if args.extra else [])
             if os.path.exists(c)]
    if os.path.exists(follow) or tails:
        import build_ext
        build_ext.t_followup(load(follow) if os.path.exists(follow) else None, load(tails[0]) if tails else None,
                             an["baselines"]["labels"]["theory"]["strat"]["variance"])
    # generality tests: commuting noises, path-dependent labels, fractional noise
    gen_path = sem("summary", "general.json")
    gen_floor = next((c for c in [sem("analytic", "gen_floor.json")] + ([os.path.join(args.extra, "gen_floor.json")] if args.extra else [])
                      if os.path.exists(c)), None)
    if os.path.exists(gen_path) or gen_floor:
        import build_ext
        import build_gen
        ref_eqs = {"paper_pi": build_ext.reference(main_s, grid, an["baselines"]["labels"]["strat"])}
        eb = next((c for c in [sem("analytic", "ext_bayes.json")] + ([os.path.join(args.extra, "ext_bayes.json")] if args.extra else [])
                   if os.path.exists(c)), None)
        gk = sem("analytic", "gen_kriging.json")
        floors = load(gen_floor) if gen_floor else None
        build_gen.t_gen(load(gen_path) if os.path.exists(gen_path) else None, floors, load(gk) if os.path.exists(gk) else None,
                        ref_eqs, load(eb) if eb else None, load(tails[0]) if tails else None)
        if not args.no_figures:
            build_gen.gen_figures(floors, load(eb) if eb else None)
    print(f"tables written to {TABLES}" + ("" if args.no_figures else f", figures to {FIGURES}"))


if __name__ == "__main__":
    main()
