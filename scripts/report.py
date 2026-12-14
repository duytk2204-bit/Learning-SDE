"""Assemble the final numbering, one table per file, with an offline HTML index."""
import csv
import html
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from charts import render
from metrics import aggregate

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
TABLE = OUT / "tables"
FIG = OUT / "figures"
for folder in TABLE, FIG:
    folder.mkdir(exist_ok=True, parents=True)


def read(p):
    return p.read_text(encoding="utf8")


def load(name):
    return json.loads(read(DATA / (name + ".json")), object_hook=aggregate)


def save(path, body):
    path.write_text(body.strip() + "\n", encoding="utf8", newline="\n")


# Multiple parts retain separate headers and units in a single numbered file.
mapping = """inputs_check labels baselines ref table1_checks universality ref ref table2_t1 ref
five_clean floor_conv+floor olr400 bayes_k+steps_clean ratios ablation ramp_regression boundary truncation ridge
grid_logsig_rnn_T1+grid_logsig_rnn_T10 grid_sig_rnn_T1+grid_sig_rnn_T10 ext_horizon distortion interp_weights interp_theory interp_selfval interp_rms imputation imputation_ratio
steps_missing rate_ab+rate_frozen bayes_missing rate_delta+endpoint ext_tail mechanism mechanism_geometry dose_retrain dose_frozen dose_geometry
dose_cf+dose_threshold denoise_a denoise_b polynomial ext_equations ext_clean ext_fills ext_mechanism ext_rate ext_steps
ext_grid ext_bayes gen_equations gen_bayes gen_tail gen_kappa gen_clean gen_rate gen_mechanism gen_fills
gen_kriging gen_steps gen_grid""".split()
sources = {f"3.{i}": item for i, item in enumerate(mapping, 1)}
sources.update({"2.1":"ref","2.2":"dims","2.3":"ref","4.1":"ref","4.2":"pen","4.3":"paired","4.4":"ref"})
captions = json.loads(read(ROOT / "configs/captions.json"))
models = {"rnnz":"RNN0","lstmz":"LSTM0","sigolr":"Sig-OLR","sigrnn":"Sig-RNN","logsigrnn":"Logsig-RNN"}


def plain(s):
    s = re.sub(r"\\cite\[([^\]]+)\]\{liao2019\}", r"Liao và cộng sự, \1",s)
    s = s.replace(r"\tfrac{1}{2}","½").replace(r"\textsubscript","").replace(r"\mathtt","")
    s = s.replace(r"$\times$$^{**}$","**").replace(r"$\times$$^{*}$","*")
    for key, value in models.items():
        s = s.replace("\\" + key + "{}", value)
    s = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", "", s)
    s = re.sub(r"\\(?:begin|end)\{tabular\}(?:\[b\]\{@\{\}c@\{\}\})?", "", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\(?:textsubscript|mathcal|bar|operatorname|left|right|big|rm)\b", "", s)
    for cmd, val in {"leq":"≤","le":"≤","ge":"≥","ne":"≠","to":"→","kappa":"κ","tau":"τ","alpha":"α","beta":"β","pm":"±","times":"×","pi":"π","rho":"ρ","lambda":"λ","delta":"δ","Delta":"Δ","sigma":"σ","%":"%","approx":"≈","leq":"≤","cdot":"·","circ":"∘","infty":"∞","hat":"","widehat":"","overline":"","textbf":"","texttt":"","mathrm":"","mathbf":"","mathbb":"","text":"","shortstack":"","scriptsize":"","small":"","!":"",",":" "}.items():
        s = s.replace("\\"+cmd,val)
    s = s.replace(r"\frac12","½").replace(r"\tfrac","").replace("×^","×").replace("×*","*")
    return " ".join(s.translate(str.maketrans("", "", "$\\{}")).split())


def rows(tex):
    numbered = iter([1,10]) if "T = 10\\par" in tex else None
    for block in re.findall(r"\\toprule(.*?)\\bottomrule",tex,re.S):
        if numbered:
            yield [f"T = {next(numbered)}"]
        block = re.sub(r"\\(?:midrule|cmidrule(?:\(lr\))?\{[^}]+\})", "\n", block)
        block = re.sub(r"\\begin\{tabular\}\[b\]\{@\{\}c@\{\}\}(.*?)\\end\{tabular\}",lambda m:m[1].replace("\\\\"," "),block,flags=re.S)
        block = re.sub(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{([^{}]+)\}", lambda m:m[2]+" & "*(int(m[1])-1),block)
        for line in block.split("\\\\"):
            if "&" in line:
                yield [plain(v) for v in line.split("&")]
        yield []


def pen_tables():
    from build_assets import tabular, num
    original = load("pen/bang6_N4")["bac"]
    rates = (0,10,20,30)
    header = " & ".join(str(r)+r"\%" for r in rates)
    a = []
    for key, cell in original.items():
        vals = [cell["acc_0"]] + [statistics.mean(cell[f"acc_{r}"]) for r in rates[1:]]
        a.append(key+" & "+" & ".join(num(v*100) for v in vals))
    raw = []
    for name in ("tho_seed1","tho_seed0_40epoch","tho"):
        cell = load("pen/"+name)
        raw.append(f"{cell['seed']} & {cell.get('epoch',60)} & {num(100*cell['acc_0'])} & {num(100*statistics.mean(cell['acc_GetSeqPenRawDel']))}")
    paired = load("pen/paired")
    b = []
    for key, label in zip(["2","3","4","5","6","M4_chi_so","RNN0","RNN0_xy","zero"],
                          [f"Thời gian, m={m}" for m in range(2,7)]+["Chỉ số, m=4","(t,x,y), xóa","(x,y), xóa","(x,y), gán 0"]):
        parts = []
        for r in rates:
            v = paired["c_zero"][f"bỏ {r}%"] if key=="zero" else paired["c"][f"{key}, bỏ {r}%"]
            parts.append(num(v["nhom"])+r" $\pm$ "+num(v["nhom_sd"]))
        b.append(label+" & "+" & ".join(parts))
    return {"pen":tabular("rrrrr","Bậc & "+header,a)+"\n\\par LSTM thô (đối chứng trong phần văn bản)\\par\n"+tabular("rrrr","Seed & Epoch & Đầy đủ & Xóa điểm",raw),
            "paired":tabular("lrrrr","Đầu vào & "+header,b)}


with tempfile.TemporaryDirectory() as scratch:
    os.environ["TABLE_DIR"] = scratch
    subprocess.run([sys.executable,str(ROOT/"scripts/build_assets.py"),"--base",str(DATA),
                    "--seminar",str(DATA/"seminar")],check=True)
    pen = pen_tables()
    for key, spec in sources.items():
        if spec == "ref":
            body = read(ROOT/"references"/(key+".tex"))
        elif spec in pen:
            body = pen[spec]
        else:
            parts = []
            for part in spec.split("+"):
                if part.startswith("grid_"):
                    parts.append("T = "+part.split("_T")[1]+r"\par")
                parts.append(read(Path(scratch)/(part+".tex")))
            body = "\n\\par\\medskip\n".join(parts)
        for cmd, label in models.items():
            body = body.replace("\\"+cmd+"{}",label)
        body = body.replace(r"~\eqref{eq:sde}", "").replace(r"\E",r"\mathbb{E}").replace(r"\Var",r"\mathrm{Var}")
        save(TABLE/(key+".tex"),body)
        records = list(rows(body))
        if len(records)<3:
            raise ValueError(key)
        with (TABLE/(key+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            csv.writer(f,delimiter=";").writerows(records)

render(load,FIG)
index = ['''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Learning SDE</title>
<style>body{font:16px/1.5 system-ui;color:#173753;margin:3% auto;width:94%;max-width:1200px}
details{margin:8px 0;border-bottom:1px solid #cedee4;overflow:auto}summary{padding:10px;cursor:pointer}
tr:nth-child(odd){background:#edf5f8}td{padding:5px 10px;white-space:nowrap}img{width:100%}a{color:#006969}</style>
<h1>Learning SDE · 70 bảng và 17 hình</h1>''']
index.append("<p>"+("Tính từ các lần chạy lưu trữ." if DATA == ROOT/"data" else "Huấn luyện lại trên Colab.")+" Bảng 3.8, 4.1, 4.4 là số liệu công bố. Xem README về nguồn và đơn vị.</p>")
for name, cap in captions.items():
    kind,key = name.split("_")
    label = "Bảng" if kind=="table" else "Hình"
    index.append(f'<details id="{name}"><summary><b>{label} {key}</b> · {html.escape(plain(cap))}</summary>')
    if key=="3.50" and kind=="table" and DATA == ROOT/"data":
        index.append("<p>20 ô K = 200, 500 dùng trung bình trong PDF. Xem danh sách ở README.</p>")
    if kind=="figure":
        index.append(f'<a href="figures/{key}.svg"><img loading="lazy" src="figures/{key}.svg"></a>')
    else:
        index.append(f'<a href="tables/{key}.csv">CSV</a> · <a href="tables/{key}.tex">LaTeX</a><table>')
        for row in rows(read(TABLE/(key+".tex"))):
            index.append("<tr>"+"".join("<td>"+html.escape(c)+"</td>" for c in row)+"</tr>")
        index.append("</table>")
    index.append("</details>")
save(OUT/"index.html","\n".join(index)+"</html>")
print(OUT/"index.html")
