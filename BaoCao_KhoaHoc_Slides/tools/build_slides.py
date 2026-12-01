"""Dựng bộ slide beamer từ nguồn LaTeX của báo cáo khoa học.

Chạy (từ thư mục slide):
    python tools/build_slides.py --report "<thư mục BaoCao_KhoaHoc_LaTeX>" --aux "<main.aux của báo cáo>" --out .
Lưu ý: lệnh này GHI ĐÈ parts/*.tex từ tools/parts_src/*.tex. Nếu chỉ muốn sửa nội dung slide, hãy sửa trực tiếp parts/*.tex
và không cần chạy lại script.

Việc làm: (1) chép figures/ và tables/ của báo cáo; (2) sinh report_refs.tex (số mục, mệnh đề, bảng của báo cáo);
(3) thay các chỗ %%...%% trong parts/*.tex bằng khối LaTeX nguyên văn của báo cáo; (4) sinh parts/99_phuluc.tex chứa mọi
bảng của báo cáo chưa có ở phần chính, với đúng chú thích của báo cáo (bảng dài được tách theo nhóm dòng).
Không có con số nào được gõ lại: mọi bảng đều \input từ tệp bảng sinh tự động của báo cáo.
"""
import argparse, os, re, shutil, glob

def balanced(s, i):
    """Trả về nội dung trong cặp ngoặc nhọn bắt đầu tại s[i]=='{'."""
    assert s[i] == "{"
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{": depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0: return s[i+1:j], j
    raise ValueError("unbalanced")

def env_after(s, label, env):
    """Khối \\begin{env}...\\end{env} đầu tiên sau \\label{label}."""
    k = s.index("\\label{%s}" % label)
    a = s.index("\\begin{%s}" % env, k)
    b = s.index("\\end{%s}" % env, a) + len("\\end{%s}" % env)
    return s[a:b]

def report_tables(sections_dir):
    """Danh sách (tệp mục, nhãn, chú thích, [tên bảng]) theo thứ tự trong báo cáo."""
    out = []
    for f in sorted(glob.glob(os.path.join(sections_dir, "*.tex"))):
        s = open(f, encoding="utf-8").read()
        for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", s, flags=re.S):
            t = m.group(0)
            ci = t.find("\\caption{")
            cap = balanced(t, ci + len("\\caption"))[0] if ci >= 0 else ""
            lab = re.search(r"\\label\{([^}]*)\}", t)
            ins = re.findall(r"\\input\{tables/([^}]*)\}", t)
            out.append((os.path.basename(f), lab.group(1) if lab else None, cap, ins))
    return out

def clean_caption(cap):
    cap = re.sub(r"\\label\{[^}]*\}", "", cap)
    cap = re.sub(r"~?\\cite\{liao2019\}", " của bài báo gốc", cap)
    cap = re.sub(r"~?\\cite\{[^}]*\}", "", cap)
    cap = re.sub(r"\\eqref\{([^}]*)\}", r"(\\rref{\1})", cap)
    cap = cap.replace("\\ref{", "\\rref{")
    return " ".join(cap.split())

def split_table(src, maxrows):
    """Tách một tabular theo các nhóm \\midrule thành nhiều phần, mỗi phần lặp lại tiêu đề."""
    a = src.index("\\midrule")
    head = src[:a + len("\\midrule")]
    b = src.rindex("\\bottomrule")
    body, tail = src[a + len("\\midrule"):b], src[b:]
    groups = [g for g in body.split("\\midrule")]
    rows = lambda g: g.count("\\\\")
    chunks, cur = [], []
    for g in groups:
        if cur and sum(rows(x) for x in cur) + rows(g) > maxrows:
            chunks.append(cur); cur = []
        cur.append(g)
    if cur: chunks.append(cur)
    return [head + "\\midrule".join(c) + tail for c in chunks]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True); ap.add_argument("--aux", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--maxrows", type=int, default=15)
    ap.add_argument("--src", default=None, help="thư mục mẫu parts_src (mặc định <out>/tools/parts_src)")
    a = ap.parse_args()
    R, O = a.report, a.out
    for d in ("figures", "tables"):
        dst = os.path.join(O, d); os.makedirs(dst, exist_ok=True)
        for f in glob.glob(os.path.join(R, d, "*")):
            shutil.copy2(f, dst)
    aux = open(a.aux, encoding="utf-8", errors="replace").read()
    labs = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux))
    with open(os.path.join(O, "report_refs.tex"), "w", encoding="utf-8") as fh:
        fh.write("% Số hiệu của báo cáo khoa học (lấy từ main.aux của báo cáo)\n")
        for k, v in sorted(labs.items()):
            fh.write("\\expandafter\\def\\csname rl@%s\\endcsname{%s}\n" % (k, v))
    rd = lambda n: open(os.path.join(R, "sections", n), encoding="utf-8").read()
    s07, s08 = rd("s07_methods.tex"), rd("s08_replication.tex")
    blocks = {
        "%%TIKZ%%": "\\begin{adjustbox}{max width=\\linewidth}\n" +
                    re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", s07, flags=re.S).group(0) + "\n\\end{adjustbox}",
        "%%PAPERTABLE2%%": env_after(s07, "tab:paper-table2", "tabular"),
        "%%FIVEMODELS%%": env_after(s07, "tab:five-models", "tabularx"),
        "%%PAPERVSCODE%%": env_after(s08, "tab:paper-vs-code", "tabularx"),
    }
    src_parts = a.src or os.path.join(O, "tools", "parts_src"); dst_parts = os.path.join(O, "parts")
    os.makedirs(dst_parts, exist_ok=True)
    used = set()
    for f in sorted(glob.glob(os.path.join(src_parts, "*.tex"))):
        s = open(f, encoding="utf-8").read()
        for k, v in blocks.items(): s = s.replace(k, v)
        used |= set(re.findall(r"\\fittable(?:\[[^\]]*\])?\{([^}]*)\}", s))
        used |= set(re.findall(r"\\input\{tables/([^}]*)\}", s))
        open(os.path.join(dst_parts, os.path.basename(f)), "w", encoding="utf-8").write(s)
    used |= {"numbers"}
    # Phụ lục: mọi bảng của báo cáo chưa xuất hiện ở phần chính
    frames = ["% Sinh tự động bởi tools/build_slides.py: bảng số liệu đầy đủ", "\\section{Phụ lục: bảng số liệu đầy đủ}"]
    listed = []
    for sec, lab, cap, ins in report_tables(os.path.join(R, "sections")):
        main_tabs = [t for t in ins if not t.startswith("param_")]
        if not main_tabs or all(t in used for t in main_tabs) or lab is None:
            continue
        cap = clean_caption(cap)
        pieces = []
        for t in main_tabs:
            src = open(os.path.join(O, "tables", t + ".tex"), encoding="utf-8").read()
            parts = split_table(src, a.maxrows) if src.count("\\\\") > a.maxrows + 2 else [src]
            for i, p in enumerate(parts):
                name = t if len(parts) == 1 else "bk_%s_%d" % (t, i + 1)
                if len(parts) > 1:
                    open(os.path.join(O, "tables", name + ".tex"), "w", encoding="utf-8").write(p)
                pieces.append((t, name, i + 1, len(parts)))
        # bảng ghép hai tabular cạnh nhau (grid_sig_rnn_T1/T10) đặt chung một khung
        if len(main_tabs) == 2 and all(n == t for t, n, _, _ in pieces):
            body = ("\\begin{columns}[T,onlytextwidth]\n" +
                    "".join("\\begin{column}{0.48\\textwidth}\n\\begin{adjustbox}{width=\\linewidth}\\input{tables/%s}\\end{adjustbox}\n\\end{column}\n" % n for _, n, _, _ in pieces) +
                    "\\end{columns}")
            frames.append("\\begin{frame}{Bảng \\rref{%s}}\n\\tabcap{%s}\\medskip\n%s\n\\end{frame}\n" % (lab, cap, body))
            listed.append(lab); continue
        for t, n, i, k in pieces:
            title = "Bảng \\rref{%s}%s" % (lab, "" if k == 1 else " (phần %d/%d)" % (i, k))
            frames.append("\\begin{frame}{%s}\n\\tabcap{%s}\\medskip\n\\fittable[0.74]{%s}\n\\end{frame}\n" % (title, cap, n))
        listed.append(lab)
    open(os.path.join(dst_parts, "99_phuluc.tex"), "w", encoding="utf-8").write("\n".join(frames) + "\n")
    print("bảng ở phần chính:", len(used) - 1, "| bảng ở phụ lục:", len(listed))

if __name__ == "__main__":
    main()
