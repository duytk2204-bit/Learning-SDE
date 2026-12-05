# Learning-SDE — Học phương trình vi phân ngẫu nhiên bằng Logsig-RNN

Repo gồm mã nguồn tái lập bài báo *Learning stochastic differential equations using RNN with log
signature features* (Liao, Lyons, Yang, Ni — [arXiv:1908.08286](https://arxiv.org/abs/1908.08286)),
các thí nghiệm mở rộng cho seminar, cùng báo cáo và slide viết bằng LaTeX.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| [`Logsiq-RNN/`](Logsiq-RNN/) | Code PyTorch (log-signature, các mô hình, thí nghiệm), config, test và kết quả nhẹ (`results/`). Chi tiết ở [`Logsiq-RNN/README.md`](Logsiq-RNN/README.md). |
| [`BaoCao_KhoaHoc_LaTeX/`](BaoCao_KhoaHoc_LaTeX/) | Báo cáo khoa học (bản chính, bố cục theo chủ đề, 109 trang, cập nhật 05/12/2026) — [`BaoCao_KhoaHoc.pdf`](BaoCao_KhoaHoc_LaTeX/BaoCao_KhoaHoc.pdf). Ghi chú kiểm chứng của lần cập nhật: [`kiem_tra_nguon_0512.md`](BaoCao_KhoaHoc_LaTeX/kiem_tra_nguon_0512.md). |
| [`BaoCao_KhoaHoc_Slides/`](BaoCao_KhoaHoc_Slides/) | Slide beamer dựng từ báo cáo khoa học (69 slide chính + phụ lục bảng số liệu, theo bản 05/12) — [`BaoCao_KhoaHoc_Slides.pdf`](BaoCao_KhoaHoc_Slides/BaoCao_KhoaHoc_Slides.pdf). |
| [`BaoCao_Lan7_LaTeX/`](BaoCao_Lan7_LaTeX/) | Báo cáo seminar lần 7 (bố cục theo yêu cầu; phần mở rộng sang 8 phương trình khác và 3 phép thử tính tổng quát) — [`main.pdf`](BaoCao_Lan7_LaTeX/main.pdf). |

Chỉ muốn đọc thì mở các file PDF ở trên, không cần cài gì.

## Cài đặt

Cần Python ≥ 3.9 cho code và thí nghiệm, **Python ≥ 3.12 để dựng lại bảng của báo cáo** (các script trong
`BaoCao_*/tools/` dùng cú pháp f-string của 3.12). Để biên dịch báo cáo cần thêm một bản TeX có XeLaTeX
(MiKTeX hoặc TeX Live).

```bash
git clone https://github.com/duytk2204-bit/Learning-SDE.git
cd Learning-SDE/Logsiq-RNN
pip install -r requirements.txt      # torch, numpy, scipy, pyyaml, matplotlib, tqdm
python -m unittest discover -s tests # kiểm tra cài đặt: 108 test, không cần dữ liệu hay mạng
```

Máy không có GPU vẫn chạy được test và các thí nghiệm nhỏ. Các thí nghiệm lớn đã chạy trên Google Colab
(xem mục *Chạy trên Google Colab* trong [`Logsiq-RNN/README.md`](Logsiq-RNN/README.md)).

## Những gì KHÔNG có trong repo

Để repo nhẹ, dữ liệu và kết quả thô không được đưa lên. Thiếu chúng vẫn chạy được mọi thứ dưới đây:

| Thiếu | Ảnh hưởng | Cách lấy lại |
|---|---|---|
| `Logsiq-RNN/data/seminar*`, dữ liệu SDE của Table 2 | Không | Code tự mô phỏng lại khi chạy thí nghiệm (seed cố định 2019 → đúng dữ liệu cũ). |
| `Logsiq-RNN/data/` — UCI Pen-Digit | Chỉ cần cho Table 6 | `python scripts/prepare_data.py pendigits` (tự tải ~3 MB). |
| `Logsiq-RNN/data/chalearn2013*` | Chỉ cần cho Table 4, 5 | **Tự tải** từ Kaggle (cần tài khoản và chấp nhận điều khoản cuộc thi), xem mục *Dữ liệu* trong [`Logsiq-RNN/README.md`](Logsiq-RNN/README.md). Không được phân phối lại trong repo. |
| NTU RGB+D 120 | Chỉ cần cho Table 3 | **Tự tải** theo điều khoản của bộ dữ liệu, như trên. |
| `Logsiq-RNN/outputs/` — bản ghi từng lượt train | Không cần để dựng lại báo cáo | Bản tóm tắt đã có trong `Logsiq-RNN/results/`. Bản ghi thô chỉ cần nếu muốn chạy lại `outputs/seminar_recovery/scripts/build_final*.py`; liên hệ tác giả repo. |

## Dựng lại bảng, hình và PDF của báo cáo

Mọi bảng và hình của báo cáo được sinh tự động từ `Logsiq-RNN/results/` (không gõ tay con số nào),
nên không cần train lại. Ví dụ với báo cáo khoa học (chạy từ thư mục gốc của repo):

```bash
cd BaoCao_KhoaHoc_LaTeX
python tools/build_assets.py        --seminar ../Logsiq-RNN/results/seminar --base ../Logsiq-RNN/results
python tools/build_figures_extra.py --seminar ../Logsiq-RNN/results/seminar --base ../Logsiq-RNN/results
latexmk -xelatex main.tex            # hoặc chạy: xelatex main.tex  (ba lần)
```

- `build_assets.py` tự gọi `build_ext.py` (tám phương trình khác) và `build_gen.py` (ba phép thử tính tổng quát)
  khi `results/seminar` có các file kết quả tương ứng.
- `BaoCao_Lan7_LaTeX`: giống hệt, chỉ cần `tools/build_assets.py`.
- `BaoCao_KhoaHoc_Slides`: chỉ cần `xelatex main.tex` hai lần. Bảng và hình đã chép sẵn từ báo cáo; chỉ chạy
  `tools/build_slides.py` khi báo cáo thay đổi; script cần `main.aux` của báo cáo, nên biên dịch báo cáo trước (xem [`BaoCao_KhoaHoc_Slides/README.md`](BaoCao_KhoaHoc_Slides/README.md)).

## Chạy lại thí nghiệm

Từ thư mục `Logsiq-RNN/`:

```bash
python scripts/reproduce.py table2               # Section 5.1 của bài báo — SDE tổng hợp
python scripts/seminar.py analytic baselines     # thí nghiệm giải tích của seminar (nhanh)
python scripts/seminar.py train clean --seeds 0  # một thí nghiệm train của seminar, một seed (lâu nếu chỉ có CPU)
python scripts/seminar.py summarize              # bảng tóm tắt các lượt train đã chạy
python scripts/seminar.py analytic gen_floor gen_kriging   # sàn thông tin của ba phép thử tính tổng quát
python scripts/seminar.py train ext_paper_mean ext_paper_max ext_fbm_03 ext_fbm_07   # huấn luyện của ba phép thử (908 lượt, rất lâu)
```

Danh sách đầy đủ các bảng, thí nghiệm và siêu tham số ở [`Logsiq-RNN/README.md`](Logsiq-RNN/README.md)
và trong docstring của `scripts/seminar.py`. Kết quả mới ghi vào `outputs/` (bị git bỏ qua).

> **Lưu ý:** `python scripts/seminar.py collect` chép kết quả từ `outputs/seminar` **đè lên**
> `results/seminar` — chính là số liệu của báo cáo. Đừng chạy lệnh này sau vài lượt train thử,
> nếu không báo cáo dựng lại sẽ mang số liệu khác.
