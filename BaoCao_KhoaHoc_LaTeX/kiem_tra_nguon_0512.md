# Kiểm tra nguồn và cập nhật báo cáo (05/12/2026)

Bản cập nhật của `BaoCao_KhoaHoc_LaTeX` bổ sung các kết quả mới của báo cáo cũ (`BaoCao_Lan7_LaTeX`, Phần IV: `p5_19_extension.tex`, `p5_20_general.tex`) và của kho mã `Logsiq-RNN` sau ngày 30/11/2026. Biên dịch XeLaTeX: 109 trang (bản trước 83 trang), 0 lỗi, 0 tham chiếu hay trích dẫn chưa xác định, 0 nhãn trùng; còn một hộp tràn 2,6 pt có từ trước.

## 1. Những gì thay đổi trong nguồn

| Nguồn | Thay đổi |
|---|---|
| `BaoCao_Lan7_LaTeX/sections` | thêm `p5_19_extension.tex` (gọi `p5_20_general.tex`); sửa `00_abstract`, `00_overview`, `p4_18_conclusion`, `appendix`, `references` (+ mandelbrot1968, davies1987) |
| `BaoCao_Lan7_LaTeX/tables` | 21 bảng mới (`ext_*`, `gen_*`); `ablation.tex`, `interp_weights.tex` chỉ đổi `-0,00000` → `0,00000`; `report_date.tex` → 05/12/2026 |
| `BaoCao_Lan7_LaTeX/figures` | 3 hình mới (`ext_bayes.pdf`, `ext_steps.pdf`, `gen_bayes.pdf`); 6 hình cũ chỉ khác siêu dữ liệu |
| `BaoCao_Lan7_LaTeX/tools` | `build_assets.py` sửa; thêm `build_ext.py`, `build_gen.py` |
| `Logsiq-RNN/src/logsig_rnn/seminar` | thêm `equations.py`, `experiments_ext.py`, `experiments_horizon.py`, `fbm.py`, `experiments_general.py`; dữ liệu mới trong `data/seminar_ext` (12 bộ) |

## 2. Kiểm chứng

1. Tái tạo bảng: chạy `tools/build_assets.py` (Python 3.13) trên `Logsiq-RNN/results` cho ra 88/88 bảng trùng từng byte với `BaoCao_Lan7_LaTeX/tables`.
2. Số lần huấn luyện khớp tệp chạy trong `outputs/seminar_final/runs`: tám phương trình 261×3 + 125×2 + 137×3 = 1.444; chân trời và mất đoạn cuối 36 + 37 = 73; ba phép thử 278×2 + 176×2 = 908.
3. Nhãn của 12 bộ dữ liệu mới được tính lại độc lập từ quỹ đạo lưới 1k (nghiệm đóng cho họ phương trình gốc, OU, nhãn trung bình, nhãn cực đại, nhiễu phân thứ; bộ giải riêng cho giếng đôi và hệ hai nhiễu). Tương quan với nhãn đã lưu ≥ 0,9996; sai số bình phương trung bình (×10⁻⁶) xấp xỉ sàn R(1000) đã báo cáo: OU 0,00109 / 0,0103 / 0,101 (báo cáo 0,00106 / 0,0104 / 0,104); họ gốc λ = 1, 10, 30: 0,0049 / 0,024 / 0,18 (0,00570 / 0,0244 / 0,192); giếng đôi 0,0009 (0,000939); hai nhiễu 0,255 (0,264); phân thứ H = 0,3: 0,197 (0,193 ở Bảng 12.10; văn bản làm tròn 0,19). Giá trị trong ngoặc lấy từ Bảng 12.8 và 12.10.
4. Hằng số κ_H = Γ(3/2−H)/(Γ(H+1/2)Γ(2−2H)): 0,8889 (H = 0,3), 0,8515 (H = 0,7); tỷ lệ chi phí 14,1× và 1/18,6 đúng như văn bản.
5. Phương sai nhãn kiểm tra theo chân trời T (từ `data/seminar/main_T*.npz`): 3.948 (T = 1,5), 3.696 (T = 2,5), các T khác 10.700–13.531; tỷ lệ sai số của cấu hình (4,4) trên phương sai 0,07–0,38% (T ≤ 4), 0,68%, 1,98%, 7,32% (T = 5, 7, 10).
6. Đối chiếu con số: 1.384 số trong văn bản của các chương mới (744 + 514 + 126 dòng thêm) đều khớp bảng (sau làm tròn) hoặc tệp JSON kết quả, trừ các chỗ sửa ở Mục 3.
7. Bộ kiểm thử `Logsiq-RNN/tests` (bản sao trong môi trường thử, Python 3.13, torch CPU): 108 test, OK, bỏ qua 2 (thiếu tệp `.Z` đã tải và gói `iisignature`). Lần chạy đầu dừng vì xung đột OpenMP giữa numpy (conda) và torch (pip) của môi trường thử; chạy lại với `KMP_DUPLICATE_LIB_OK=TRUE`. Năm mô-đun mới chưa có test riêng; đầu ra của chúng được kiểm tra gián tiếp qua mục 3.
8. Hai tài liệu mới (davies1987, mandelbrot1968) xác minh trên Crossref, không có thông báo rút bài; đã thêm vào `kiem_chung_tai_lieu.csv` (54 mục).

## 3. Sai lệch phát hiện và đã sửa trong bản cập nhật

| Chỗ | Bản cũ | Bản cập nhật | Căn cứ |
|---|---|---|---|
| Độ dốc log–log, một nhiễu (Mục 12.3) | “−1,97 tới −2,10 ở mọi đoạn K” | −1,98…−2,03 trên các đoạn 25→100 và 100→1.000 (như Bảng 12.8); −1,91…−2,10 trên đoạn 10→25 | `analytic/ext_bayes.json` (OU λ=10: −1,905; gốc λ=30: −2,095 trên 10→25) |
| Hệ quả OU, λ = π | 171,1 | 171,2 | công thức với Var Y = c²(1−e^{−2λ})/(2λ) cho 171,16; hai giá trị 10,7 và 1.070 đã khớp |
| Tỷ lệ bộ dữ liệu có MSE của Sig-OLR ≤ 3,69, nhãn (I) (Mục 8) | 11,7% và 11,8% ở hai chỗ | 11,75%; Pr(≤3,75) = 14,25% | `olr_floor.json`, `ito\|1k\|2000/200`: 47/400 và 57/400 |
| Tham chiếu trong phần ba phép thử | “Mục \ref{sec:yc3}” trỏ tới mục so sánh bài báo – mã | Mục 8.5 (sàn của Sig-OLR) và 9.1 (`sec:yc3-floor`, `sec:yc4-u`) | nội dung câu nói về sàn thông tin |
| Yêu cầu Python | README kho mã ghi ≥ 3.9 | Phụ lục ghi rõ công cụ dựng bảng cần Python 3.12 | `build_ext.py`/`build_gen.py` dùng dấu `\` trong f-string |

## 4. Vị trí nội dung mới trong báo cáo

| Nội dung | Vị trí | Tệp |
|---|---|---|
| Chân trời T với cấu hình (N, m) = (4, 4) | Mục 9.3, Bảng 9.6 | `s09_design.tex` |
| Mất trọn một đoạn cuối | Mục 10.7.1, Bảng 10.24 | `s10b_missingness.tex` |
| Tám phương trình khác, ba mệnh đề mở rộng, năm phép thử ngoài giả thiết chung | Mục 12 (12.1–12.5), Bảng 12.1–12.19, Hình 12.1–12.3 | `s11b_generalization.tex` (mới) |
| Thảo luận, Kết luận | thành Mục 13, 14 (nội dung cập nhật) | `s12_discussion.tex`, `s13_conclusion.tex` |
| Tóm tắt, Giới thiệu (7 câu hỏi nghiên cứu), Phương pháp, Phụ lục (mã nguồn, lệnh, tính toán 18,7 CU) | cập nhật | `00_abstract`, `s01_intro`, `s07_methods`, `appendix` |

Nhãn: 212 → 251 (không mất nhãn nào); 85/88 bảng được dùng (`grid_seeds`, `numbers`, `olr400_n` là bảng phụ trợ, như bản trước).

## 5. Lưu ý

- Bộ slide `BaoCao_KhoaHoc_Slides` chưa được cập nhật: số mục và số bảng mà slide dẫn tới (qua `report_refs.tex`) đã lệch sau khi đánh số lại (Thảo luận 12 → 13, Kết luận 13 → 14, Mục 9.3 mới đẩy 9.3–9.5 thành 9.4–9.6).
- Các thay đổi ngày 05/12 trong kho git `D:\Study material\SDEs` chưa được commit.
