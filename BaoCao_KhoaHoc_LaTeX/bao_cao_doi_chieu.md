# Báo cáo đối chiếu: bản cũ (BaoCao_Lan7_LaTeX) → bản mới (BaoCao_KhoaHoc_LaTeX)

Ngày 30/11/2026. Bản mới biên dịch bằng XeLaTeX (MiKTeX), 83 trang, không còn tham chiếu hay trích dẫn chưa xác định; còn một hộp tràn 2,6 pt (một tên tệp `\texttt` trong danh sách, không thấy được khi in).

## 1. Bố cục mới theo chủ đề và nguồn gốc nội dung

| Mục mới | Tệp | Lấy từ các phần của bản cũ |
|---|---|---|
| Tóm tắt + từ khóa | `00_abstract.tex` | Tóm tắt |
| 1 Giới thiệu | `s01_intro.tex` | Tổng quan; §1 Bối cảnh |
| 2 Công trình liên quan | `s02_related.tex` | §1 Bối cảnh |
| 3 Phát biểu bài toán | `s03_problem.tex` | §2 Phát biểu bài toán; §5 Cơ sở giải tích |
| 4 Đặc trưng signature | `s04_signature.tex` | §3 Signature |
| 5 Đặc trưng log-signature | `s05_logsignature.tex` | §4 Log-signature |
| 6 Tích phân lặp và nghiệm của phương trình vi phân | `s06_analysis.tex` | §5 Cơ sở giải tích |
| 7 Mô hình và thiết kế thực nghiệm | `s07_methods.tex` | §6 Năm mô hình; §8 Tái lập bước đầu; Tổng quan; §9 Ba hạn chế; §10 YC1; §15 Nhóm 1 (Câu 1–7); §16 Nhóm 2 (Câu 8–14) |
| 8 Tái lập và đánh giá bài báo gốc | `s08_replication.tex` | §8 Tái lập bước đầu; §7 Phản biện; §12 YC3; §9 Ba hạn chế |
| 9 Bậc cắt, số đoạn và số bước đọc | `s09_design.tex` | §13 YC4; §16 Nhóm 2 (Câu 8–14); §9 Ba hạn chế; §14 YC5 |
| 10.1–10.5 Dữ liệu khuyết và phép điền | `s10a_imputation.tex` | §10 YC1; §7 Phản biện; §15 Nhóm 1 (Câu 1–7); §9 Ba hạn chế; §16 Nhóm 2 (Câu 8–14); §17 Nhóm 3 (Câu 15–19) |
| 10.6–10.8 Tỷ lệ khuyết, điểm cuối, cơ chế khuyết | `s10b_missingness.tex` | §11 YC2; §17 Nhóm 3 (Câu 15–19) |
| 11 Nhiễu đo | `s11_noise.tex` | §17 Nhóm 3 (Câu 15–19) |
| 12 Thảo luận | `s12_discussion.tex` | §18 Tổng kết |
| 13 Kết luận và hướng phát triển | `s13_conclusion.tex` | §18 Tổng kết |
| Phụ lục A–C | `appendix.tex` | Phụ lục; Tổng quan |

Bố cục cũ theo buổi seminar (Phần I–IV, YC1–YC5, Nhóm 1–3, Câu 1–19) được thay bằng 13 mục theo chủ đề. Các câu hỏi có nội dung trùng nhau được gộp về một chỗ, ví dụ ba phần cũ về số bước đọc (`sec:lim-steps`, Câu 8, 12, 13) gộp thành Mục 9.3, và hai phần cũ về điểm cuối (YC2, Câu 18) gộp thành Mục 10.7. Bảng đối chiếu câu hỏi seminar với mục mới được giữ ở Phụ lục C. Đây là chỗ duy nhất trong thân báo cáo còn nhắc tới seminar (ngoài dòng phụ đề trên trang bìa).

## 2. Kiểm chứng tự động bản cũ ↔ bản mới (`verify_all.py`)

- Nhãn cũ: 177; có đúng một lần trong bản mới: 177; sai/thiếu: []
- Nhãn mới thêm: 35; nhãn trùng: []
- Tham chiếu tới nhãn không tồn tại: []
- Bảng sinh tự động (\input tables/): cũ 63; thiếu trong bản mới: []; dùng nhiều lần: []; mới: []
- Hình: cũ 6 tệp, mới 13 tệp; hình cũ bị thiếu: []; tệp hình không tồn tại: []
- Khối phải giữ nguyên (định lý/chứng minh/công thức/tikz/tabular): {'env:theorem': 9, 'env:proposition': 25, 'env:definition': 2, 'env:example': 2, 'env:proof': 32, 'math': 41, 'tikz': 2, 'tabular': 8}; không còn nguyên văn: 3
- Con số trong lời văn cũ: 516 giá trị khác nhau; không còn xuất hiện ở bản mới: 2 -> 10,20,25,30,40,50,75,100,200,500,1.000 100,200,400,800,1.600,8.000
- Con số trong lời văn mới không có ở bản cũ: 5 -> 10,20,25,30,40 100,200,400 200,500,1.000 50,75,100 800,1.600,8.000
- Tài liệu: 52 mục; được trích: 52; trích khoá không có: []; không được trích: []
- Kích thước: cũ 211780 ký tự, mới 244532 ký tự

Ghi chú:
- Ba khối bảng “không còn nguyên văn” đều nằm ở phụ lục và chỉ khác ở thuật ngữ đã thống nhất: “repo” → “kho mã nguồn”, “cách điền” → “phép điền”, viết thường “signature”, “YC” → “Yêu cầu”, “Phản biện” → “Đánh giá phương pháp luận”. Bảng đối chiếu ở Phụ lục C có cột đầu được nới rộng.
- Hai “con số không còn xuất hiện” và năm “con số mới” là cùng hai tập giá trị `{10,20,…,1.000}` và `{100,…,8.000}`. Bản mới chỉ chèn thêm `\allowbreak` để tránh tràn lề, nên bộ tách token đọc chúng thành các đoạn khác nhau; giá trị không đổi.
- Mọi khối định lý, mệnh đề, chứng minh, công thức trưng bày và TikZ còn nguyên văn (riêng chữ “Signature” được viết thường theo quy ước thuật ngữ).

## 3. Thay đổi về hình thức và văn phong
- Khung kẻ ô Bài toán/Thiết lập/Kết quả/Phân tích (17 khung) được chuyển thành văn xuôi có tiêu đề đoạn **Mục tiêu / Thiết lập / Kết quả / Phân tích**. Nội dung của cả bốn ô được giữ đủ.
- Hộp “Tóm tắt câu trả lời” (11 hộp) được chuyển thành đoạn mở đầu của mục con, viết dưới dạng khẳng định.
- Mỗi mục có đoạn dẫn nêu nội dung và thứ tự trình bày. Tiêu đề là cụm danh từ, không còn “Câu n”, “(câu hỏi x.y)”, “YC”, “Nhóm”.
- Thuật ngữ được thống nhất: signature/log-signature viết thường; bài báo gốc; phép điền; mô hình chuỗi thô; kho mã nguồn; đánh giá phương pháp luận. Các từ khẩu ngữ (“hỏng”, “tệ”, “thổi phồng”, “bịa”, “chúng ta”) và dấu gạch dài làm ngoặc được thay.
- Phần mới viết: Tóm tắt (ngắn hơn, có từ khóa), Giới thiệu (câu hỏi nghiên cứu, đóng góp, bố cục), Công trình liên quan, Thảo luận (gộp kết luận theo bốn chủ đề, khuyến nghị, **hạn chế của nghiên cứu**) và Kết luận.
- Preamble: bỏ `tcolorbox` và khung kẻ ô, thêm `\exphead`, `\keywords`, `\emergencystretch`; trang bìa có tiêu đề mới; tiêu đề danh mục là “Tài liệu tham khảo”.

## 4. Hình mới (7 hình, `tools/build_figures_extra.py`)
`sample_paths` (minh họa bài toán, dữ liệu mô phỏng), `table2_t1` (tái lập Bảng 2 theo từng seed so với số công bố), `imputation_demo` (minh họa bốn phép điền và xung nhọn, dữ liệu mô phỏng), `imputation_ratio` (tỷ số MSE dưới chín phép điền), `endpoint` (mất điểm cuối: đo được so với công thức), `mechanism` (cơ chế khuyết), `denoise` (khử nhiễu Kalman–RTS). Năm hình dữ liệu vẽ từ đúng các tệp JSON kết quả mà `build_assets.py` dùng để sinh bảng; script tự đối chiếu và cả 354/354 giá trị được vẽ đều khớp ô bảng tương ứng. Toàn bộ 6 hình cũ được giữ nguyên.

## 5. Tài liệu tham khảo: 22 → 52 mục
- 30 mục mới, mỗi mục được xác minh trên bản ghi thật: Crossref theo DOI, API arXiv, trang kỷ yếu NeurIPS/PMLR/JMLR/MLSys. Không bản ghi Crossref nào có thông báo rút bài. Chi tiết từng mục ở `kiem_chung_tai_lieu.csv`.
- 22 mục cũ được kiểm tra lại; 8 mục được bổ sung DOI, trang, mã arXiv hoặc phụ đề (cột `trang_thai = corrected`). Không mục cũ nào sai về tác giả, năm hay nơi đăng.
- Cần lưu ý:
  - Chevyrev–Kormilitzin (2016) và Moor và cộng sự (2020) là bản tiền ấn phẩm trên arXiv.
  - Hai bài ICLR (Signatory; mô hình sinh dựa trên điểm số) được xác minh nơi công bố qua ghi chú của chính tác giả trên arXiv, vì OpenReview không truy vấn tự động được.
  - Thứ tự hoặc danh sách tác giả được lấy theo bản đã công bố. Deep Signature Transforms theo kỷ yếu NeurIPS có Kidger đứng đầu; Neural SDEs as GANs và Neural RDE theo PMLR có 4 tác giả, ít hơn bản arXiv một người.
  - Kỷ yếu ICM 2014 của Lyons chưa đối chiếu được số tập và trang.
- Nhận định ở đoạn “Vị trí của báo cáo” (Mục 2): chưa thấy công trình kế thừa nào lặp lại thí nghiệm SDE của Logsig-RNN. Nhận định này dựa trên đợt đọc toàn văn các bài trích dẫn Logsig-RNN ở phiên làm việc ngày 28/11/2026 và được diễn đạt ở mức “chúng tôi không tìm thấy”.

## 6. Những điểm tác giả nên xem lại
1. Các đoạn văn mới viết (Giới thiệu, Công trình liên quan, Thảo luận, Hạn chế, Kết luận). Mọi con số trong đó đều lấy từ bản cũ, nhưng cách diễn đạt và nhận định cần tác giả duyệt.
2. Câu hỏi nghiên cứu ở Mục 1.2 được rút ra từ hai mục tiêu nêu trong phần “Đặt vấn đề” cũ.
3. Đoạn cũ về hai bảng dùng chung lần chạy (Câu 11, ký hiệu BS3) được chuyển vào Mục 7.5 (giao thức thực nghiệm); câu giải thích mã “BS3” bị bỏ vì chỉ có nghĩa trong chuỗi seminar.
4. Dòng phụ đề “Báo cáo Seminar Chuyên ngành” trên trang bìa được giữ; nếu nộp dưới dạng báo cáo khoa học độc lập có thể bỏ dòng này.
5. Bản mới dài hơn bản cũ khoảng 15% (244 532 so với 211 780 ký tự), chủ yếu do phần Công trình liên quan, Thảo luận và đoạn dẫn của các mục.
