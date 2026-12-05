# Bộ slide beamer: Học phương trình vi phân ngẫu nhiên bằng mạng hồi quy với đặc trưng log-signature

Biên dịch: `xelatex main.tex` (chạy hai lượt để mục lục và tổng số trang được cập nhật). Font: Latin Modern (như báo cáo).

- `main.tex`: trang bìa, mục lục, thứ tự các phần.
- `preamble_slides.tex`: theme (màu, chân trang, khối), ký hiệu dùng chung với báo cáo.
- `parts/01_gioithieu.tex` ... `parts/08_thaoluan.tex`: 69 slide chính theo các mục của báo cáo (bản 05/12/2026); `parts/07b_tongquat.tex`
  là phần tổng quát hóa sang tám phương trình khác và ba phép thử (Mục 12 của báo cáo).
- `parts/99_phuluc.tex`: phụ lục gồm các bảng số liệu của báo cáo chưa xuất hiện ở phần chính (đánh số PL 1, PL 2, ...).
- `tables/`, `figures/`: chép nguyên từ báo cáo khoa học (bảng sinh tự động và 13 hình); `tables/bk_*.tex` là phần tách của các bảng dài.
- `report_refs.tex`: số mục, mệnh đề, bảng của báo cáo; slide dẫn số bằng lệnh `\rref{nhãn}` để khớp đánh số của báo cáo.
- `tools/build_slides.py` và `tools/parts_src/`: script và mẫu dùng để sinh lại `parts/` từ báo cáo (ghi đè `parts/`). Chỉ cần khi báo cáo thay đổi;
  để chỉnh slide, sửa trực tiếp `parts/*.tex`.

Mọi bảng trên slide được `\input` từ tệp bảng của báo cáo, không gõ lại số. Các con số viết trong lời slide đã được đối chiếu tự động
với nguồn LaTeX của báo cáo.
