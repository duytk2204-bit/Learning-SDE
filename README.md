# Learning SDE · Replication trên Colab T4

Báo cáo 23110078_23110112_BaoCaoSeminar.pdf. Toàn bộ mô phỏng, huấn luyện và dựng báo cáo chạy trên Colab. Máy gọi lệnh chỉ điều phối CLI, gửi mã và tải kết quả. Cần Bash, Python 3.12+, google-colab-cli đã đăng nhập và quyền cấp GPU T4. Nếu CLI chưa có, cài bằng `python -m pip install google-colab-cli` rồi xác thực bằng `colab sessions`. Có thể đặt `COLAB_AUTH=adc` khi dùng Application Default Credentials có quyền Colab.

```bash
bash run_all.sh
```

Lệnh cấp phiên T4, tải project, kiểm tra GPU và chạy toàn bộ pipeline. Dùng PyTorch, NumPy và SciPy có sẵn trong runtime Colab. Các phiên bản trong requirements.txt là cấu hình tham khảo cho Python 3.12–3.13. Nhánh Keras cài riêng bằng legacy/setup.sh. Tất cả mã thực nghiệm là Python, không cần Jupyter.

- `bash run_all.sh --quick` kiểm tra GPU, tạo danh sách cấu hình và chạy 83 phép thử rút gọn qua năm mô hình, các biến thể dữ liệu, phương trình và Pen-Digit. Kiểm tra giá trị hữu hạn và kích thước dự báo. Không dùng MSE của bài thử để kết luận khoa học.
- **`bash run_all.sh --validate`** chạy bộ thử nhanh, 5 mô hình trên dữ liệu đầy đủ với seed 0, các phép phân tích đại diện và kiểm tra bản dựng 70 bảng, 17 hình. Không cần huấn luyện toàn bộ. Xem `validation/comparison.csv`, `validation/analytic.csv`, `validation/summary.json` và `results-quick/`. Chỉ đọc thêm các lượt chạy sẵn có của Bảng 3.9, 3.50 và 4.2 nếu có checkpoint thật trong outputs/. Một lần chạy sạch luôn so sánh 5 mô hình của Bảng 3.11. Kết quả kiểm tra không thay thế số liệu báo cáo. Biến đổi thời gian, phiên bản và tính ngẫu nhiên có thể gây chênh lệch.
  
  Trong comparison.csv, MSE được nhân 10⁶ và độ chính xác Pen-Digit tính theo %. Cột same_rounded kiểm tra cùng giá trị hiển thị (1 chữ số cho 3.50, 2 cho các bảng khác). Cột close_1e-7 trong analytic.csv dùng sai số tương đối 10⁻⁷ và tuyệt đối 10⁻¹⁰ để phát hiện chênh lệch số học. Đây chỉ là chỉ báo kỹ thuật, không phải kiểm định thống kê. Bản dựng từ JSON lưu trữ luôn nằm riêng trong results-paper/.
- `bash run_all.sh --paper` dựng bản lưu trữ ở results-paper/ từ JSON cũ. Chế độ này cũng chạy trên Colab.
- `bash run_all.sh --render` dựng lại báo cáo khi đã có đủ outputs/.
- `bash run_all.sh --train` tương đương lệnh mặc định.

## Tiến độ và tài nguyên

Có 1.349 cấu hình SDE trước khi tách các seed, chưa kể các phép phân tích và Pen-Digit. Có thể cần nhiều phiên và tiêu tốn hạn mức Colab. CLI tải tiến độ mỗi 5 phút khi huấn luyện. Khi có sẵn checkpoint-t4.zip, giải nén vào gốc project sao cho outputs/ nằm cạnh run_all.sh. Chỉ outputs/ được dùng để tiếp tục. Các tệp partial là kết quả kiểm tra tạm thời. Kết quả thô và checkpoint theo lượt hoàn thành lưu tại outputs/. Khi phiên kết thúc trước hạn, giữ nguyên outputs/ và chạy lại cùng lệnh. Một lượt đang dở có thể phải chạy lại. Giữ cửa sổ CLI hoạt động để đồng bộ. Phiên do launcher tạo sẽ được yêu cầu dừng khi launcher thoát. Nếu dùng SDE_SESSION để chỉ định một phiên riêng đã có, người dùng tự quản lý phiên đó. Không chạy hai launcher cùng phiên.

## Đọc kết quả

Mở results/index.html sau khi hoàn tất. results/tables/ chứa 70 bảng CSV và LaTeX, results/figures/ chứa 17 SVG. results/verification.csv so từng ô hiển thị với bản dựng từ dữ liệu lưu trữ, gồm cả tiêu đề, số đo và chuỗi ghép trung bình ± độ lệch chuẩn. Chênh lệch chỉ tính cho ô đơn số. Đây là so sánh với bản lưu, không phải trích xuất tự động từng ô PDF. Khác thời gian, phần cứng, phiên bản và tính ngẫu nhiên có thể làm số đo khác. Xem [EXPERIMENTS.md](EXPERIMENTS.md) để tra từng bảng và hình.

## Phạm vi và nguồn

Mã SDE cùng JSON lấy từ [Learning-SDE](https://github.com/duytk2204-bit/Learning-SDE/tree/5a97cf0), bản clone tại commit `5a97cf0`. Mã dựng bảng được điều chỉnh từ thư mục `BaoCao_KhoaHoc_LaTeX/tools`. Bố cục, cách chia bảng thành từng phần và hình SVG có thể khác PDF. Giữ quy ước hiển thị MSE theo đơn vị 10⁻⁶ khi báo cáo dùng đơn vị này. Các bảng có nhiều phần có thể lặp hàng đối chứng và tiêu đề. Dấu sao theo kiểm định của mã nguồn, hai sao tương ứng hiệu chỉnh Holm. Bản LaTeX là các đoạn bảng dùng booktabs, adjustbox, tabularx, amsmath, amssymb, cần trình biên dịch hỗ trợ tiếng Việt nếu muốn chèn vào tài liệu.

| Mục | Cách dựng |
|---|---|
| Chương 2, Hình 3.1 | Công thức và sơ đồ từ bản thảo cuối. Bảng 2.2 dùng kích thước đặc trưng trong properties.json. |
| Bảng 3.1–3.23 | Mô phỏng SDE, kiểm tra nhãn và signature, đối chiếu huấn luyện, Sig-OLR, số bước, bậc cắt, số đoạn, khoảng quan sát. Bảng 3.4, 3.7, 3.10 ghi cấu hình và lịch sử chạy gốc. |
| Bảng 3.24–3.44 | Điền khuyết, cơ chế khuyết, sai số điểm cuối, nhiễu, khử nhiễu và sai phân. Hình 3.7 dùng tọa độ đường minh họa seed 11 và mask khôi phục từ đồ thị vector của repo, rồi tính lại bốn cách điền. |
| Bảng 3.45–3.52 | Chín phương trình. JSON gốc thiếu K = 200 và 500 cho paper_1, ou_1, ou_pi, dw và mat. 20 trung bình của hai mạng lấy từ Bảng 3.50, đánh dấu `source = PDF 3.50` trong ext.json. Hình 3.14 dùng cùng dữ liệu. Chế độ huấn luyện mở rộng ext_long để tính lại cả 20 ô. |
| Bảng 3.53–3.63 | Nhiễu giao hoán, nhãn phụ thuộc đường, Brown phân thứ, nội suy và rủi ro Bayes. |
| Bảng 4.2 | Chế độ --paper tính lại từ nhật ký Keras của nhóm trong `tai_lap_tac_gia/ket_qua/lan_chay_2/pen`. Gồm đối chứng LSTM thô trong văn bản. Chế độ mặc định dùng mã [logsigRNN/learn_sde](https://github.com/logsigRNN/learn_sde/tree/b21d28f5cfbaf9b045bad1607784d3f12b8ec330/Pen-digit_learning) trong legacy/ (Apache 2.0) và hai script của nhóm. Keras 2.2.4 và TensorFlow 1.14 chạy trên CPU của máy ảo Colab trong môi trường Python 3.7 tách riêng. |
| Bảng 4.3 | Thí nghiệm BS23 của nhóm, bộ Pen-Digit gốc của E. Alpaydın và F. Alimoğlu (UCI, xem pendigits-orig.names). Dựng nhanh từ trung bình và độ lệch chuẩn lưu trong paired.json. Chế độ huấn luyện chạy lại 9 cấu hình × 3 seed với PyTorch. |
| Bảng 3.8, 4.1, 4.4 | Số liệu tham chiếu của Liao và cộng sự, các bảng 2, 6, 5 trong [bài báo](https://arxiv.org/abs/1908.08286). Không chạy thí nghiệm ChaLearn. |

## Tổ chức mã

- `src/logsig_rnn/` chứa mô phỏng, đặc trưng, mô hình, vòng huấn luyện và các thí nghiệm.
- `configs/` chứa cấu hình tái lập ba seed và danh mục bảng, hình. Lưới thí nghiệm và seed cho từng nhóm nằm trong `src/logsig_rnn/seminar/experiments_*.py`.
- `data/` chứa đầu vào Pen-Digit, JSON phân tích và thống kê đã lưu. `references/` chứa các bảng tĩnh và mã sơ đồ.
- `scripts/train.py` chạy mô phỏng và huấn luyện. `scripts/report.py`, `build_*.py`, `metrics.py` và `charts.py` dựng báo cáo.
- `tests/check.py` kiểm tra cú pháp Python, danh mục đầu ra, cấu trúc SVG, các cột K và một số giá trị đối chiếu. Chạy tự động ở cuối cả hai chế độ.
