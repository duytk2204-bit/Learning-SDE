# Khảo sát các mô hình máy học cho phương trình vi phân ngẫu nhiên

**Language:** [English](README.md) | Tiếng Việt

Kho mã nguồn và quy trình tái lập thực nghiệm cho báo cáo Seminar Chuyên ngành: **Khảo sát các mô hình máy học cho phương trình vi phân ngẫu nhiên**.

## Tóm tắt

Đề tài khảo sát bài toán **học ánh xạ nghiệm** của phương trình vi phân ngẫu nhiên (SDE): dự báo giá trị cuối $Y_T$ từ quỹ đạo điều khiển quan sát rời rạc $(t, W_t)$, đồng thời mở rộng sang bài toán phân loại quỹ đạo thực tế trên bộ dữ liệu chữ số viết tay **UCI Pen-Digit**.

Báo cáo đối chiếu năm mô hình chính — gồm hai mạng hồi quy đọc trực tiếp chuỗi gốc (`RNN0`, `LSTM0`) và ba mô hình dựa trên đặc trưng đường đi (`Sig-OLR`, `Sig-RNN`, `Logsig-RNN`) — xoay quanh ba câu hỏi nghiên cứu:

1. **Độ ổn định thứ hạng:** Thứ hạng giữa các mô hình trên dữ liệu đầy đủ có ổn định khi thay đổi seed, tập mẫu và độ dài chuỗi quan sát $K$ hay không?
2. **Bậc cắt và phép phân đoạn:** Nên điều chỉnh bậc cắt $m$ và số đoạn $N$ như thế nào khi khoảng quan sát $T$ dài hơn hoặc tốc độ hồi phục $\lambda$ tăng?
3. **Dữ liệu khuyết và nhiễu đo:** Khi thiếu quan sát hoặc có nhiễu, bao nhiêu sai số đến từ phần thông tin bị mất và bao nhiêu đến từ cách điền khuyết?

## Kết quả chính

### 1. Thứ hạng mô hình trên dữ liệu đầy đủ

- Trên bộ dữ liệu mô phỏng chính tại $T = 1$ (đơn vị MSE là $10^{-6}$), **Sig-RNN** đạt sai số trung bình thấp nhất (6,79 ± 0,93), gần tương đương với hồi quy tuyến tính **Sig-OLR** bậc 5 (7,14), trong khi **Logsig-RNN** đạt 10,48 ± 1,37.
- Với mạng đọc chuỗi gốc, rút ngắn độ dài chuỗi từ $K = 1.000$ xuống $K = 50$ giúp giảm sai số rõ rệt (`LSTM0` giảm từ 12,20 xuống 8,39; `RNN0` giảm từ 6.569,04 xuống 76,89).
- Khi đánh giá trên 10 bộ dữ liệu độc lập, thứ hạng giữa ba mô hình dùng đặc trưng thay đổi theo tập mẫu (`Sig-RNN` đứng đầu 5 bộ, `Sig-OLR` 4 bộ, `Logsig-RNN` 1 bộ). Do đó, việc so sánh mô hình cần báo cáo trên nhiều seed/tập mẫu và nêu rõ độ phân giải chuỗi đầu vào.

| Mô hình | MSE kiểm thử ($10^{-6}$, 5 seed) | Ghi chú |
| :--- | ---: | :--- |
| Sig-RNN | 6,79 ± 0,93 | Thấp nhất trên bộ dữ liệu chính |
| Sig-OLR | 7,14 | Nghiệm bình phương tối thiểu, không phụ thuộc seed |
| LSTM0 ($K = 50$) | 8,39 ± 1,63 | Giảm đáng kể so với đọc đủ 1.000 bước (12,20) |
| Logsig-RNN | 10,48 ± 1,37 | Rút gọn số chiều đặc trưng trên từng đoạn |
| RNN0 ($K = 50$) | 76,89 ± 20,00 | Sai số tăng mạnh ở chuỗi dài (6.569,04 tại $K = 1.000$) |

### 2. Vai trò của phép phân đoạn khi tăng khoảng quan sát và tốc độ hồi phục

- Lợi ích của việc chia đoạn bộc lộ rõ nhất khi khoảng quan sát $T$ lớn hoặc hệ có tốc độ hồi phục $\lambda$ nhanh. Tại $T = 10$, tăng số đoạn của **Logsig-RNN** bậc 4 từ $N = 4$ lên $N = 16$ giúp giảm MSE từ 866,2 xuống 24,3 (đơn vị $10^{-6}$).
- Khảo sát trên phương trình mẫu và họ Ornstein–Uhlenbeck cho thấy tích $\lambda T$ là đại lượng quyết định khi chọn giữa hồi quy toàn cục (`Sig-OLR`) và mô hình phân đoạn (`Sig-RNN`, `Logsig-RNN`), với mốc chọn số đoạn ban đầu quanh $N_* = \max(4, \lceil \lambda T / 2 \rceil)$.

### 3. Dữ liệu khuyết và nhiễu đo

- Cần tách biệt phần sai số không thể tránh do mất thông tin (rủi ro Bayes) khỏi biến dạng do phép điền khuyết. Nội suy tuyến tính giữ sai số ổn định khi khuyết bên trong quỹ đạo, trong khi gán `0` (đặc biệt khi gán cả kênh thời gian) tạo các bước nhảy giả làm biến dạng đặc trưng (MSE của `Sig-OLR` có thể tăng hơn 200 lần ở mức khuyết 20%).
- Với nhãn nhạy theo trạng thái cuối như $Y_T$, mất đoạn cuối quỹ đạo là nguồn sai số chi phối. Khi toàn bộ lưới chịu nhiễu đo, làm trơn Kalman–RTS kết hợp đo lặp tại điểm cuối giúp đưa sai số về gần mức dữ liệu không nhiễu.

### 4. Ứng dụng trên dữ liệu chữ viết tay UCI Pen-Digit

- Ở mức xóa 30% số điểm, **Logsig-RNN** bậc 4 chia đoạn theo thời gian tương đối đạt độ chính xác cao hơn cách chia lại theo chỉ số **6,05 điểm phần trăm** (97,27% so với 91,22%).
- Với `LSTM` đọc trực tiếp chuỗi tọa độ $(x, y)$, loại bỏ điểm khuyết cho độ chính xác cao hơn gán `0` tới **19,09 điểm phần trăm** (87,85% so với 68,76%).

## Hướng dẫn chạy

Toàn bộ quá trình mô phỏng, huấn luyện và dựng báo cáo chạy trên **Google Colab (GPU T4)**. Máy cục bộ chỉ đóng vai trò điều phối qua dòng lệnh, gửi mã nguồn và tải kết quả về.

### Yêu cầu môi trường

- Bash và Python 3.12+
- Tài khoản Google Colab có thể sử dụng GPU T4
- Công cụ `google-colab-cli` đã cài đặt và đăng nhập:

```bash
python -m pip install google-colab-cli
colab sessions
```

Nếu sử dụng Application Default Credentials có quyền Colab, có thể đặt thêm biến môi trường `COLAB_AUTH=adc`.

### Các chế độ chạy

Chạy lệnh sau tại thư mục gốc của dự án:

```bash
bash run_all.sh
```

Các tùy chọn hỗ trợ:

| Lệnh | Mục đích |
| :--- | :--- |
| `bash run_all.sh` (hoặc `--train`) | Khởi tạo phiên GPU T4, chạy toàn bộ mô phỏng, huấn luyện và dựng báo cáo. |
| `bash run_all.sh --quick` | Chạy nhanh bộ thử rút gọn để kiểm tra GPU và pipeline (không dùng số liệu cho kết luận khoa học). |
| `bash run_all.sh --validate` | Kiểm tra nhanh 5 mô hình trên dữ liệu đầy đủ (seed 0), các phép phân tích đại diện và xác minh cấu trúc 70 bảng, 17 hình mà không cần huấn luyện toàn bộ. |
| `bash run_all.sh --paper` | Tái tạo toàn bộ bảng và hình của báo cáo tại `results-paper/` từ dữ liệu JSON đã lưu sẵn. |
| `bash run_all.sh --render` | Dựng lại báo cáo từ các kết quả đã có trong `outputs/`. |

### Tiến độ và tiếp tục từ checkpoint

- Bộ thí nghiệm đầy đủ gồm 1.349 cấu hình SDE (chưa tách seed) cùng các phép phân tích và Pen-Digit, nên có thể cần nhiều phiên Colab.
- Trong quá trình huấn luyện, CLI tự động đồng bộ tiến độ về thư mục `outputs/` định kỳ. Nếu phiên Colab kết thúc sớm, giữ nguyên `outputs/` và chạy lại cùng lệnh để tiếp tục.
- Nếu đã có sẵn gói `checkpoint-t4.zip`, giải nén vào thư mục gốc sao cho `outputs/` nằm cạnh `run_all.sh` trước khi chạy.

### Xem kết quả

Sau khi hoàn tất, mở `results/index.html` (hoặc `results-paper/index.html` khi chạy chế độ `--paper`).

- `results/tables/`: 70 bảng kết quả định dạng CSV và LaTeX.
- `results/figures/`: 17 hình minh họa định dạng SVG.
- `results/verification.csv`: bảng đối chiếu kết quả vừa chạy với bản lưu trữ của báo cáo.

Danh mục đối chiếu từng bảng, hình và thiết lập thí nghiệm được trình bày trong [EXPERIMENTS.md](EXPERIMENTS.md).

## Cấu trúc dự án

- `run_all.sh`: tập lệnh điều phối toàn bộ pipeline trên Google Colab.
- `src/logsig_rnn/`: mã nguồn mô phỏng SDE, trích xuất đặc trưng signature/log-signature, kiến trúc mô hình và các thí nghiệm.
- `configs/`: cấu hình tái lập và danh mục bảng, hình.
- `data/` & `references/`: dữ liệu Pen-Digit, kết quả JSON lưu trữ và bảng tham chiếu.
- `scripts/`: các tập lệnh huấn luyện (`train.py`) và dựng báo cáo (`report.py`).
- `tests/`: các bài kiểm thử tự động về cú pháp và tính nhất quán của đầu ra.

## Nguồn tham khảo

- Bài báo gốc: S. Liao, T. Lyons, W. Yang, H. Ni, *Learning Stochastic Differential Equations using RNN with Log Signature Features*, [arXiv:1908.08286](https://arxiv.org/abs/1908.08286).
- Kho mã tham chiếu của tác giả: [logsigRNN/learn\_sde](https://github.com/logsigRNN/learn_sde) (nhánh Pen-Digit kế thừa theo giấy phép Apache 2.0).
- Kho mã nghiên cứu SDE của nhóm: [Learning-SDE](https://github.com/duytk2204-bit/Learning-SDE/tree/5a97cf0).
- Bộ dữ liệu chữ viết tay: *Pen-Based Recognition of Handwritten Digits* (E. Alpaydın & F. Alimoğlu, UCI Machine Learning Repository).

## Giấy phép và trích dẫn

Mã nguồn của nhóm sử dụng [Apache License 2.0](LICENSE). Dữ liệu UCI Pen-Digit và kết quả thực nghiệm do nhóm tạo và lưu trong kho sử dụng [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Nhóm giữ bản quyền báo cáo PDF. Xem [NOTICE](NOTICE) và [THIRD_PARTY.md](THIRD_PARTY.md) để biết nguồn và phạm vi áp dụng.

Dùng [CITATION.cff](CITATION.cff) để trích dẫn phần mềm. Khi sử dụng bài báo gốc hoặc bộ dữ liệu, vui lòng trích dẫn riêng từng nguồn.

## Liên hệ

- **Trần Khánh Duy** — Khoa Toán - Tin học, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM  
  <23110078@student.hcmus.edu.vn>
- **Đoàn Phú Quý** — Khoa Toán - Tin học, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM  
  <23110112@student.hcmus.edu.vn>
