# Logsig-RNN — tái lập paper arXiv:1908.08286 bằng PyTorch

Tái lập (re-implementation) paper

> **Learning stochastic differential equations using RNN with log signature features**
> Shujian Liao, Terry Lyons, Weixin Yang, Hao Ni — [arXiv:1908.08286v2](https://arxiv.org/abs/1908.08286)

dưới dạng một project Python thuần `.py` (không dùng notebook), viết bằng PyTorch.
Mục tiêu ưu tiên: **code bám sát mô tả trong paper**; những chi tiết paper không ghi thì lấy
theo notebook Keras mà chính tác giả công bố ([logsigRNN/learn_sde](https://github.com/logsigRNN/learn_sde),
được dẫn ở footnote 6 và 12 của paper) và được ghi chú rõ ở mục
[Đối chiếu với paper](#đối-chiếu-với-paper).

> Tên thư mục `Logsiq-RNN` giữ đúng theo yêu cầu; package Python bên trong tên là `logsig_rnn`.

## Mục lục

1. [Cấu trúc project](#cấu-trúc-project)
2. [Cài đặt](#cài-đặt)
3. [Dữ liệu](#dữ-liệu)
4. [Chạy thí nghiệm](#chạy-thí-nghiệm)
5. [Chạy trên Google Colab bằng Colab CLI](#chạy-trên-google-colab-bằng-colab-cli)
6. [Đối chiếu với paper](#đối-chiếu-với-paper)
7. [Kết quả tái lập](#kết-quả-tái-lập)
8. [Kiểm thử](#kiểm-thử)

## Cấu trúc project

```
Logsiq-RNN/
├── configs/                     # toàn bộ siêu tham số (YAML), mỗi bảng của paper một file
│   ├── sde/table2.yaml          #   Section 5.1  – SDE tổng hợp
│   ├── pendigits/default.yaml   #   Appendix D.1 – UCI pen-digit
│   ├── chalearn2013/            #   Section 5.3  – pt_logsig_rnn, rnn0, table4, table5
│   ├── ntu120/                  #   Section 5.2  – pt_logsig_lstm, pt_lstm, lstm, table3
│   └── smoke/                   #   cấu hình chạy thử với dữ liệu giả
├── src/logsig_rnn/
│   ├── signature/               # signature / log-signature thuần PyTorch (Section 2, Appendix A)
│   │   ├── tensor_algebra.py    #   exp, tích tensor (Chen), log trong đại số tensor cụt
│   │   ├── lyndon.py            #   từ Lyndon, cơ sở Lyndon (như iisignature), công thức Witt
│   │   └── functional.py        #   signature(), logsignature()
│   ├── layers/
│   │   ├── logsig_layer.py      # Log-Signature (Sequence) Layer – Definition 3.1
│   │   └── path_transforms.py   # Embedding / Accumulative / Time-incorporated – Section 3.3
│   ├── models/
│   │   ├── logsig_rnn.py        # Logsig-RNN (Model 3.1), RNN_0, Sig-RNN
│   │   ├── pt_logsig_rnn.py     # PT-Logsig-RNN (Figure 3, Table 7), LSTM baseline
│   │   ├── baselines.py         # Sig-OLR, bộ phân lớp RNN cho pen-digit
│   │   └── factory.py, common.py
│   ├── data/                    # sde.py, pendigits.py, chalearn2013.py, ntu120.py,
│   │                            # skeleton.py (tiền xử lý), augment.py, segmentation.py
│   ├── engine/                  # vòng lặp train/eval: regression.py (SDE), classification.py
│   ├── experiments/             # điều phối từng bảng/hình: sde.py, pendigits.py, skeleton.py,
│   │                            # figures.py, paper.py (số liệu gốc của paper để so sánh)
│   └── utils/
├── scripts/
│   ├── prepare_data.py          # chuẩn bị 4 bộ dữ liệu
│   ├── train.py / evaluate.py   # train / đánh giá một model skeleton từ file config
│   ├── reproduce.py             # tái lập từng bảng / hình của paper
│   ├── collect_results.py       # gom bảng / hình từ outputs/ vào results/
│   ├── colab/                   # launch.py: điều khiển Colab CLI (start / push / push-runs / run / tail /
│   │                            #   pull / upload / download / stop / status); remote_job.py: phần chạy trên VM;
│   │                            # fetch_ntu120.py: tải + giải nén skeleton NTU ngay trên VM (tải các file
│   │                            #   cùng lúc; --retry-minutes: xin lại file bị Google Drive từ chối);
│   │                            # fetch_chalearn2013.py: tải Chalearn 2013 từ Kaggle, chỉ giữ file skeleton,
│   │                            #   và tải file nhãn của tập validation do ban tổ chức phát hành;
│   │                            # gdrive_available.py: kiểm tra file Google Drive đã tải được chưa;
│   │                            # place_file.py: đặt file vừa upload vào đúng thư mục trên VM
│   └── diagnostics/             # kiểm tra phụ về dữ liệu Chalearn 2013 (không thuộc pipeline tái lập)
├── tests/                       # 93 unit test (toán, kiến trúc, dữ liệu, pipeline, script Colab, kiểm tra phụ)
├── results/                     # kết quả đã chạy (bảng Markdown, JSON, hình)
├── pyproject.toml, requirements.txt
```

## Cài đặt

```bash
pip install -r requirements.txt        # torch, numpy, scipy, pyyaml, matplotlib, tqdm
pip install -e .                       # không bắt buộc: các script tự thêm src/ vào sys.path
```

Không cần `iisignature`/`esig`/`signatory`: log-signature được cài đặt lại bằng PyTorch nên chạy
được trên GPU và lan truyền ngược bằng autograd (thay cho `iisignature.logsigbackprop` mà tác
giả dùng — Eq. (10)–(11)). Nếu máy có `iisignature`, test sẽ tự đối chiếu kết quả với thư viện đó.

## Dữ liệu

| Bộ dữ liệu | Dùng cho | Cách lấy |
|---|---|---|
| SDE tổng hợp | Table 2 | tự sinh: `python scripts/prepare_data.py sde` (hoặc tự động khi chạy `reproduce.py table2`) |
| UCI Pen-Digit | Table 6, Figure 2/4/5/6/8/9 | tự tải (~3 MB) từ UCI: `python scripts/prepare_data.py pendigits` |
| Chalearn 2013 | Table 4, 5 | **phải tự tải**: cần tài khoản Kaggle đã chấp nhận điều khoản của cuộc thi [*Multi-modal Gesture Recognition*](https://www.kaggle.com/competitions/multi-modal-gesture-recognition). Chỉ cần các file `Sample*_data.mat` (skeleton + nhãn) nằm trong `training1..4.tar.gz` (tập train) và `validation1..3.tar.gz` (tập validation); `scripts/colab/fetch_chalearn2013.py --splits train val val_labels` tải lần lượt từng file nén (riêng tập train đã 21 GB, phần lớn là video), lấy riêng các file này rồi xoá file nén. Các phiên của tập validation **không kèm nhãn**: nhãn của chúng được ban tổ chức phát hành riêng sau cuộc thi (`labels.tar.gz`, 25 kB, mỗi phiên một file `SampleXXXXX.txt` gồm các dòng `tên cử chỉ;frame đầu;frame cuối`). Trang dữ liệu gốc `sunai.uoc.edu/chalearn` không còn hoạt động; phần `val_labels` của script lấy file này từ [bản lưu của Internet Archive](https://web.archive.org/web/20161120155915/http://sunai.uoc.edu/chalearn/) và không cần tài khoản. Đúng protocol của paper (train trên tập train, test trên tập validation): `python scripts/prepare_data.py chalearn2013 --train-dir <train> --val-dir <val> --val-labels <val_labels>`. Cũng có thể tách tập test từ tập train: `--holdout-fraction 0.3333 --holdout-mode last` (hoặc `interleaved`) thay cho `--val-dir`; xem [kết quả Chalearn](#section-53--chalearn-2013-table-4-5). Đây là bản phát hành năm 2013 của bộ dữ liệu; bản phát hành năm 2014 (Montalbano V2, nhiều khả năng là bản paper dùng) chỉ có trên trang ChaLearn LAP và hiện không đăng ký tải được. |
| NTU RGB+D 120 | Table 3 | **cần tự tải** (~10 GB, theo điều khoản sử dụng của bộ dữ liệu): hai file skeleton `nturgbd_skeletons_s001_to_s017.zip` và `nturgbd_skeletons_s018_to_s032.zip`, lấy tại <https://rose1.ntu.edu.sg/dataset/actionRecognition> hoặc qua hai link Google Drive "skeleton data only" trong README của <https://github.com/shahroudy/NTURGB-D> (ở đó cũng có danh sách 535 mẫu thiếu skeleton `Matlab/NTU_RGBD120_samples_with_missing_skeletons.txt`). Sau đó: `python scripts/prepare_data.py ntu120 --raw-dir <thư mục chứa *.skeleton> --ignore-file <file danh sách> --normalize max_abs body_frame`. Trên Colab có thể dùng `scripts/colab/fetch_ntu120.py --ids <id file 1> <id file 2>` để tải + giải nén thẳng trên VM. |

## Chạy thí nghiệm

```bash
python scripts/reproduce.py table2      # Section 5.1  – SDE: RNN_0 / Sig-OLR / Sig-RNN / Logsig-RNN
python scripts/reproduce.py pendigits   # Appendix D.1 – Figure 8, Table 6, Figure 9
python scripts/reproduce.py figures     # Figure 2, 4, 5, 6 (tính chất của log-signature)
python scripts/reproduce.py table4      # Section 5.3  – Chalearn 2013 (cần dữ liệu)
python scripts/reproduce.py table5      # Section 5.3  – Chalearn 2013, thiếu frame (cần dữ liệu)
python scripts/reproduce.py table3      # Section 5.2  – NTU RGB+D 120 (cần dữ liệu)
python scripts/reproduce.py table7      # in bảng kiến trúc, so với Table 7
python scripts/reproduce.py sde_grid    # (ngoài paper) sai số Logsig-RNN theo M và N
```

Mọi siêu tham số nằm trong `configs/`; ghi đè từ dòng lệnh bằng `--set`:

```bash
python scripts/reproduce.py table2 --set "train.seeds=[0]" data.interpretation=ito
python scripts/train.py --config configs/chalearn2013/pt_logsig_rnn.yaml --set train.augment=true
python scripts/train.py --config configs/smoke/synthetic_skeleton.yaml      # chạy thử, không cần dữ liệu
```

Kết quả ghi vào `outputs/<target>/` (JSON + Markdown + log); checkpoint của model skeleton ở
`outputs/runs/...`.

## Chạy trên Google Colab bằng Colab CLI

Cần [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) đã đăng nhập
(`colab sessions` chạy được). Script `scripts/colab/launch.py` gói các bước:

```bash
python scripts/colab/launch.py start --gpu T4                    # cấp runtime (tính compute unit)
python scripts/colab/launch.py push                              # nén + upload + giải nén project
python scripts/colab/launch.py run -- -m unittest discover -s tests
python scripts/colab/launch.py run -- scripts/reproduce.py table2
python scripts/colab/launch.py run -- scripts/reproduce.py pendigits
python scripts/colab/launch.py pull                              # tải outputs/ về outputs/colab/
python scripts/colab/launch.py stop                              # NHỚ trả runtime
```

`run` thực thi `python <tham số>` trong `/content/Logsiq-RNN` trên VM, in log trực tiếp và đồng
thời ghi ra `outputs/_colab/<job>.log` trên VM (mất kết nối không mất kết quả; xem lại bằng
`launch.py tail`). Dùng `-s <tên>` để chạy nhiều phiên. `run` trả về đúng mã thoát của job trên VM, nên
có thể nối các bước và dừng khi một bước lỗi.

Với NTU RGB+D 120 (Table 3), dữ liệu được tải và giải nén ngay trên VM:

```bash
python scripts/colab/gdrive_available.py --ids <id file 1> <id file 2>    # "available" rồi mới thuê GPU
python scripts/colab/launch.py run -- scripts/colab/fetch_ntu120.py --ids <id file 1> <id file 2> --retry-minutes 45
python scripts/colab/launch.py run -- scripts/prepare_data.py ntu120 --raw-dir data/ntu120_raw \
    --ignore-file data/ntu120_raw/NTU_RGBD120_samples_with_missing_skeletons.txt
python scripts/colab/launch.py run -- scripts/reproduce.py table3
```

Hai file skeleton trên Google Drive của nhóm tác giả bộ dữ liệu có thể bị chặn nhiều giờ vì hết hạn mức
tải ("Too many users have viewed or downloaded this file recently"). Khi đó tạo bản sao hai file trong
Google Drive của mình, bật chia sẻ "bất kỳ ai có đường liên kết" và dùng id của hai bản sao: bản sao có
hạn mức tải riêng (bảng `body_frame` ở phần kết quả được chạy theo cách này). VM mất dữ liệu khi `stop`,
nên chạy hết các bước cần dữ liệu trong cùng một phiên.

Với Chalearn 2013 (Table 4, 5), dữ liệu được tải từ Kaggle ngay trên VM. `kaggle.json` là khoá API của
tài khoản Kaggle (Settings → API); script chỉ chép file này vào `~/.kaggle` cho lệnh `kaggle` đọc, không
tự đọc nội dung:

```bash
python scripts/colab/launch.py upload <đường dẫn tới kaggle.json> /content/kaggle.json
python scripts/colab/launch.py run -- scripts/colab/fetch_chalearn2013.py --splits train val val_labels --out data/chalearn2013_raw
python scripts/colab/launch.py run -- scripts/prepare_data.py chalearn2013 --train-dir data/chalearn2013_raw/train \
    --val-dir data/chalearn2013_raw/val --val-labels data/chalearn2013_raw/val_labels \
    --out data/chalearn2013/chalearn2013_39f_official.npz
python scripts/colab/launch.py run -- scripts/reproduce.py table4 --out outputs/table4_official \
    --set common.dataset.path=data/chalearn2013/chalearn2013_39f_official.npz
```

Nếu các file `.mat` đã có trên máy cá nhân thì chuẩn bị file `.npz` ở đó rồi đưa lên VM (các bảng Chalearn
trong README được chạy theo cách này, khỏi tải lại 21 GB cho mỗi phiên Colab):

```bash
python scripts/colab/launch.py upload data/chalearn2013/chalearn2013_39f_official.npz /content/chalearn2013_39f_official.npz
python scripts/colab/launch.py run -- scripts/colab/place_file.py /content/chalearn2013_39f_official.npz \
    data/chalearn2013/chalearn2013_39f_official.npz "&&" scripts/reproduce.py table4 --out outputs/table4_official \
    --set common.dataset.path=data/chalearn2013/chalearn2013_39f_official.npz
```

Một số lệnh khác của `launch.py`:

* `run -- a.py ... "&&" b.py ...` nối nhiều lệnh trong một lần thực thi trên VM: chuỗi dừng ở lệnh lỗi đầu
  tiên và vẫn chạy tiếp trên VM khi máy cá nhân mất kết nối;
* `push-runs [--match <chuỗi>]` upload kết quả từng seed đã `pull` về (`outputs/colab/runs`) để VM mới
  không train lại seed đã xong (kết quả được nhận lại theo dataset + model + cấu hình train);
* `upload <file> <đường dẫn trên VM>` / `download <đường dẫn trên VM> <file>` chép một file, dùng được cả
  khi VM đang chạy job. `upload` chỉ ghi được vào thư mục đã có trên VM (`/content` luôn có), nên file dữ
  liệu được đưa vào project bằng `run -- scripts/colab/place_file.py /content/<file> data/.../<file>`.
  Một lần gửi của Colab CLI không nhận được file quá lớn (file 67 MB lên được, file 96 MB thì không), nên
  file trên 40 MB được `upload` cắt thành nhiều phần, gửi từng phần rồi ghép lại và đối chiếu SHA-256
  trên VM (bước ghép cần VM đang rảnh);
* `status` liệt kê các phiên đang mở và số compute unit còn lại.

## Đối chiếu với paper

### Ánh xạ paper → code

| Trong paper | Nội dung | Trong code |
|---|---|---|
| Def. 2.2, Lemma A.1–A.2 | Signature của đường gấp khúc: `S(X) = ⊗ exp(ΔX_i)` (đồng nhất thức Chen) | `signature/tensor_algebra.py`: `tensor_exp`, `mult_exp`, `signature_levels` |
| Def. 2.3–2.4, Eq. (6) | Log-signature = logarit trong đại số tensor | `signature/tensor_algebra.py`: `tensor_log` |
| Thm 2.1, A.5, A.6 | Log-signature là phần tử Lie; số chiều theo công thức Witt | `signature/lyndon.py`: cơ sở Lyndon, `logsig_dim` |
| Def. 3.1, Eq. (9) | **Log-Signature (Sequence) Layer**: `l_k = lS_M(x)` trên `[u_k, u_{k+1}]`, không có trọng số | `layers/logsig_layer.py`: `LogSignatureSequence` |
| Eq. (10)–(11) | Lan truyền ngược qua log-signature | autograd của PyTorch (kiểm bằng `gradcheck`) |
| Model 3.1, Remark 3.1 | **Logsig-RNN** = Log-Signature Layer → RNN; `M = 1` ⇒ RNN trên số gia | `models/logsig_rnn.py`: `LogsigRNN`, `SequenceRNN` |
| Section 3.3 | Embedding Layer (tuyến tính), Accumulative Layer (tổng riêng phần), Time-incorporated Layer `(t_i, X_{t_i})` | `layers/path_transforms.py` |
| Figure 3 | **PT-Logsig-RNN**: PT layers → Logsig layer → RNN/LSTM/GRU → Fully-connected | `models/pt_logsig_rnn.py`: `PTLogsigRNN` |
| Table 7, Appendix D.2 | Kiến trúc cho NTU RGB+D 120 | `configs/ntu120/pt_logsig_lstm.yaml` (test `test_ntu_architecture_matches_table_7`) |
| Appendix D.3 | Kiến trúc + tiền xử lý + augmentation cho Chalearn 2013 | `configs/chalearn2013/pt_logsig_rnn.yaml`, `data/skeleton.py`, `data/augment.py` |
| Section 5.1, Example 5.1 | SDE, Milstein, 3 kiểu đầu vào, 4 phương pháp | `data/sde.py`, `experiments/sde.py`, `configs/sde/table2.yaml` |
| Table 5 | Đặt `r`% frame về 0 khi test | `data/skeleton.py`: `zero_frames` |
| Appendix D.1 | UCI pen-digit: Figure 8, Table 6, Figure 9 | `data/pendigits.py`, `experiments/pendigits.py` |
| Figure 2, 4, 5, 6 | Tính chất của (log-)signature | `experiments/figures.py` |

Kiến trúc NTU in ra từ code (`python scripts/reproduce.py table7`) trùng từng dòng với Table 7:

| Layer | Output shape (code) | Table 7 |
|---|---|---|
| Input | (72, 25, 6) | (72, 25, 6) |
| Conv2D, kernel 1×1×32 | (72, 25, 32) | (72, 25, 32) |
| Conv2D, kernel 5×1×16 | (68, 25, 16) | (68, 25, 16) |
| Conv1D, kernel 1×400×40 | (68, 40) | (68, 40) |
| Logsig, M = 2 | (32, 820) | (32, 820) |
| Add Starting Points | (32, 860) | (32, 860) |
| LSTM (return sequences) | (32, 256) | (32, 256) |
| Output | 120 | 120 |

### Chi tiết paper không ghi — lấy theo notebook của tác giả

| Chi tiết | Giá trị dùng | Nguồn |
|---|---|---|
| Tối ưu | Adam, lr = 1e-3 (ε = 1e-7 như Keras) | notebook SDE / gesture / action |
| SDE: mạng | LSTM 64 hidden → Dense(1), batch 64 lấy mẫu có hoàn lại; "epoch" = 1 bước mini-batch; dừng khi loss của mini-batch < ngưỡng | `LSTM_Learning_Lib.py`, `train_logsig_rnn.py` |
| Skeleton: BatchNorm trên chuỗi log-signature, đầu ra LSTM → Dropout → Flatten → Dense | có (tắt được bằng `logsig_batchnorm`) | `PT_logsig_RNN.py`, `LP_logsig_rnn.py` |
| Chalearn: kernel Conv2D thứ hai | 3×1, padding "same" (NTU: 5×1, không padding — theo Table 7) | `LP_logsig_rnn.py` |
| Chalearn: batch 120, 500 epoch, ReduceLROnPlateau(loss, ×0.8, patience 50); augmentation = nối thêm bản xoay / dịch / nhiễu vào mỗi batch | | `run_gesture.py`, `data_generator.py` |
| NTU: batch 256, 60 epoch, EarlyStopping(loss, patience 20) | | `action_recognition_example.ipynb` |
| Pen-digit: BiLSTM(256) → GlobalAveragePooling → Dense(512, ReLU) → Dropout(0.3) → Dense(10); batch 200, 60 epoch; chuẩn hoá nét bút về `[-1, 1]²` | | `Pen-digit_learning/` |
| Khởi tạo trọng số | kiểu Keras (Glorot uniform, orthogonal, forget bias = 1) | mặc định của Keras |
| Phân đoạn `[u_k, u_{k+1}]` | chỉ số `round(linspace(1, n, N+1)) - 1`, các đoạn chung điểm đầu mút | `cus_layers.py` |

### Chỗ notebook của tác giả khác paper — code này theo paper

| Hạng mục | Paper (dùng trong code này) | Notebook của tác giả |
|---|---|---|
| Tích phân của SDE | Stratonovich ("the integral is in the Stratonovich sense") → Milstein `Y + a·dt + Y·dW + ½·Y·dW²` | Milstein cho dạng Itô: `… + ½·Y·(dW² − dt)` (bật lại bằng `data.interpretation=ito`) |
| Số mẫu SDE | 2000 mẫu, 80% train / 20% test | 2200 mẫu, 200 mẫu cuối để test |
| Đặc trưng Logsig-RNN cho SDE | `(4, 8)` = chỉ log-signature bậc 4 (Table 2) | thêm giá trị đầu đoạn của `W` (9 chiều) |
| Ngưỡng dừng / số bước | `2·10⁻⁶`, tối đa 25k | `0.001/512`, tối đa 8·10⁶ |
| Chalearn: số khớp | 20 khớp 3D | dữ liệu đã xử lý của tác giả có 19 khớp |
| Time-incorporated | `(t_i, X_{t_i})`: thời gian là kênh đầu | thời gian là kênh cuối (chỉ là hoán vị toạ độ) |

### Chỗ paper không nhất quán / mơ hồ và cách xử lý

* **Table 7** ghi mô tả "M = 2, N = 4" nhưng output shape là `(32, 820)`, `(32, 860)`, `(32, 256)`
  ⇒ số đoạn thực tế là **N = 32** (notebook của tác giả cũng dùng 32). Config mặc định dùng
  `n_segments: 32`; đổi bằng `--set model.n_segments=4`.
* **Appendix D.3** liệt kê "Conv1D, Time-incorporated layer and Accumulative Layer" còn Figure 3 và
  Section 3.3 ghi thứ tự embedding → accumulative → time-incorporated. Mặc định code dùng thứ tự của
  Figure 3 (cũng là thứ tự trong notebook của tác giả: cộng dồn trước rồi mới thêm thời gian); thứ tự
  theo câu chữ của D.3 bật bằng `--set model.pt_order=time_accumulative`.
* **"before 25k epochs"** (Section 5.1): code hiểu một "epoch" là một bước Adam trên mini-batch 64 mẫu
  và dừng khi loss của mini-batch < 2·10⁻⁶, như notebook của tác giả; cách hiểu này khớp với thời gian
  train trong Table 2 (`RNN_0`: 50930 s cho 25k bước ≈ 2 s/bước). Hiểu theo nghĩa đen (25k lượt qua 1600
  mẫu) thì đặt `train.max_iters=625000`; dừng theo loss trên cả tập train: `train.stop_criterion=train_set`.
* Paper không nói cột "Error" của Table 2 là sai số train hay test; code báo cáo cả hai (bảng kết quả
  bên dưới dùng sai số test trên 400 mẫu để riêng).
* "Add Starting Points" chỉ được nêu cho NTU (Table 7, D.2); với Chalearn code cũng bật (như notebook
  của tác giả), tắt bằng `model.add_start_point=false`.
* Paper chỉ viết "we normalize the data" cho skeleton: code chia mỗi clip cho trị tuyệt đối lớn nhất
  (đưa về `[-1, 1]`) sau khi trừ "central joint". Bài báo [22] — nguồn của các số được trích trong Table
  4, có chung tác giả và mô tả tiền xử lý bằng gần như cùng một câu — ghi rõ bước này: "normalized to the
  range of [-1, 1] over the entire video clip" ([arXiv:1811.07081](https://arxiv.org/abs/1811.07081),
  mục 5.2).
* **Protocol của Chalearn 2013.** Paper không ghi số mẫu hay cách chia dữ liệu; Section 5.3 đánh giá trên
  "the validation set" của cuộc thi (chú thích Table 5 lại ghi "testing set"), như các phương pháp được
  trích trong Table 4. Code của tác giả rõ hơn: `gesture_learning/run_gesture.py` train trên
  `cha_train.npy`, hết 500 epoch thì `model.evaluate` trên `cha_val.npy`, và README của thư mục đó dẫn
  nguồn dữ liệu là `http://sunai.uoc.edu/chalearn/` — trang dữ liệu gốc của cuộc thi năm 2013 (hai file
  `.npy` đã xử lý, 39 frame × 19 khớp, không được công bố). Code ở đây vì vậy hiểu protocol là: train
  trên 393 phiên của tập train, test trên 287 phiên của tập validation
  (`prepare_data.py ... --val-dir ... --val-labels ...`). Các phiên validation còn tải
  được (Kaggle) không kèm nhãn; nhãn lấy từ file `labels.tar.gz` mà ban tổ chức phát hành riêng (xem mục
  [Dữ liệu](#dữ-liệu)). `prepare_data.py` còn có `--holdout-fraction` / `--holdout-mode` để tách tập test
  từ các phiên ghi của tập train. Kết quả của cả ba cách ở
  [Section 5.3](#section-53--chalearn-2013-table-4-5). Lưu ý: đó là cách chia của bản phát hành năm 2013
  (7754 / 3362 cử chỉ train / validation); một bài báo sau này của nhóm tác giả ghi 6850 / 3454 mẫu, tức
  số mẫu của bản phát hành năm 2014, nên nhiều khả năng dữ liệu của paper không phải bản này (xem
  [Dữ liệu của paper](#dữ-liệu-của-paper-nhiều-khả-năng-là-bản-phát-hành-năm-2014)).
* **Tiền xử lý NTU không được mô tả trong paper.** Code đọc file `.skeleton`, khử nhiễu theo thông lệ
  của bộ dữ liệu (bỏ track quá ngắn hoặc "rộng hơn cao" — bàn ghế bị nhận nhầm; gộp các track không
  trùng thời gian của cùng một người; giữ 2 người chuyển động nhiều nhất), nội suy tuyến tính về 72
  frame, và có hai kiểu chuẩn hoá (`--normalize`): `max_abs` — đúng cách paper mô tả cho Chalearn (trừ
  vị trí trung bình rồi đưa về `[-1, 1]`); `body_frame` — phép "skeleton normalization" của chính
  benchmark NTU RGB+D (gốc toạ độ ở giữa cột sống, trục X theo hai vai, trục Y theo cột sống, đơn vị
  là chiều dài cột sống; tính trên frame đầu của diễn viên chính). Table 3 được chạy với cả hai kiểu.
* Baseline "LSTM (baseline)", "PT + LSTM" (Table 3) và `RNN_0` (Table 4) không được mô tả chi tiết ⇒
  dùng đúng phần "đuôi" của PT-Logsig-RNN (LSTM → Dropout → Flatten → Dense) để phép so sánh chỉ khác
  ở các layer được thêm/bớt.
* Thiếu dữ liệu ở thí nghiệm SDE: mỗi đường mất 5% điểm ngẫu nhiên (giữ 2 đầu mút). Đường được coi là
  nội suy tuyến tính của các điểm quan sát (đúng "functional view" của Section 2) và log-signature
  được tính trên các khoảng thời gian cố định `[kT/N, (k+1)T/N]`; `RNN_0` chỉ nhận dãy giá trị `W`.

## Kết quả tái lập

Tất cả số liệu dưới đây được chạy bằng Colab CLI trên Google Colab (Tesla T4, PyTorch 2.14, Python
3.13) ngày 28–29/11/2026; file gốc (JSON, Markdown, log, hình) nằm trong `results/`. Số trong ngoặc
vuông / cột "paper" là số của paper.

| Thí nghiệm của paper | Trạng thái |
|---|---|
| Table 2 — SDE tổng hợp | **đã chạy** (3 seed) — xu hướng khớp, độ lớn sai số **không** khớp, xem phân tích bên dưới |
| Figure 8, Table 6, Figure 9 — UCI pen-digit | **đã chạy** (3 seed) — khớp tốt |
| Figure 2, 4, 5, 6 — tính chất log-signature | **đã chạy** — khớp |
| Table 7 — kiến trúc NTU | **khớp từng dòng** (kiểm bằng test) |
| Table 3 — NTU RGB+D 120 | **đã chạy** (3 seed, hai kiểu chuẩn hoá skeleton) — model chính đạt 65.60 ± 0.27 / 66.59 ± 0.26 (`max_abs`) và 66.47 ± 0.25 / 68.38 ± 0.12 (`body_frame`) so với 65.7 / 64.5 của paper; baseline cao hơn paper |
| Table 4, 5 — Chalearn 2013 | **đã chạy** (3 seed) với cách chia chính thức của bản phát hành năm 2013 (train trên tập train, test trên tập validation) và hai cách tách tập test từ tập train. Model chính (có augmentation) đạt 78.02 ± 0.27 ở cách chia chính thức, 89.00 ± 0.37 khi tập test gồm cùng những người với tập train và 57.93 ± 1.54 khi gồm người khác, so với 93.27 của paper; nhiều khả năng paper dùng bản phát hành năm 2014 của bộ dữ liệu, không còn tải được. Tính bền với thiếu frame (Table 5) lặp lại ở cả ba cách. Cột M = 4 của Table 5 chưa chạy xong |

### Section 5.1 — SDE tổng hợp (Table 2)

**Bảng A — đúng thiết lập paper ghi** (T = 10, bước T/50000, 2000 mẫu chia 80/20, N = 4; Stratonovich;
sai số = MSE × 10⁻⁶, trung bình ± độ lệch chuẩn trên 3 seed; thời gian gồm cả tính đặc trưng).
Phương sai của `Y_T` trên tập test là 1.18·10⁻².

| Dữ liệu | Phương pháp | Fea. dim | Sai số **test** | Sai số train khi dừng | Sai số paper | Thời gian (s) | Paper (s) |
|---|---|---|---|---|---|---|---|
| High frequency (50k bước) | RNN_0 | (50k, 1) | – | – | – | – | – |
| | Sig-OLR | 62 | 5108 | 3819 | 2.25 | 2.4 | 178 |
| | Sig-RNN | (4, 14) | 3556 ± 124 | 3.49 | 2.40 | 47.8 | 360 |
| | **Logsig-RNN** | (4, 8) | **873 ± 37** | 6.41 | 2.14 | 59.6 | 529 |
| Down-sampling (1k bước) | RNN_0 | (1k, 1) | 238 ± 76 | 16.9 | 7.79 | 140.4 | 50930 |
| | Sig-OLR | 62 | 5107 | 3818 | 3.69 | 0.2 | 9 |
| | Sig-RNN | (4, 14) | 3721 ± 206 | 5.44 | 2.55 | 38.7 | 177 |
| | **Logsig-RNN** | (4, 8) | **873 ± 43** | 8.46 | 2.16 | 59.1 | 343 |
| Missing data (bỏ 5% của 1k) | RNN_0 | (950, 1) | 266 ± 60 | 32.0 | 16.40 | 134.5 | 47114 |
| | Sig-OLR | 62 | 5107 | 3818 | 3.75 | 0.3 | 9 |
| | Sig-RNN | (4, 14) | 3701 ± 280 | 3.20 | 3.05 | 40.5 | 182 |
| | **Logsig-RNN** | (4, 8) | **853 ± 69** | 7.27 | 2.91 | 60.5 | 372 |

Tái lập được (định tính):

* Trong ba phương pháp dùng signature, Logsig-RNN tốt nhất ở cả ba kiểu đầu vào
  (873 < 3556–3721 < 5107), đúng thứ hạng "Logsig-RNN tốt nhất" của paper.
* Logsig-RNN ổn định với down-sampling và thiếu dữ liệu: 873 → 873 → 853.
* Chiều thời gian của RNN giảm từ 50k/1k xuống 4 và Logsig-RNN train nhanh hơn `RNN_0` (60 s so với
  ~137 s). Tỉ lệ chỉ ~2.3 lần chứ không phải ~150 lần như paper: LSTM dùng cuDNN trên T4 xử lý chuỗi
  1000 bước rất nhanh, còn paper dùng Keras/TensorFlow 2019.
* Sai số *train* lúc dừng (3–8·10⁻⁶) cùng bậc với các con số paper báo cáo (2.1–3.8·10⁻⁶).

**Không** tái lập được:

* Độ lớn sai số *test*: ~10⁻³ thay vì ~2·10⁻⁶ (kém khoảng 400 lần). Để đạt 2·10⁻⁶ mô hình phải giải
  thích 99.98% phương sai của `Y_T`.
* Với N = 4, baseline `RNN_0` trên dữ liệu thô (238–266) lại *tốt hơn* Logsig-RNN (853–873) — ngược
  với Table 2.

Các phép thử thêm dưới đây (ngoài paper) cho thấy đây không phải lỗi cài đặt mà là giới hạn của chính
thiết lập "T = 10, N = 4": nghiệm tường minh `Y_T = ∫₀ᵀ exp(−π(T−s) + W_T − W_s) sin(πs) ds` chỉ "nhớ"
một đoạn ngắn cỡ 1/π ở cuối đường đi, trong khi mỗi đoạn `[u_k, u_{k+1}]` dài tới 2.5.

**Bảng B — thăm dò: giữ nguyên mọi thứ, chỉ đổi T = 1** (`--set data.horizon=1.0`)

| Dữ liệu | Phương pháp | Sai số test | Sai số train khi dừng | Sai số paper | Số bước | Thời gian (s) |
|---|---|---|---|---|---|---|
| High frequency | Sig-OLR | 7.12 | 5.36 | 2.25 | – | 2.4 |
| | Sig-RNN | 6.94 ± 0.74 | 4.72 | 2.40 | 3304 | 8.4 |
| | Logsig-RNN | 10.16 ± 0.24 | 6.02 | 2.14 | 4412 | 11.3 |
| Down-sampling | RNN_0 | 19.86 ± 16.05 | 15.05 | 7.79 | 18434 | 102.1 |
| | Sig-OLR | 7.14 | 5.39 | 3.69 | – | 0.3 |
| | Sig-RNN | 7.05 ± 0.82 | 4.80 | 2.55 | 3304 | 7.5 |
| | Logsig-RNN | 11.03 ± 1.28 | 6.71 | 2.16 | 4234 | 9.9 |
| Missing data | RNN_0 | 19.56 ± 2.08 | 11.95 | 16.40 | 19792 | 104.5 |
| | Sig-OLR | 7.11 | 5.39 | 3.75 | – | 0.3 |
| | Sig-RNN | 7.08 ± 0.80 | 4.80 | 3.05 | 3304 | 7.9 |
| | Logsig-RNN | 11.02 ± 1.35 | 6.70 | 2.91 | 4234 | 10.0 |

Với T = 1 toàn bộ bảng rơi về đúng bậc độ lớn của paper (7–20·10⁻⁶ so với 2–16·10⁻⁶), `RNN_0` kém nhất
và chậm nhất (~10 lần) như paper mô tả, các phương pháp signature đạt ngưỡng dừng chỉ sau 3–4 nghìn
bước. Vì vậy nhiều khả năng số liệu Table 2 được tạo ở thang thời gian ngắn hơn "T = 10" (hoặc với một
thiết lập khác mô tả); từ paper không thể khẳng định điều này, nên Bảng A vẫn là bảng "đúng theo paper".
Ở T = 1 Logsig-RNN (10–11) nhỉnh kém Sig-RNN / Sig-OLR (~7); trong paper ba số này cũng sát nhau
(2.14 / 2.40 / 2.25).

**Bảng C — sai số test của Logsig-RNN theo số đoạn N và bậc M** (T = 10, dữ liệu 1k bước, seed 0;
`python scripts/reproduce.py sde_grid`; trong ngoặc là số bước train, 25000 = chưa chạm ngưỡng dừng)

| N \ M | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| 4 | 15159 [25000] | 3828 [21266] | 814 [25000] | 473 [25000] |
| 8 | 2444 [21449] | 355 [25000] | 81.6 [25000] | 27.7 [18980] |
| 16 | 178 [25000] | 47.3 [25000] | 28.3 [10134] | 27.0 [10714] |
| 32 | 33.1 [25000] | 25.9 [6889] | – | – |

Chỉ cần chia mịn hơn (N ≥ 8, M ≥ 4) là Logsig-RNN đạt ~26–28·10⁻⁶ — tốt hơn `RNN_0` (238) gần 9 lần với
8–16 bước thời gian thay vì 1000, đúng tinh thần Theorem 4.1 (cần ΔD đủ nhỏ) và kết luận của paper. Sai
số chững ở ~26–28·10⁻⁶ vì quy tắc dừng theo mini-batch ngắt huấn luyện sớm. (Lưới được dừng sau ô
N = 32, M = 3 để tiết kiệm thời gian.)

**Bảng D — dùng bộ mô phỏng dạng Itô như notebook của tác giả** (`--set data.interpretation=ito`):
cùng bức tranh — Logsig-RNN 556 ± 45 / 569 ± 39 / 570 ± 40, Sig-RNN 2555 / 2544 / 2551, Sig-OLR 3329
(phương sai `Y_T` test 8.1·10⁻³); chi tiết ở `results/table2_ito/table2.md`.

### Appendix D.1 — UCI pen-digit (Figure 8, Table 6, Figure 9)

Dữ liệu tải từ UCI khớp với những gì notebook của tác giả in ra: 7494 / 3498 mẫu, độ dài các mẫu
đầu (78, 39, 53), và signature bậc 3 của mẫu `train_X[47]` trùng với số tác giả in bằng `esig`
(sai khác lớn nhất 5·10⁻⁹). Độ chính xác (%) là trung bình 3 seed.

**Figure 8 — độ chính xác test của Logsig-RNN theo bậc M và số đoạn N**

| # Seg (N) | M=2 | M=3 | M=4 | M=5 | M=6 |
|---|---|---|---|---|---|
| 2 | 97.29 [96.80] | 97.47 [96.45] | 97.58 [96.65] | 97.52 [96.65] | 97.79 [96.50] |
| 4 | 98.58 [97.83] | 97.98 [97.83] | 97.77 [97.88] | 98.45 [97.40] | 98.32 [97.68] |
| 8 | 98.12 [96.53] | 98.50 [96.20] | 98.05 [97.33] | 97.88 [96.53] | 98.60 [96.50] |
| RNN_0 | 93.34 [95.80] | | | | |

(Số paper ở hàng N = 4 lấy từ Table 6; hàng N = 2, 8 đọc từ đồ thị Figure 8 nên chỉ gần đúng.)

**Table 6 — độ chính xác khi tập test bị mất `r` điểm mỗi nét, N = 4**

| r | M=2 | M=3 | M=4 | M=5 | M=6 | RNN_0 |
|---|---|---|---|---|---|---|
| 0% | 98.58 [97.83] | 97.98 [97.83] | 97.77 [97.88] | 98.45 [97.40] | 98.32 [97.68] | 93.34 [95.80] |
| 10% | 98.28 [97.63] | 97.71 [97.77] | 97.38 [97.14] | 98.19 [96.88] | 98.06 [97.60] | 91.51 [40.91] |
| 20% | 97.78 [96.74] | 97.37 [97.06] | 96.78 [96.68] | 97.91 [95.85] | 97.72 [97.06] | 87.53 [37.28] |
| 30% | 97.47 [95.99] | 97.00 [95.40] | 96.41 [95.17] | 97.45 [95.03] | 97.36 [95.77] | 80.91 [32.65] |

**Figure 9 — các model đã train, đánh giá trên tập test bị down-sample còn 8 điểm**

| # Seg (N) | M=2 | M=3 | M=4 | M=5 | M=6 |
|---|---|---|---|---|---|
| 2 | 88.34 [~58] | 88.74 [~57] | 90.19 [~52] | 90.61 [~58] | 89.85 [~54] |
| 4 | 90.84 [~86] | 91.15 [~86] | 91.21 [~85] | 91.76 [~86] | 91.23 [~87] |
| 8 | 90.98 [~36] | 90.99 [~30] | 89.43 [~30] | 89.57 [~32] | 89.79 [~36] |
| RNN_0 | 12.52 [<13.5] | | | | |

**Thời gian train (60 epoch)**

| Model | Thời gian (s) | Logsig-RNN / model | Paper |
|---|---|---|---|
| Logsig-RNN (N = 4, M = 4) | 8.6 | 100% | |
| RNN_D (dữ liệu thô gập thành 4 bước) | 8.3 | 103% | 30% |
| RNN_0 (dữ liệu thô, 231 bước) | 193.1 | 4% | 3% |

Nhận xét:

* Các kết luận của Appendix D.1 đều tái lập được: Logsig-RNN (97.3–98.6%) hơn hẳn `RNN_0`, gần như
  không suy giảm khi mất dữ liệu (mất ≤ 1.4 điểm % ở r = 30%), vẫn đạt ~90% khi dữ liệu test bị
  down-sample còn 8 điểm trong khi `RNN_0` rơi về mức đoán ngẫu nhiên, và chỉ tốn 4% thời gian train
  của `RNN_0` (paper: 3%).
* Khác paper: (i) Logsig-RNN của bản này cao hơn paper ~0.5–2 điểm %, `RNN_0` thấp hơn 2.5 điểm %;
  (ii) khi mất dữ liệu, `RNN_0` ở đây giảm dần (91.5 → 80.9%) chứ không sụp về ~33–41%. Ở đây dữ liệu
  thiếu được tạo bằng cách bỏ ngẫu nhiên các *điểm* (đúng câu chữ của paper); trong notebook của tác giả,
  hàm tạo dữ liệu thiếu cho mô hình trên dữ liệu thô lại xoá ngẫu nhiên từng *toạ độ* của dãy đã duỗi
  phẳng `(x₀, y₀, x₁, y₁, …)`, làm lệch cặp (x, y) — có thể là lý do baseline của paper sụp mạnh;
  (iii) trên dữ liệu 8 điểm, mọi N của bản này đều ~88–92% trong khi paper chỉ cao ở N = 4 (N = 2: ~55%,
  N = 8: ~33%) — paper không mô tả cách chia đoạn / chuẩn hoá cho nét chỉ còn 8 điểm nên chưa rõ nguyên
  nhân (ở đây dùng đúng cùng quy tắc chia đoạn và chuẩn hoá như lúc train);
  (iv) `RNN_D` không được định nghĩa trong paper, ở đây là "folded raw data" của notebook tác giả và
  train nhanh ngang Logsig-RNN (paper: Logsig-RNN bằng 30% thời gian của `RNN_D`).

### Figure 2, 4, 5, 6 — tính chất của (log-)signature

| Hình | Nội dung | Kết quả ở bản này | Paper |
|---|---|---|---|
| Figure 2 | Bất biến với tham số hoá thời gian (mẫu số 47 — chữ số 2; 3 cách tham số hoá) | chênh lệch signature / log-signature bậc 4 giữa các cách tham số hoá ≤ 7·10⁻¹⁶ | "share the same signature and log signature" |
| Figure 4 | Nét chữ số 9 dài 53 điểm (mẫu số 10) và bản bị bỏ ngẫu nhiên < 16 điểm | `results/figures/figure4_missing_points.png` | cùng mẫu (độ dài 53) |
| Figure 5 | Sai số tương đối tuyệt đối trung bình trên 100 lần bỏ điểm, bậc 3 | signature: lớn nhất 5.8%; log-signature: lớn nhất 3.9% | "no more than 6%"; log-signature ổn định hơn |
| Figure 6 | Boxplot các toạ độ signature / log-signature | `results/figures/figure6_boxplots.png` | |

### Section 5.2 — NTU RGB+D 120 (Table 3)

Dữ liệu: 114.480 file skeleton, còn 113.945 mẫu sau khi loại 535 mẫu thiếu skeleton theo danh sách
chính thức; X-Subject 63.026 train / 50.919 test, X-Setup 54.468 / 59.477 (đúng số của benchmark).
Mỗi ô là trung bình ± độ lệch chuẩn (trên 3 seed 0, 1, 2; chia cho 3) của độ chính xác test (%) ở cuối
60 epoch. Paper không mô tả cách chuẩn hoá skeleton NTU, nên bảng được chạy với cả hai kiểu chuẩn hoá
của code (xem [Đối chiếu với paper](#đối-chiếu-với-paper)): `max_abs` — cách paper mô tả cho Chalearn,
và `body_frame` — phép chuẩn hoá skeleton của chính benchmark NTU RGB+D. File gốc: `results/table3/`
(`max_abs`) và `results/table3_body_frame/` (`table3.json` có số liệu của từng seed).

| Phương pháp | X-Subject: paper | `max_abs` | `body_frame` | X-Setup: paper | `max_abs` | `body_frame` |
|---|---|---|---|---|---|---|
| Dynamic Skeleton [16] (paper trích) | 50.8 | – | – | 54.7 | – | – |
| ST LSTM [26] (paper trích) | 55.7 | – | – | 57.9 | – | – |
| FSNet [24] (paper trích) | 59.9 | – | – | 62.4 | – | – |
| TS Attention LSTM [27] (paper trích) | 61.2 | – | – | 63.3 | – | – |
| MT-CNN + RotClips [19] (paper trích) | 62.2 | – | – | 61.8 | – | – |
| Pose Evolution Map [28] (paper trích) | 64.6 | – | – | 66.9 | – | – |
| LSTM (baseline) | 61.6 | 64.38 ± 0.03 | 63.09 ± 0.20 | 58.5 | 65.82 ± 0.15 | 65.22 ± 0.33 |
| PT + LSTM | 62.0 | 64.58 ± 0.15 | 63.97 ± 0.83 | 60.5 | 66.07 ± 0.26 | 65.53 ± 0.35 |
| **PT + Logsig + LSTM** | 65.7 | 65.60 ± 0.27 | **66.47 ± 0.25** | 64.5 | 66.59 ± 0.26 | **68.38 ± 0.12** |

Mức cải thiện trung bình của model chính PT + Logsig + LSTM (điểm %, X-Subject / X-Setup):

| So với | paper | `max_abs` | `body_frame` |
|---|---|---|---|
| PT + LSTM (tức là thêm Log-Signature Layer) | +3.7 / +4.0 | +1.0 / +0.5 | +2.5 / +2.9 |
| LSTM (baseline) | +4.1 / +6.0 | +1.2 / +0.8 | +3.4 / +3.2 |

Thời gian train 60 epoch trên Tesla T4 (phút, trung bình 3 seed, X-Subject / X-Setup):

| Phương pháp | `max_abs` | `body_frame` |
|---|---|---|
| LSTM (baseline) | 6.3 / 5.6 | 6.3 / 5.6 |
| PT + LSTM | 8.0 / 7.1 | 7.9 / 7.0 |
| PT + Logsig + LSTM | 13.8 / 12.1 | 13.5 / 11.9 |

Nhận xét:

* **Model chính đạt hoặc vượt số của paper với cả hai kiểu chuẩn hoá.** Với `max_abs` nó khớp paper
  trên X-Subject (65.60 ± 0.27 so với 65.7) và cao hơn 2.1 điểm % trên X-Setup (66.59 so với 64.5);
  với `body_frame` nó cao hơn paper 0.8 điểm % trên X-Subject (66.47) và 3.9 điểm % trên X-Setup (68.38).
* **Model chính đứng đầu ở cả 4 cột và hơn cả hai baseline ở từng seed một**, đúng kết luận của paper.
  So với PT + LSTM, mức hơn theo từng seed là +0.8…+1.1 / +0.4…+0.7 điểm % với `max_abs` và
  +1.9…+3.6 / +2.5…+3.1 với `body_frame`, trong khi độ lệch giữa các seed của một ô chỉ 0.03–0.83.
* **Thứ tự LSTM < PT + LSTM của paper không khẳng định được:** hai baseline chỉ cách nhau 0.2–0.9 điểm %,
  cùng cỡ với độ lệch giữa các seed (riêng PT + LSTM với `body_frame` trên X-Subject dao động ± 0.83).
* **Hai baseline ở đây mạnh hơn paper rõ rệt** (X-Subject 63.1–64.6 so với 61.6–62.0; X-Setup 65.2–66.1
  so với 58.5–60.5), nên mức cải thiện nhờ Log-Signature Layer nhỏ hơn paper: +1.0 / +0.5 điểm % với
  `max_abs` và +2.5 / +2.9 với `body_frame`, so với +3.7 / +4.0 của paper. Paper không mô tả tiền xử lý
  NTU cũng như kiến trúc hai baseline, nên khác biệt ở baseline nhiều khả năng đến từ đó (xem mục
  [Đối chiếu với paper](#đối-chiếu-với-paper)).
* **Ảnh hưởng của kiểu chuẩn hoá** (`body_frame` trừ `max_abs`, X-Subject / X-Setup): PT + Logsig + LSTM
  +0.9 / +1.8; PT + LSTM −0.6 / −0.5; LSTM −1.3 / −0.6. `body_frame` có lợi cho model có Log-Signature
  Layer và hơi bất lợi cho hai baseline. Rõ nhất là +1.8 của model chính trên X-Setup và −1.3 của LSTM
  trên X-Subject; các chênh lệch còn lại chỉ cỡ một đến hai lần độ lệch giữa các seed.
* Mọi model đều overfit mạnh (độ chính xác train 91.6–96.2%). Trong bản cài đặt này PT + Logsig + LSTM
  train chậm hơn LSTM khoảng 2.1–2.2 lần: phần tính log-signature bậc 2 của đường 40 chiều (820 toạ độ ×
  32 đoạn) bằng PyTorch thuần chiếm phần lớn thời gian.
* Seed 0 và hai seed 1, 2 được train ở hai phiên Colab khác nhau (dữ liệu được tải và tiền xử lý lại
  bằng cùng code); log của seed 0 là `log_seed0.txt`, của hai seed còn lại là `log.txt`.

Lệnh đã dùng cho bảng `body_frame` (bảng `max_abs` dùng `data/ntu120_max_abs` và `--out outputs/table3`):

```bash
python scripts/prepare_data.py ntu120 --raw-dir data/ntu120_raw --out data/ntu120 \
    --normalize max_abs body_frame --ignore-file <file danh sách>      # -> data/ntu120_max_abs, data/ntu120_body_frame
python scripts/reproduce.py table3 --out outputs/table3_body_frame \
    --set common.dataset.path=data/ntu120_body_frame "common.train.seeds=[0,1,2]"
```

### Section 5.3 — Chalearn 2013 (Table 4, 5)

**Tóm tắt.** Hai bảng được chạy với ba cách chọn tập test. Cách chính là cách chia chính thức của bộ dữ
liệu phát hành năm 2013: train trên tập train, test trên tập validation. Ở cách này model chính
(PT-Logsig-RNN có augmentation) đạt 78.02 ± 0.27 so với 93.27 của paper, và khi đủ frame không model
nào đạt độ chính xác của paper. Lý do khả dĩ nhất: paper dùng bản phát hành năm 2014 của bộ dữ liệu, có
cách chia train / validation khác và không còn tải được (xem
[Dữ liệu của paper](#dữ-liệu-của-paper-nhiều-khả-năng-là-bản-phát-hành-năm-2014)). Kết luận của Table 5
— log-signature bậc 2 bền với thiếu frame hơn hẳn RNN_0 — lặp lại ở cả ba cách; lợi thế về độ chính xác
của PT-Logsig-RNN khi đủ frame (Table 4) thì chỉ lặp lại rõ khi người trong tập test cũng có trong tập
train.

#### Ba cách chọn tập test

Paper không tả cách chia dữ liệu. Section 5.3 chỉ cho biết model được đánh giá trên "the validation set"
của cuộc thi, và code của tác giả train trên `cha_train.npy` rồi `model.evaluate` trên `cha_val.npy` (hai
file đã xử lý này không được công bố). Dữ liệu dùng ở đây là bản phát hành năm 2013: các file
`Sample*_data.mat` của tập train và tập validation lấy từ Kaggle, cộng với file nhãn của tập validation
mà ban tổ chức phát hành riêng (mục [Dữ liệu](#dữ-liệu)).

| Cách chọn | Train | Test | Người trong tập test |
|---|---|---|---|
| **chính thức** (`official`) | cả tập train: 393 phiên ghi, 7661 cử chỉ | tập validation: 287 phiên, 3362 cử chỉ | khác với tập train, theo mô tả "user independent" của ban tổ chức |
| `last` | 262 phiên đầu của tập train (5100 cử chỉ) | 131 phiên cuối của tập train (2561 cử chỉ) | hầu hết **không có** trong phần train |
| `interleaved` | 262 phiên của tập train (5128 cử chỉ) | cứ ba phiên giữ lại một: 131 phiên (2533 cử chỉ) | **cùng những người** với phần train, ở phiên ghi khác |

Hai cách sau (tuỳ chọn `--holdout-mode` của `prepare_data.py`) được chạy trước khi tìm ra file nhãn của
tập validation; chúng được giữ lại vì cho thấy kết quả phụ thuộc vào việc người trong tập test có trong
tập train hay không. Về dữ liệu:

* Tập train có 7754 nhãn, trong đó 7661 cử chỉ dùng được (93 cử chỉ còn lại hầu như không có frame nào
  có skeleton). Tập validation có 3362 nhãn — đúng số mà ban tổ chức công bố — và cả 3362 cử chỉ đều
  dùng được; không nhãn nào nằm ngoài bản ghi.
* Nhãn của tập validation khớp thời gian với luồng skeleton: tốc độ cử động của hai bàn tay bên trong
  nhãn gấp 1.66 lần bên ngoài, và tỉ số này lớn nhất đúng khi không dịch nhãn, giảm đều khi dịch nhãn về
  hai phía (`chalearn_label_alignment.py`).
* Các phiên ghi của tập train được đánh số lần lượt theo từng người (khoảng 20 phiên liên tiếp mỗi
  người), nên `last` và `interleaved` đo hai việc khác nhau; bằng chứng ở mục
  [Vì sao kết quả phụ thuộc vào cách chọn tập test](#vì-sao-kết-quả-phụ-thuộc-vào-cách-chọn-tập-test).

#### Dữ liệu của paper nhiều khả năng là bản phát hành năm 2014

* Bài báo năm 2023 của nhóm tác giả — Cheng, Shi, Li, Li, Ni, Jin, Zhang, *Skeleton-Based Gesture
  Recognition With Learnable Paths and Signature Features*, IEEE TMM
  ([bản tác giả](https://discovery.ucl.ac.uk/id/eprint/10178174/)), có chung tác giả với paper này và với
  [22] và so sánh trực tiếp với [22] trong cùng một bảng — ghi rằng bộ "ChaLearn 2013" họ dùng được chia
  thành ba tập train / validation / test "containing 6850, 3454 and 3579 samples respectively".
* Đó là số mẫu của bộ Montalbano bản phát hành cho cuộc thi ChaLearn LAP 2014: theo bài báo AUTSL
  ([arXiv:2008.00932](https://arxiv.org/abs/2008.00932), mục 5.3), bản đó gồm 940 chuỗi video với 6850 /
  3454 / 3579 mẫu train / validation / test.
* Bản phát hành năm 2013 thì gồm 393 / 287 / 276 chuỗi với 7754 / 3362 / 2742 cử chỉ (trang dữ liệu của
  ban tổ chức; đếm lại ở đây được đúng 7754 và 3362).
* Vậy tập validation của nhóm tác giả có 3454 mẫu, không thể là tập validation của bản 2013. Paper này
  (năm 2019) không ghi số mẫu, nên việc nó dùng cùng bộ dữ liệu với bài năm 2023 là **suy luận** (cùng
  nhóm, cùng độ dài clip 39 frame), chưa được kiểm chứng.
* Bản 2014 ("Montalbano V2") chỉ có trên trang
  [ChaLearn LAP](https://chalearnlap.cvc.uab.cat/dataset/13/description/) và cần tài khoản. Ngày
  29/11/2026 trang này đã ngừng nhận đăng ký, trang mới `lap.chalearn.eu` chưa liệt kê bộ dữ liệu nào
  (khi chưa đăng nhập), và không tìm thấy bản sao công khai nào khác. Muốn chạy đúng dữ liệu của paper
  thì phải xin bản này từ ban tổ chức.
* Chưa biết bản 2014 phân người thực hiện vào ba tập như thế nào. Các phép đo ở cuối mục cho thấy đây là
  điều quyết định độ chính xác: 72–78% (chính thức) hoặc 52–58% (`last`) khi người trong tập test chưa có
  trong tập train, 85–89% khi đã có (`interleaved`).

#### Kết quả

Mỗi ô là trung bình ± độ lệch chuẩn (trên 3 seed 0, 1, 2; chia cho 3) của độ chính xác test (%) ở cuối
500 epoch. File gốc: `results/table4_official/`, `results/table5_official/` (chính thức),
`results/table4/`, `results/table5/` (`last`) và `results/table4_interleaved/`,
`results/table5_interleaved/` (file `.json` có số liệu của từng seed).

**Table 4**

| Phương pháp | Data aug. | Paper | chính thức | `last` | `interleaved` |
|---|---|---|---|---|---|
| Deep LSTM [39] (paper trích) | – | 87.10 | – | – | – |
| Two-stream LSTM [41] (paper trích) | có | 91.70 | – | – | – |
| ST-LSTM + Trust Gate [25] (paper trích) | có | 92.00 | – | – | – |
| 3s_net_TTM [22] (paper trích) | có | 92.08 | – | – | – |
| RNN_0 | không | 90.92 | 72.43 ± 0.57 | 51.84 ± 1.48 | 85.27 ± 0.50 |
| RNN_0 (+ data augmentation) | có | 91.18 | 77.22 ± 0.30 | 56.46 ± 0.66 | 87.04 ± 0.41 |
| PT-Logsig-RNN | không | 92.21 | 72.26 ± 1.38 | 54.60 ± 2.24 | 86.30 ± 0.43 |
| **PT-Logsig-RNN (+ data augmentation)** | có | 93.27 | **78.02 ± 0.27** | **57.93 ± 1.54** | **89.00 ± 0.37** |

**Table 5** — `r`% số frame của mỗi mẫu test bị đặt về 0 (mỗi model được đánh giá trên 5 lần chọn frame
ngẫu nhiên), N = 4, model train không augmentation. Cột M = 4 của paper (70.71 / 69.11 / 67.89 / 63.24 /
41.07) chưa có số ở đây, xem nhận xét.

Cách chia chính thức:

| r | M = 2 | M = 3 | RNN_0 |
|---|---|---|---|
| 0% | 72.26 ± 1.38 [92.21] | 74.42 ± 0.17 [89.66] | 72.43 ± 0.57 [90.92] |
| 10% | 71.51 ± 1.37 [91.32] | 72.79 ± 0.32 [88.58] | 72.09 ± 0.74 [81.77] |
| 20% | 70.09 ± 1.84 [90.33] | 70.57 ± 0.80 [86.60] | 68.73 ± 0.82 [68.22] |
| 30% | 67.68 ± 1.69 [87.68] | 66.87 ± 0.84 [81.74] | 62.71 ± 0.47 [50.35] |
| 50% | 56.46 ± 0.62 [74.40] | 54.41 ± 1.53 [57.13] | 41.36 ± 0.43 [21.78] |

Cách tách `interleaved`:

| r | M = 2 | M = 3 | RNN_0 |
|---|---|---|---|
| 0% | 86.30 ± 0.43 [92.21] | 85.72 ± 0.63 [89.66] | 85.27 ± 0.50 [90.92] |
| 10% | 84.70 ± 0.49 [91.32] | 83.38 ± 0.57 [88.58] | 82.71 ± 0.24 [81.77] |
| 20% | 82.32 ± 0.96 [90.33] | 79.95 ± 0.64 [86.60] | 78.00 ± 0.24 [68.22] |
| 30% | 78.97 ± 1.35 [87.68] | 74.80 ± 0.72 [81.74] | 70.29 ± 0.89 [50.35] |
| 50% | 64.74 ± 2.73 [74.40] | 58.87 ± 1.02 [57.13] | 48.72 ± 1.32 [21.78] |

Cách tách `last`:

| r | M = 2 | M = 3 | RNN_0 |
|---|---|---|---|
| 0% | 54.60 ± 2.24 [92.21] | 55.53 ± 2.43 [89.66] | 51.84 ± 1.48 [90.92] |
| 10% | 53.71 ± 2.04 [91.32] | 52.84 ± 2.27 [88.58] | 50.34 ± 1.42 [81.77] |
| 20% | 52.68 ± 1.98 [90.33] | 49.79 ± 2.93 [86.60] | 47.99 ± 1.04 [68.22] |
| 30% | 50.24 ± 2.26 [87.68] | 44.84 ± 3.50 [81.74] | 44.08 ± 0.63 [50.35] |
| 50% | 41.92 ± 2.84 [74.40] | 32.08 ± 4.78 [57.13] | 33.82 ± 0.41 [21.78] |

Nhận xét:

* **Khi đủ frame, không model nào đạt độ chính xác của paper.** Ở cách chia chính thức các model của
  Table 4 thấp hơn paper 14.0–20.0 điểm %, ở `last` 34.7–39.1, ở `interleaved` 4.1–5.9. Hai mục cuối của
  phần này bàn về nguyên nhân. (Trong Table 5, RNN_0 ở đây chịu thiếu frame tốt hơn RNN_0 của paper, nên
  vài ô ở `r` lớn — hầu hết là của RNN_0 — cao hơn số của paper.)
* **Cách chia chính thức, Table 4: model chính đứng đầu bảng, nhưng lợi thế nhỏ và chỉ có khi dùng
  augmentation.** PT-Logsig-RNN có augmentation hơn RNN_0 có augmentation ở cả ba seed (+0.9, +0.8, +0.8
  điểm %; paper: +2.1). Không augmentation thì hai model ngang nhau (72.26 ± 1.38 và 72.43 ± 0.57; hiệu
  theo từng seed +1.9, −0.1, −2.3; paper: +1.3). Augmentation giúp cả hai model nhiều hơn hẳn trong paper:
  +4.8 cho RNN_0 và +5.8 cho PT-Logsig-RNN (paper: +0.3 và +1.1).
* **Cách chia chính thức, Table 5: log-signature bền với thiếu frame hơn hẳn RNN_0**, đúng kết luận của
  paper. Hiệu M = 2 − RNN_0 theo `r`: −0.2, −0.6, +1.4, +5.0, +15.1 điểm % (paper: +1.3, +9.6, +22.1,
  +37.3, +52.6); từ `r` = 30% trở lên M = 2 hơn RNN_0 ở mọi seed. M = 3 hơn RNN_0 ở mọi `r` và mọi seed
  (+2.0, +0.7, +1.8, +4.2, +13.1). Từ `r` = 0 đến 50%, M = 2 mất 15.8 điểm % (paper: 17.8), M = 3 mất 20.0
  (paper: 32.5), RNN_0 mất 31.1 (paper: 69.1). Khác paper ở thứ tự khi đủ frame: paper có M = 2 > RNN_0 >
  M = 3, ở đây M = 3 (74.42 ± 0.17) nhỉnh hơn M = 2 (72.26 ± 1.38; hiệu M = 2 − M = 3 theo từng seed −0.1,
  −2.9, −3.5) và RNN_0. M = 2 chỉ hơn M = 3 ở cả ba seed tại `r` = 50% (+0.9, +3.4, +1.8).
* **Với `interleaved`, các kết luận của Table 4 lặp lại ở từng seed một.** PT-Logsig-RNN hơn RNN_0
  +0.9…+1.1 điểm % khi không augmentation (paper: +1.3) và +1.5…+2.7 khi có (paper: +2.1). Augmentation
  giúp cả hai model: trung bình +1.8 cho RNN_0 và +2.7 cho PT-Logsig-RNN (paper: +0.3 và +1.1). Model
  chính có augmentation đứng đầu bảng. Khác paper ở một chỗ: trong paper, PT-Logsig-RNN không
  augmentation (92.21) vẫn hơn RNN_0 có augmentation (91.18); ở đây hai ô này ngang nhau (86.30 ± 0.43 và
  87.04 ± 0.41, hiệu theo từng seed −1.9, +0.1, −0.5).
* **Với `interleaved`, kết luận của Table 5 cũng lặp lại:** M = 2 > M = 3 > RNN_0 ở mọi `r` và mọi seed,
  và khoảng cách M = 2 − RNN_0 tăng theo `r`: +1.0, +2.0, +4.3, +8.7, +16.0 điểm % (paper: +1.3, +9.6,
  +22.1, +37.3, +52.6). Hiệu ứng nhỏ hơn paper nhiều vì RNN_0 ở đây chịu thiếu frame tốt hơn hẳn RNN_0
  của paper (48.72% so với 21.78% ở `r` = 50%; paper không mô tả kiến trúc RNN_0). Từ `r` = 0 đến 50%,
  M = 2 mất 21.6 điểm % (paper: 17.8) và M = 3 mất 26.9 (paper: 32.5).
* **Với `last`, chênh lệch giữa các model ở `r` = 0 nằm trong độ lệch giữa các seed:** PT-Logsig-RNN −
  RNN_0 = +3.7, +6.8, −2.2 theo từng seed khi không augmentation và −0.1, +2.2, +2.3 khi có. Augmentation
  thì giúp rõ (RNN_0: +3.5…+5.5). Tính bền với thiếu frame của M = 2 vẫn thấy được: từ `r` = 20% trở lên
  M = 2 hơn RNN_0 ở mọi seed (trung bình +4.7 ở 20% và +8.1 ở 50%). M = 3 thì không: ở `r` = 50% nó thấp
  hơn RNN_0 (32.08 so với 33.82).
* **M = 4 chưa có số.** Log-signature bậc 4 của đường 31 chiều có 241056 toạ độ mỗi đoạn, model có 124
  triệu tham số và mỗi epoch mất khoảng 75 giây trên T4 với 5100 cử chỉ train, tức khoảng 10.5 giờ cho 500
  epoch của một seed (ước tính 16–17 giờ với 7661 cử chỉ của cách chia chính thức). Lượt chạy thử (seed 0,
  `last`) được dừng ở epoch 175, khi độ chính xác train mới 51.9% và test 35.7% (ở epoch 150); log:
  `results/table5_M4/log_partial.txt`. Muốn chạy cột này thì bỏ `suite.M4=null` trong lệnh ở cuối mục.
* **Thời gian train 500 epoch trên Tesla T4** (phút, một seed; RNN_0 / RNN_0 có augmentation /
  PT-Logsig-RNN với M = 2 / có augmentation / M = 3): 1.0 / 4.2 / 3.3 / 6.9 / 17.5 với khoảng 5100 cử chỉ
  train (`last`, `interleaved`) và 1.6 / 6.6 / 5.0 / 10.9 / 27.8 với 7661 cử chỉ (chính thức). Số tham số:
  RNN_0 197140, M = 2 358946, M = 3 5457826.

#### Vì sao kết quả phụ thuộc vào cách chọn tập test

Ở cả ba cách, model nào cũng đạt 97–100% trên tập train. Khoảng cách giữa các cách vì vậy không phải lỗi
train mà là khoảng cách về khả năng khái quát: sang phiên ghi khác của người đã gặp (`interleaved`) hay
sang **người chưa gặp** (`last`, chính thức). Các kiểm tra dưới đây dùng script trong
`scripts/diagnostics/` (hướng dẫn chạy ở đầu mỗi file), log nằm trong `results/chalearn_checks/`. Phần
có train dùng RNN_0, 40 epoch, một seed, trên CPU; cùng một phép thử chạy hai lần với số luồng CPU khác
nhau cho 49.6% và 51.5%, nên chênh lệch 1–2 điểm % giữa các dòng là nhiễu.

* **Các phiên ghi được đánh số theo từng người.** Lấy "số đo cơ thể" của một phiên là độ dài trung vị
  của 9 đoạn xương thân trên. Hai phiên của cùng một người lệch nhau vài mm: khoảng cách từ một phiên
  train tới phiên train gần nó nhất có trung vị 0.21 cm và dưới 0.35 cm ở 76% số phiên, trong khi hai
  phiên bất kỳ cách nhau 2.17 cm (trung vị). Số đo đổi đột ngột chủ yếu ở các mốc cách nhau 20 phiên
  (phiên số 21, 41, 61, 81, 101, 141, 161, 221, 241, …). Tỉ lệ phiên test có một phiên train cách dưới
  0.35 cm: 74% với `interleaved` (bằng mức "cùng người" ở trên), 3% với `last`, và 1% với tập validation.
  Con số cuối phù hợp với mô tả "user independent" của ban tổ chức, nhưng không phải bằng chứng chắc
  chắn: các phiên validation được ghi ở xa camera hơn (trung bình theo từng nhóm khoảng 45 phiên: 2.0–2.9
  m, so với 1.7–2.1 m của tập train), và chiều dài xương do Kinect ước lượng có thể lệch theo khoảng
  cách. (`chalearn_sessions.py`, `chalearn_body_signatures.py`)
* **Đổi cách chọn phiên test thì độ chính xác đổi theo** (`chalearn_split_checks.py`,
  `chalearn_learning_curve.py`, `chalearn_validation_checks.py`):

  | Train → test (RNN_0, 40 epoch) | Độ chính xác test |
  |---|---|
  | 2/3 số phiên train ở đầu → 1/3 ở cuối (`last`) | 49.6% |
  | 2/3 số phiên train ở cuối → 1/3 ở **đầu** | 74.3% |
  | cứ ba phiên train giữ lại một (`interleaved`) | 81.0% |
  | ngẫu nhiên 1/3 số cử chỉ của tập train (cử chỉ của một phiên có ở cả hai phía) | 80.2% |
  | cả tập train → tập validation (chính thức) | 69.8% |
  | chỉ 262 phiên train ở đầu → tập validation | 63.9% |
  | cả tập train + một nửa số phiên validation → nửa còn lại của tập validation | 84.0% |

  Khi người trong tập test đã có trong tập train thì giữ lại nguyên phiên hay từng cử chỉ lẻ không khác
  gì (81.0% và 80.2%). "Người lạ" thì không cho một con số duy nhất: 50%, 74% hay 70% tuỳ nhóm người bị
  giữ lại. Dòng cuối là phép thử trực tiếp trên tập validation: trên cùng 1696 cử chỉ test đó, model chỉ
  train bằng tập train đạt 69.1%; thêm các phiên validation còn lại vào tập train thì đạt 84.0%. Tức
  khoảng 15 điểm % của cách chia chính thức mất đi vì tập train không chứa người (và điều kiện ghi hình)
  của tập validation.
* **Thêm người vào tập train có ích nhưng chậm.** Train trên 33 / 66 / 131 / 197 / 262 phiên đầu và test
  trên 1/3 số phiên train ở cuối: 33.7 / 40.3 / 48.1 / 47.6 / 51.5%. Với tập validation: 262 phiên đầu cho
  63.9%, cả 393 phiên cho 69.8%.
* **Không phải do vài phiên hỏng.** Độ chính xác theo từng phiên test của `last` trải từ 5% đến 85%, tứ
  phân vị 35 / 50 / 65%; 13 trên 131 phiên dưới 25%. Với tập validation: từ 30% đến 100%, tứ phân vị
  60 / 70 / 80%, không phiên nào dưới 25%. Tay thuận là một phần của khác biệt giữa người với người: ở
  `last`, 27 phiên mà tay trái cử động nhiều hơn chỉ đạt 33.2%, 104 phiên còn lại 53.7%; lật trái–phải
  mọi clip test thì độ chính xác rơi về 6.2% (`last`) và 11.1% (validation). (`chalearn_per_session.py`,
  `chalearn_validation_checks.py`)
* **Không phải do cách chuẩn hoá skeleton.** Bốn biến thể — chỉ dùng 12 khớp thân trên; thêm gốc toạ độ
  ở hông và đơn vị là chiều dài cột sống; thêm lật trái–phải các clip mà tay trái cử động nhiều hơn; hoặc
  20 khớp với gốc ở hông — cho 55.6 / 52.7 / 58.8 / 50.4% trên `last` (cách chuẩn hoá của project: 49.6%)
  và 73.8 / 74.3 / 76.4 / 70.0% trên tập validation (project: 69.8%). (`chalearn_normalisation_checks.py`)
* **Không phải do nhãn.** Nhãn của tập train thô hơn nhãn của tập validation: ở 204 trên 393 phiên train,
  nhãn giống các ô thời gian chia đều hơn là ranh giới cử chỉ (3643 trên 7754 nhãn dài đúng 40, 60 hoặc 80
  frame, 53.7% số nhãn bắt đầu ngay sau nhãn trước), còn ở tập validation chỉ 741 trên 3362 nhãn có độ
  dài như vậy. Nhưng chỉ train trên 175 phiên có nhãn chính xác thì kém đi chứ không khá lên (58.1% trên
  tập validation, so với 62.1% khi chỉ train trên các phiên có nhãn dạng ô và 69.8% khi dùng tất cả). Cắt
  lại các cử chỉ validation với nhãn dịch đi −12 … +12 frame hoặc nới rộng / thu hẹp hai đầu cũng không
  giúp: tốt nhất là 70.9% (dịch +4 frame) so với 69.8% của nhãn gốc. (`chalearn_labels.py`,
  `chalearn_split_checks.py`, `chalearn_validation_checks.py`, `chalearn_label_shift_check.py`)
* **Không phải do cách đọc đầu ra của RNN_0.** Paper không mô tả RNN_0; ở đây lớp Dense nhận cả dãy đầu
  ra của LSTM (39 × 128 giá trị), như PT-Logsig-RNN. Cho lớp Dense nhận đầu ra ở bước cuối, hoặc trung
  bình theo thời gian, hoặc dùng LSTM hai lớp 256 nơ-ron: 64.3 / 69.2 / 75.5% trên tập validation (RNN_0:
  69.8%). Các biến thể này chưa hội tụ sau 40 epoch (độ chính xác train 77–88%) và dao động vài điểm %
  giữa các lần chạy. (`chalearn_readout_check.py`)

#### Vì sao thấp hơn paper

Khả dĩ nhất là khác dữ liệu, như đã nêu ở trên: nhóm tác giả dùng bản phát hành năm 2014, với cách chia
train / validation khác bản 2013. Những gì đo được ở đây khớp với cách giải thích đó nhưng chưa chứng
minh được nó:

* Khi người trong tập test có trong tập train (`interleaved`), các model đạt 85.27–89.00%, thấp hơn paper
  4.1–5.9 điểm %. Khi không có (chính thức), chúng đạt 72.26–78.02%, thấp hơn paper 14.0–20.0 điểm %.
* Trong bảng so sánh của [22], các phương pháp không dùng mạng sâu (HiVideoDarwin 74.9, VideoDarwin 75.3,
  D-LSDA 76.8) ở cùng mức với kết quả chính thức ở đây, còn các phương pháp deep learning ở mức 91–92%;
  không rõ mỗi bài dùng bản dữ liệu và cách chia nào.
* Những khác biệt khác với paper vẫn còn: dữ liệu đã xử lý của tác giả có 19 khớp (bảng
  "Chỗ notebook của tác giả khác paper"), và paper không mô tả kiến trúc RNN_0 (xem
  [Đối chiếu với paper](#đối-chiếu-với-paper)).

Lệnh đã dùng (trên máy chạy thí nghiệm, tên file mặc định `chalearn2013_39f.npz` là bản `last`):

```bash
python scripts/colab/fetch_chalearn2013.py --splits train val val_labels --out data/chalearn2013_raw
python scripts/prepare_data.py chalearn2013 --train-dir data/chalearn2013_raw/train \
    --val-dir data/chalearn2013_raw/val --val-labels data/chalearn2013_raw/val_labels \
    --out data/chalearn2013/chalearn2013_39f_official.npz
python scripts/prepare_data.py chalearn2013 --train-dir data/chalearn2013_raw/train --holdout-fraction 0.3333 \
    --holdout-mode last --out data/chalearn2013/chalearn2013_39f.npz
python scripts/prepare_data.py chalearn2013 --train-dir data/chalearn2013_raw/train --holdout-fraction 0.3333 \
    --holdout-mode interleaved --out data/chalearn2013/chalearn2013_39f_interleaved.npz

python scripts/reproduce.py table4 --out outputs/table4_official \
    --set common.dataset.path=data/chalearn2013/chalearn2013_39f_official.npz
python scripts/reproduce.py table5 --out outputs/table5_official \
    --set suite.M4=null common.dataset.path=data/chalearn2013/chalearn2013_39f_official.npz
python scripts/reproduce.py table4                                    # last
python scripts/reproduce.py table5 --set suite.M4=null
python scripts/reproduce.py table4 --out outputs/table4_interleaved \
    --set common.dataset.path=data/chalearn2013/chalearn2013_39f_interleaved.npz
python scripts/reproduce.py table5 --out outputs/table5_interleaved \
    --set suite.M4=null common.dataset.path=data/chalearn2013/chalearn2013_39f_interleaved.npz
```

## Kiểm thử

```bash
python -m unittest discover -s tests        # hoặc: pytest
```

93 test, gồm:

* `test_signature.py` — đồng nhất thức Chen, công thức BCH đến bậc 4, diện tích Lévy, `exp(log S) = S`,
  khai triển lại theo cơ sở Lyndon, bất biến tham số hoá, `gradcheck`, và đối chiếu trực tiếp với
  `iisignature.sig` / `iisignature.logsig` (tự bỏ qua nếu không cài; trên Colab **đã chạy và khớp** cho
  d ∈ {2, 3, 4}, M ∈ {2, 3, 4});
* `test_layers_models.py` — Log-Signature Layer so với tính từng đoạn, Remark 3.1, bảng shape Table 7,
  kiến trúc Chalearn (Appendix D.3), tính tuyến tính của Embedding, gradient đi xuyên qua layer;
* `test_data.py` — Milstein so với nghiệm tường minh của SDE (cả Stratonovich lẫn Itô), 3 kiểu đầu vào,
  parser pen-digit / Chalearn `.mat` / NTU `.skeleton`, nhãn của tập validation Chalearn đọc từ file
  rời, hai cách tách tập test từ tập train của Chalearn, giải nén `.Z`, augmentation, zero-frame;
* `test_pipeline.py` — chạy thử toàn bộ các bảng với bài toán thu nhỏ (kể cả tắt một cột của bảng bằng
  `--set suite.<tên>=null`); kiểm tra config đúng số liệu paper;
* `test_colab_scripts.py` — bộ kiểm tra Google Drive (tải được / hết hạn mức / trang lạ), bước tải NTU
  (file bị từ chối được xin lại, phần đã tải không bị tải lần hai), bước lấy file skeleton Chalearn ra
  khỏi các file nén lồng nhau, bước giải nén file nhãn của tập validation (chỉ nhận các file
  `SampleXXXXX.txt`), chuỗi lệnh `&&` trên VM, gói kết quả cho `push-runs` và việc cắt / ghép file lớn
  khi `upload`; đều dùng dữ liệu giả, không cần mạng;
* `test_diagnostics.py` — các script trong `scripts/diagnostics/` chạy trọn vẹn trên dữ liệu giả lập
  đúng định dạng `.mat` và file nhãn của Chalearn.

Ngoài ra code đã được một lượt rà soát độc lập đối chiếu từng mục với paper (toán, layer, Table 7,
Appendix D.3, bộ mô phỏng SDE); các điểm lệch còn lại đều được liệt kê ở mục
[Đối chiếu với paper](#đối-chiếu-với-paper).


