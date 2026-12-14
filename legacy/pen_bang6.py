# -*- coding: utf-8 -*-
"""Tái lập Bảng 6 của bài báo (PenDigits) bằng ĐÚNG các hàm của tác giả, không sửa mã:
GetSeqPenandCalLogSig (đặc trưng), Model.BuildModelKerasMn (BiLSTM 256, 60 epoch, lô 200, Adam 1e-3),
GetSeqPenDel (bỏ ngẫu nhiên một tỷ lệ điểm của tập kiểm tra rồi tính lại log-signature).

Cách dùng (thư mục làm việc: learn_sde/Pen-digit_learning, môi trường Python 3.7 + Keras 2.2.4):
    python pen_bang6.py <N số đoạn> <tệp kết quả .json> <các bậc, ví dụ 2,3,4,5,6> [seed]

Notebook Pen-digit_example của tác giả chỉ huấn luyện rồi in độ chính xác trên dữ liệu đủ; phần "bỏ điểm"
của Bảng 6 không có trong notebook, nên script này gọi hàm GetSeqPenDel có sẵn trong GetSeqMnistData.py và đánh
giá mô hình đã lưu (tệp .h5 do BuildModelKerasMn ghi ra) — đúng mô tả của Phụ lục D.1.
"""
import sys
import json
import time
import random
import numpy as np

N, out_path = int(sys.argv[1]), sys.argv[2]
degs = [int(x) for x in sys.argv[3].split(",")]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
np.random.seed(seed)
random.seed(seed)
import tensorflow as tf
tf.set_random_seed(seed)
from LSTM_Learning_Lib import Model
from GetSeqMnistData import GetSeqPenandCalLogSig, GetSeqPenDel
from keras.models import load_model

res = {"N": N, "seed": seed, "bac": {}}
for deg in degs:
    t0 = time.time()
    X, Y = GetSeqPenandCalLogSig(deg, N, 'pendigits-orig.tra.txt')
    Xt, Yt = GetSeqPenandCalLogSig(deg, N, 'pendigits-orig.tes.txt')
    t_feat = time.time() - t0
    n_input = X.shape[2]
    m = Model(0.001, 60, 200, n_input, N, deg, X, Y, Xt, Yt)
    r = m.BuildModelKerasMn()
    model = load_model('model_%d_segments_%d.h5' % (N, n_input))
    row = {"acc_0": float(r['Accuracy']), "giay_huan_luyen": float(r['Time']), "giay_dac_trung": t_feat,
           "n_input": int(n_input), "n_train": int(len(Y)), "n_test": int(len(Yt))}
    for rate in (0.1, 0.2, 0.3):
        accs = []
        for rep in range(3):                              # GetSeqPenDel không đặt seed: lặp 3 lần
            try:
                Xd, Yd = GetSeqPenDel(deg, N, rate, 'pendigits-orig.tes.txt')
                accs.append(float(model.evaluate(Xd, Yd, verbose=0)[1]))
            except Exception as exc:
                accs.append("LOI: %r" % (exc,))
        row["acc_%d" % int(round(rate * 100))] = accs
    res["bac"][str(deg)] = row
    print("KET QUA N=%d bac=%d: %s" % (N, deg, json.dumps(row)))
    sys.stdout.flush()
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
print("XONG pen_bang6 N=%d" % N)
