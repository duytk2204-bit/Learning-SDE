# -*- coding: utf-8 -*-
"""Mô hình đối chứng RNN_0 của Bảng 6 (PenDigits): chuỗi tọa độ thô, đệm 0 tới độ dài lớn nhất.

Phần chuẩn bị dữ liệu bên dưới chép NGUYÊN VĂN nhánh `deg_of_sig == 1` trong ô [4] của notebook
Pen-digit_example (tác giả); mô hình và huấn luyện dùng Model.BuildModelKerasMn của tác giả.
Sau khi huấn luyện, đánh giá thêm trên tập kiểm tra bị "bỏ điểm" bằng hàm GetSeqPenRawDel của tác giả
(hàm này xóa 1/5 số TỌA ĐỘ ĐƠN LẺ trong véc-tơ phẳng x0, y0, x1, y1, ... chứ không xóa từng điểm).

Cách dùng (thư mục làm việc: learn_sde/Pen-digit_learning):
    python pen_tho.py <tệp kết quả .json> [số epoch = 60] [seed]
"""
import sys
import json
import time
import random
import numpy as np

out_path = sys.argv[1]
training_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 60
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
np.random.seed(seed)
random.seed(seed)
import tensorflow as tf
tf.set_random_seed(seed)
from LSTM_Learning_Lib import Model
from GetSeqMnistData import GetSeqPenDigit, GetSeqPenRawDel
from keras.models import load_model

batch_size = 200
Param = [{'deg_of_sig': 1, 'number_of_segment': 8, 'learning_rate': 0.001}]
i = 0
# ---- bắt đầu đoạn chép nguyên văn từ notebook của tác giả (nhánh deg_of_sig == 1) ----
start = time.time()
train_X, train_Y = GetSeqPenDigit('pendigits-orig.tra.txt')
test_X, test_Y = GetSeqPenDigit('pendigits-orig.tes.txt')
trainsampleClip = len(train_Y)
testsampleClip = len(test_Y)
max_interval = 0

train_increment = [[] for k in range(trainsampleClip)]
test_increment = [[] for k in range(testsampleClip)]
for x in train_X:
    if max_interval < len(x):
        max_interval = len(x)
for x in test_X:
    if max_interval < len(x):
        max_interval = len(x)
print(max_interval)
train_data = np.zeros((trainsampleClip, max_interval))
test_data = np.zeros((testsampleClip, max_interval))
for sn in range(trainsampleClip):
    tmplen = len(train_X[sn])
    train_data[sn, :tmplen] = train_X[sn][:]
for sn in range(testsampleClip):
    tmplen = len(test_X[sn])
    test_data[sn, :tmplen] = test_X[sn][:]
n_input = 2
train_data = train_data.reshape(trainsampleClip, int(max_interval/2), 2)
test_data = test_data.reshape(testsampleClip, int(max_interval/2), 2)
elapsed = time.time()-start
model3 = Model( Param[i]['learning_rate'], training_iters, batch_size,  n_input, int(max_interval/2), Param[i]['deg_of_sig'], train_data, train_Y, test_data, test_Y)
# ---- hết đoạn chép nguyên văn ----
lens = [len(x) // 2 for x in train_X] + [len(x) // 2 for x in test_X]
res = {"max_interval": int(max_interval), "so_buoc": int(max_interval / 2), "seed": seed, "epoch": training_iters,
       "do_dai_min": int(min(lens)), "do_dai_max": int(max(lens)), "do_dai_tb": float(np.mean(lens))}
r = model3.BuildModelKerasMn()
res["acc_0"] = float(r['Accuracy'])
res["giay_huan_luyen"] = float(r['Time'])
model = load_model('model_%d_segments_%d.h5' % (int(max_interval / 2), n_input))
accs = []
for rep in range(3):
    try:
        Xd, Yd = GetSeqPenRawDel(test_X, test_Y)
        accs.append(float(model.evaluate(Xd, Yd, verbose=0)[1]))
    except Exception as exc:
        accs.append("LOI: %r" % (exc,))
res["acc_GetSeqPenRawDel"] = accs
print("KET QUA pen_tho: %s" % json.dumps(res))
with open(out_path, "w") as f:
    json.dump(res, f, indent=1)
print("XONG pen_tho")
