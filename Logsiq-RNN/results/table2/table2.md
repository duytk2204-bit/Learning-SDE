| Data | Method | Fea. dim | Test error (x1e-6), ours: mean +- std [min] | Train error (x1e-6), ours | Error (x1e-6), paper | Steps, ours | Time (s), ours | Time (s), paper |
|---|---|---|---|---|---|---|---|---|
| High frequency (50k steps) | RNN_0 | (50k, 1) | - | - | - | - | - | - |
| High frequency (50k steps) | Sig-OLR | 62 | 5108.35 +- 0.00 [5108.35] | 3818.66 | 2.25 | closed form | 2.4 | 178 |
| High frequency (50k steps) | Sig-RNN | (4, 14) | 3556.01 +- 124.41 [3414.00] | 3.49 | 2.40 | 19890 | 47.8 | 360 |
| High frequency (50k steps) | Logsig-RNN | (4, 8) | 873.49 +- 36.64 [822.14] | 6.41 | 2.14 | 24850 | 59.6 | 529 |
| Down-sampling (1k steps) | RNN_0 | (1000, 1) | 237.68 +- 75.82 [150.39] | 16.94 | 7.79 | 25000 | 140.4 | 50930 |
| Down-sampling (1k steps) | Sig-OLR | 62 | 5107.17 +- 0.00 [5107.17] | 3817.56 | 3.69 | closed form | 0.2 | 9 |
| Down-sampling (1k steps) | Sig-RNN | (4, 14) | 3720.90 +- 206.03 [3472.45] | 5.44 | 2.55 | 16408 | 38.7 | 177 |
| Down-sampling (1k steps) | Logsig-RNN | (4, 8) | 872.87 +- 43.38 [814.38] | 8.46 | 2.16 | 25000 | 59.1 | 343 |
| Missing data (drop 5% from 1k) | RNN_0 | (950, 1) | 266.01 +- 60.24 [183.06] | 32.00 | 16.40 | 25000 | 134.5 | 47114 |
| Missing data (drop 5% from 1k) | Sig-OLR | 62 | 5106.81 +- 0.00 [5106.81] | 3818.14 | 3.75 | closed form | 0.3 | 9 |
| Missing data (drop 5% from 1k) | Sig-RNN | (4, 14) | 3700.86 +- 279.98 [3343.58] | 3.20 | 3.05 | 17168 | 40.5 | 182 |
| Missing data (drop 5% from 1k) | Logsig-RNN | (4, 8) | 853.13 +- 69.22 [759.19] | 7.27 | 2.91 | 25000 | 60.5 | 372 |

Test error = MSE on the 400 held-out samples; train error = MSE on the 1600 training samples when training stopped.  Variance of Y_T on the test set: 1.180e-02.
