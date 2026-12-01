| Data | Method | Fea. dim | Test error (x1e-6), ours: mean +- std [min] | Train error (x1e-6), ours | Error (x1e-6), paper | Steps, ours | Time (s), ours | Time (s), paper |
|---|---|---|---|---|---|---|---|---|
| High frequency (50k steps) | RNN_0 | (50k, 1) | - | - | - | - | - | - |
| High frequency (50k steps) | Sig-OLR | 62 | 7.12 +- 0.00 [7.12] | 5.36 | 2.25 | closed form | 2.4 | 178 |
| High frequency (50k steps) | Sig-RNN | (4, 14) | 6.94 +- 0.74 [6.08] | 4.72 | 2.40 | 3304 | 8.4 | 360 |
| High frequency (50k steps) | Logsig-RNN | (4, 8) | 10.16 +- 0.24 [9.84] | 6.02 | 2.14 | 4412 | 11.3 | 529 |
| Down-sampling (1k steps) | RNN_0 | (1000, 1) | 19.86 +- 16.05 [7.16] | 15.05 | 7.79 | 18434 | 102.1 | 50930 |
| Down-sampling (1k steps) | Sig-OLR | 62 | 7.14 +- 0.00 [7.14] | 5.39 | 3.69 | closed form | 0.3 | 9 |
| Down-sampling (1k steps) | Sig-RNN | (4, 14) | 7.05 +- 0.82 [6.14] | 4.80 | 2.55 | 3304 | 7.5 | 177 |
| Down-sampling (1k steps) | Logsig-RNN | (4, 8) | 11.03 +- 1.28 [9.81] | 6.71 | 2.16 | 4234 | 9.9 | 343 |
| Missing data (drop 5% from 1k) | RNN_0 | (950, 1) | 19.56 +- 2.08 [16.65] | 11.95 | 16.40 | 19792 | 104.5 | 47114 |
| Missing data (drop 5% from 1k) | Sig-OLR | 62 | 7.11 +- 0.00 [7.11] | 5.39 | 3.75 | closed form | 0.3 | 9 |
| Missing data (drop 5% from 1k) | Sig-RNN | (4, 14) | 7.08 +- 0.80 [6.15] | 4.80 | 3.05 | 3304 | 7.9 | 182 |
| Missing data (drop 5% from 1k) | Logsig-RNN | (4, 8) | 11.02 +- 1.35 [9.75] | 6.70 | 2.91 | 4234 | 10.0 | 372 |

Test error = MSE on the 400 held-out samples; train error = MSE on the 1600 training samples when training stopped.  Variance of Y_T on the test set: 1.350e-02.
