| Data | Method | Fea. dim | Test error (x1e-6), ours: mean +- std [min] | Train error (x1e-6), ours | Error (x1e-6), paper | Steps, ours | Time (s), ours | Time (s), paper |
|---|---|---|---|---|---|---|---|---|
| High frequency (50k steps) | Sig-OLR | 62 | 3328.95 +- 0.00 [3328.95] | 2463.86 | 2.25 | closed form | 119.9 | 178 |
| High frequency (50k steps) | Sig-RNN | (4, 14) | 2554.86 +- 198.21 [2306.63] | 3.10 | 2.40 | 17209 | 96.0 | 360 |
| High frequency (50k steps) | Logsig-RNN | (4, 8) | 556.27 +- 45.17 [505.78] | 7.64 | 2.14 | 25000 | 157.6 | 529 |
| Down-sampling (1k steps) | Sig-OLR | 62 | 3328.43 +- 0.00 [3328.43] | 2463.16 | 3.69 | closed form | 2.5 | 9 |
| Down-sampling (1k steps) | Sig-RNN | (4, 14) | 2544.07 +- 183.18 [2311.63] | 3.17 | 2.55 | 16998 | 61.9 | 177 |
| Down-sampling (1k steps) | Logsig-RNN | (4, 8) | 568.88 +- 39.28 [521.26] | 6.37 | 2.16 | 25000 | 90.0 | 343 |
| Missing data (drop 5% from 1k) | Sig-OLR | 62 | 3328.11 +- 0.00 [3328.11] | 2463.53 | 3.75 | closed form | 2.8 | 9 |
| Missing data (drop 5% from 1k) | Sig-RNN | (4, 14) | 2551.19 +- 206.97 [2260.86] | 4.18 | 3.05 | 17826 | 65.2 | 182 |
| Missing data (drop 5% from 1k) | Logsig-RNN | (4, 8) | 570.35 +- 39.72 [530.84] | 6.26 | 2.91 | 25000 | 89.5 | 372 |

Test error = MSE on the 400 held-out samples; train error = MSE on the 1600 training samples when training stopped.  Variance of Y_T on the test set: 8.131e-03.
