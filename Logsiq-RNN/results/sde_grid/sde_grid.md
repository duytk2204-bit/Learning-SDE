Logsig-RNN, test error (x1e-6) on the down-sampled (1k steps) data, T = 10, seed 0; in brackets the number of training steps (25000 = the tolerance was not reached).

| N \ M | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| 4 | 15159.40 [25000] | 3828.48 [21266] | 814.36 [25000] | 473.31 [25000] |
| 8 | 2444.38 [21449] | 354.93 [25000] | 81.56 [25000] | 27.65 [18980] |
| 16 | 178.14 [25000] | 47.34 [25000] | 28.27 [10134] | 27.04 [10714] |
| 32 | 33.11 [25000] | 25.93 [6889] | - | - |

The grid was stopped after N = 32, M = 3 (the remaining cells of N = 32 and the row N = 64 were not run).
It ran on a CPU-only Colab runtime, so its timings are not comparable with those of Table 2.
