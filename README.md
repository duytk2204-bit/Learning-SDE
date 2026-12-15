# A Survey of Machine Learning Models for Stochastic Differential Equations

**Language:** English | [Tiếng Việt](README_VI.md)

Codebase and reproducible experimental pipeline for the Seminar Report: **A Survey of Machine Learning Models for Stochastic Differential Equations** (*Khảo sát các mô hình máy học cho phương trình vi phân ngẫu nhiên*).

## Overview

This project investigates **learning the solution map** of stochastic differential equations (SDEs): predicting the terminal state $Y_T$ from a discretely observed driving path $(t, W_t)$, and extending the evaluation to real-world trajectory classification on the **UCI Pen-Digit** handwritten digits dataset.

We compare five core models — two recurrent networks reading raw sequences (`RNN0`, `LSTM0`) and three path-signature models (`Sig-OLR`, `Sig-RNN`, `Logsig-RNN`) — around three research questions:

1. **Ranking stability:** Are model rankings on complete data stable across random seeds, independent datasets, and raw sequence lengths $K$?
2. **Truncation depth and segmentation:** How should the truncation level $m$ and number of segments $N$ be adjusted as the time horizon $T$ grows or the mean-reversion rate $\lambda$ increases?
3. **Missing data and measurement noise:** Under missing observations or measurement noise, how much error stems from irreducible information loss versus imputation distortion?

## Key Findings

### 1. Model Rankings on Complete Data

- On the primary benchmark dataset at $T = 1$ (test MSE in units of $10^{-6}$), **Sig-RNN** achieves the lowest mean error (6.79 ± 0.93), closely followed by degree-5 linear regression **Sig-OLR** (7.14), while **Logsig-RNN** reaches 10.48 ± 1.37.
- For raw-sequence recurrent models, subsampling from $K = 1,000$ to $K = 50$ steps substantially reduces test MSE (`LSTM0` drops from 12.20 to 8.39; `RNN0` drops from 6,569.04 to 76.89).
- Across 10 independent datasets, the ranking among the three signature-based models varies by sample (`Sig-RNN` ranks first on 5 datasets, `Sig-OLR` on 4, and `Logsig-RNN` on 1). Model comparisons should therefore report multi-seed/multi-dataset variance and explicitly state the input sequence resolution.

| Model | Test MSE ($10^{-6}$, 5 seeds) | Notes |
| :--- | ---: | :--- |
| Sig-RNN | 6.79 ± 0.93 | Lowest mean MSE on the primary dataset |
| Sig-OLR | 7.14 | Closed-form least squares, seed-independent |
| LSTM0 ($K = 50$) | 8.39 ± 1.63 | Significant improvement over full 1,000-step input (12.20) |
| Logsig-RNN | 10.48 ± 1.37 | Compact per-segment Lie-algebra representation |
| RNN0 ($K = 50$) | 76.89 ± 20.00 | Error spikes on long sequences (6,569.04 at $K = 1,000$) |

### 2. Role of Segmentation Across Longer Horizons and Faster Mean Reversion

- Path segmentation delivers its largest gains when the time horizon $T$ is long or the mean-reversion rate $\lambda$ is large. At $T = 10$, increasing the number of segments in degree-4 **Logsig-RNN** from $N = 4$ to $N = 16$ cuts test MSE from 866.2 to 24.3 (in units of $10^{-6}$).
- Experiments on both the benchmark SDE and Ornstein–Uhlenbeck processes show that the dimensionless product $\lambda T$ governs the trade-off between global regression (`Sig-OLR`) and segmented recurrent models (`Sig-RNN`, `Logsig-RNN`), with a practical initial segment heuristic around $N_* = \max(4, \lceil \lambda T / 2 \rceil)$.

### 3. Missing Data and Measurement Noise

- Irreducible information loss (Bayes risk) must be separated from imputation artifacts. Linear interpolation keeps prediction error stable under interior missingness, whereas zero-imputation (especially when zeroing the time channel as well) introduces artificial jumps that distort path features (`Sig-OLR` MSE increases by over 200× at 20% missingness).
- For targets sensitive to the terminal state such as $Y_T$, losing the final segment dominates the error. When the entire grid is corrupted by measurement noise, Kalman–RTS smoothing combined with repeated terminal measurements brings test MSE back close to the noiseless baseline.

### 4. Real-World Application on UCI Pen-Digit

- At 30% point removal, degree-4 **Logsig-RNN** segmented by relative time outperforms index-based re-segmentation by **6.05 percentage points** (97.27% vs. 91.22% accuracy).
- For an `LSTM` reading raw $(x, y)$ coordinates, dropping missing points outperforms zero-imputation by **19.09 percentage points** (87.85% vs. 68.76% accuracy).

## Running the Experiments

All simulations, model training, and report rendering execute on **Google Colab (T4 GPU)**. The local machine only orchestrates jobs via the CLI, uploads source files, and syncs outputs back.

### Requirements

- Bash and Python 3.12+
- A Google Colab account with T4 GPU access
- `google-colab-cli` installed and authenticated:

```bash
python -m pip install google-colab-cli
colab sessions
```

If using Application Default Credentials with Colab access, set `COLAB_AUTH=adc`.

### Execution Modes

Run the following command from the repository root:

```bash
bash run_all.sh
```

Supported flags:

| Command | Purpose |
| :--- | :--- |
| `bash run_all.sh` (or `--train`) | Provision a T4 GPU session, run all simulations and training, and render the report. |
| `bash run_all.sh --quick` | Run a lightweight smoke test to verify GPU access and pipeline integrity (not for scientific conclusions). |
| `bash run_all.sh --validate` | Run a fast check on all 5 models (complete data, seed 0), representative analyses, and verify the 70-table / 17-figure schema without full training. |
| `bash run_all.sh --paper` | Rebuild all archived report tables and figures in `results-paper/` from pre-saved JSON data. |
| `bash run_all.sh --render` | Re-render the report from existing results in `outputs/`. |

### Checkpointing and Resuming

- The full benchmark comprises 1,349 SDE configurations (before seed expansion) plus auxiliary analyses and Pen-Digit runs, and may span multiple Colab sessions.
- During training, the CLI periodically syncs progress to `outputs/`. If a Colab session disconnects, keep `outputs/` intact and re-run the same command to resume.
- If you already have `checkpoint-t4.zip`, extract it into the repository root so that `outputs/` sits alongside `run_all.sh` before running.

### Viewing Results

Once finished, open `results/index.html` (or `results-paper/index.html` for `--paper` mode):

- `results/tables/`: 70 result tables in CSV and LaTeX formats.
- `results/figures/`: 17 figures in SVG format.
- `results/verification.csv`: comparison between the current run and the archived report numbers.

See [EXPERIMENTS.md](EXPERIMENTS.md) for the complete index of tables, figures, and experimental setups.

## Project Structure

- `run_all.sh`: orchestration script for the full Google Colab pipeline.
- `src/logsig_rnn/`: SDE simulation, signature/log-signature feature extraction, model architectures, and experiment modules.
- `configs/`: reproducibility configs and table/figure manifests.
- `data/` & `references/`: Pen-Digit data, archived JSON results, and reference tables.
- `scripts/`: training (`train.py`) and report generation (`report.py`) entry points.
- `tests/`: automated tests for syntax and output consistency.

## References

- Original paper: S. Liao, T. Lyons, W. Yang, H. Ni, *Learning Stochastic Differential Equations using RNN with Log Signature Features*, [arXiv:1908.08286](https://arxiv.org/abs/1908.08286).
- Authors' reference repository: [logsigRNN/learn\_sde](https://github.com/logsigRNN/learn_sde) (Pen-Digit branch adapted under the Apache 2.0 License).
- Project SDE research repository: [Learning-SDE](https://github.com/duytk2204-bit/Learning-SDE/tree/5a97cf0).
- Handwritten digits dataset: *Pen-Based Recognition of Handwritten Digits* (E. Alpaydın & F. Alimoğlu, UCI Machine Learning Repository).

## License and citation

The project software uses the [Apache License 2.0](LICENSE). The UCI Pen-Digit data and the authors’ own archived experimental results use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors retain copyright in the seminar PDF. See [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md) for attribution and scope.

Use [CITATION.cff](CITATION.cff) to cite the software. Please cite the original paper and dataset separately when using them.

## Contact

- **Tran Khanh Duy** — Faculty of Mathematics and Computer Science, University of Science, VNU-HCM  
  <23110078@student.hcmus.edu.vn>
- **Doan Phu Quy** — Faculty of Mathematics and Computer Science, University of Science, VNU-HCM  
  <23110112@student.hcmus.edu.vn>
